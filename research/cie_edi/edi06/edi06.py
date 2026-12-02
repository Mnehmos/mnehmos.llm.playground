"""CIE-EDI06 — endogenous compositional geometry, built on the EDI05 machine.

EDI06 is the EDI05 persistent computer (same cell, same state fields, same tick
interface and host channels) with four changes to the datapaths.  Each change is
motivated by a finding about EDI05 and is checked against a theorem:

 1. Cost-layered admission (`layered=True`).
    - A level register `lvl` admits only candidates whose cost equals `lvl`.
    - Slots are therefore appended in cost order.
    - The pair sweep uses that order: per level it visits only the rows and
      column ranges whose cost sum can equal `lvl - 1`.
    - The store stays downward closed in the optimum even when capacity runs out,
      so every stored cost is exact (Lean P6.1 `downward_closed_exact`).
    - This fixes EDI05's first-come inexactness (P5.4).
    - `layered=False` keeps EDI05's ordered sweep as a matched control.
 2. Sketch-and-certify associative matching (`sketch=True`).
    - Stored keys are first compared on the lanes of a persistent mask `mask`.
    - A sketch match never authorizes equivalence: each sketch-matched slot is
      certified on all lanes.
    - A sketch match that fails certification is a collision. The machine then
      adds the first unmasked lane that separates the pair (adaptive
      representational expansion).
    - Decisions equal full-lane decisions (Lean `certified_match_exact`).
    - Only the compare cost changes.
 3. Shared witness circuits.
    - Each written slot gets a reachability row `reach` = OR of its children's rows
      plus itself.
    - `dag` is its number of internal slots: the size of the *shared* circuit named
      by the stable witness pointers.
    - This is distinct from the tree cost stored in `cost`. `dag <= cost` always.
 4. Reorganization by reuse.
    - A finished module whose function is in the store can be recompiled from the
      store's witness circuit.
    - The transaction commits only with a well-formedness check, a 4-lane
      equivalence certificate, and a strictly smaller live cost. Otherwise it rolls
      back.
    - The original program is kept in `prog0` (the protected interface record).

Host channels are unchanged from EDI05 (see ../edi05/HOST_CHANNELS.md):
H_init, H_clock, H_env ('load' / 'txn') and H_obs.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'edi05'))
from gates import Gates, bits, num          # noqa: E402  (EDI05 substrate, unchanged)
from machine import EDI05, U8               # noqa: E402


class EDI06(EDI05):
    FIELDS = EDI05.FIELDS + ['lvl', 'top', 'fresh', 'mask', 'reach', 'dag', 'prog0', 'reorged', 'reorg_commit']

    def __init__(self, n=3, cap=256, cb=8, modules=256, k=8, wrap_overflow=False, layered=True, sketch=True,
                 cert_cut=False):
        super().__init__(n=n, cap=cap, cb=cb, modules=modules, k=k, wrap_overflow=wrap_overflow)
        self.layered, self.sketch = layered, sketch
        self.cert_cut = cert_cut                                    # NEGATIVE CONTROL ONLY
        self.DB = cap.bit_length()                                  # dag-size bits
        s = self.s
        s.update(lvl=bits(1, cb), top=np.zeros(cb, U8), fresh=np.ones((), U8),
                 mask=np.zeros(self.W, U8), reach=np.zeros((cap, cap), U8), dag=np.zeros((cap, self.DB), U8),
                 prog0=np.zeros((modules, k, 2, self.WB), U8), reorged=np.zeros(modules, U8),
                 reorg_commit=np.zeros(modules, U8))
        # fixed wiring: leaf slot -> module base wire (x0 -> 0, x1 -> 1, const0 -> 2, const1 -> 3)
        lw = np.zeros((cap, self.WB), U8); allowed = np.zeros(cap, U8)
        for slot, wire in [(0, 0), (1, 1), (n, 2), (n + 1, 3)] if n >= 2 else []:
            lw[slot] = bits(wire, self.WB); allowed[slot] = 1
        self.leafwire, self.leaf_allowed = lw, allowed
        self.gkeys = np.array([bits(i, self.WB) for i in range(k)], dtype=U8)
        self.counters = dict(collisions=0, certifications=0, jstart_fallback=0, empty_levels=0)

    # ------------------------------------------------------------------ H_init
    def init_leaves(self):
        super().init_leaves()
        for i in range(self.n + 2):
            self.s['reach'][i, i] = 1

    def save(self, path):
        np.savez(path, **self.s, _meta=np.array([self.n, self.C, self.CB, self.M, self.K, int(self.wrap_overflow),
                                                 int(self.layered), int(self.sketch)]))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n, C, CB, M, K, wrap, lay, sk = (int(x) for x in z['_meta'])
        m = cls(n=n, cap=C, cb=CB, modules=M, k=K, wrap_overflow=bool(wrap), layered=bool(lay), sketch=bool(sk))
        for k in cls.FIELDS:
            m.s[k] = z[k].copy()
        m.g = Gates(tuple(int(x) for x in m.s['weights']))
        return m

    # ------------------------------------------------------------------ associative match
    def _assoc(self, sv):
        """Certified associative match of `sv` against the store.  Returns the
        one-hot (or empty) vector of slots whose key equals `sv` on *all* lanes."""
        g, s = self.g, self.s
        if not self.sketch:
            with g.region('memory'):
                return g.AND(s['v'], g.eq(s['key'], sv))
        with g.region('memory'):
            idx = np.flatnonzero(s['mask'])            # lane gating by the persistent mask register
            skm = g.AND(s['v'], g.eq(s['key'][:, idx], sv[idx])) if len(idx) else s['v'].copy()
        with g.region('certify'):
            cand = np.flatnonzero(skm)                 # clock gating by computed sketch-match bits
            match = np.zeros(self.C, U8)
            if len(cand):
                match[cand] = g.eq(s['key'][cand], sv)
                self.counters['certifications'] += len(cand)
            collide = g.AND(skm, g.NOT(match))
            if int(g.any(collide)):
                self.counters['collisions'] += 1
                ck = g.read(g.first(collide), s['key'])
                sep = g.AND(g.XOR(ck, sv), g.NOT(s['mask']))
                s['mask'] = g.OR(s['mask'], g.first(sep))
        return match

    def _bank(self, sv, c, p, enable, leafbit=0, kids=None):
        """EDI02 associative transaction with certified sketch matching; the write
        datapath is clock-gated by the computed write bit."""
        g, s = self.g, self.s
        match = self._assoc(sv)
        with g.region('memory'):
            anym = g.any(match)
            mi = np.flatnonzero(match)                 # at most one certified slot (unique keys)
            better = np.zeros(self.C, U8)
            if len(mi):
                better[mi] = g.AND(match[mi], g.less(c, s['cost'][mi]))
            new = g.NOT(anym)
            free = g.first(g.NOT(s['v']))
            anyfree = g.any(free)
            write = g.AND(enable, g.OR(better, g.AND(new, free)))
            full = g.AND(enable, g.AND(new, g.NOT(anyfree)))
            wrote = g.any(write)
            if int(wrote):
                w = write[:, None]
                s['key'] = g.mux(w, sv, s['key'])
                s['cost'] = g.mux(w, c, s['cost'])
                s['pay'] = g.mux(w, p, s['pay'])
                s['leaf'] = g.mux(write, np.full_like(write, leafbit), s['leaf'])
                s['v'] = g.OR(s['v'], write)
            s['full_seen'] = g.OR(s['full_seen'], full)
        if int(wrote) and kids is not None and self.layered:
            with g.region('dag'):
                ra, rb = g.read(kids[0], s['reach']), g.read(kids[1], s['reach'])
                row = g.OR(g.OR(ra, rb), write)
                s['reach'] = g.mux(write[:, None], row, s['reach'])
                d = g.popcount(g.AND(row, g.NOT(s['leaf'])), self.DB)
                s['dag'] = g.mux(write[:, None], d, s['dag'])
        return wrote, anym, full

    # ------------------------------------------------------------------ layered construction
    def _sum1(self, a, b):
        """a + b + 1 with a single carry-out flag (both adders' carries)."""
        g = self.g
        s1, o1 = g.add(a, b)
        s2, o2 = g.add(s1, bits(1, self.CB))
        return s2, g.OR(o1, o2)

    def _jstart(self, ci_sel, ci):
        """First slot t >= i with c_i + c_t + 1 >= lvl (one-hot) and whether it exists."""
        g, s = self.g, self.s
        cI = g.read(ci_sel, s['cost'])
        sm, ov = self._sum1(np.broadcast_to(cI, s['cost'].shape), s['cost'])
        ge = g.OR(ov, g.NOT(g.less(sm, s['lvl'])))
        cond = g.AND(g.AND(s['v'], ge), g.NOT(g.less(self.skeys, ci)))
        f = g.first(cond)
        return g.read(f, self.skeys), g.any(f)

    def _construct(self):
        if not self.layered:
            return self._construct_first_come()
        g, s = self.g, self.s
        res = dict(write=0, match=0, full=0, ok=0, ovf=0, round_end=0)
        with g.region('construct'):
            two_top1 = np.concatenate((s['top'][1:], np.ones(1, U8)))    # wiring: 2*top + 1
            top_msb = s['top'][0]
        if int(s['fresh']):
            # level start: first row i with 2c_i + 1 <= lvl and c_i + top + 1 >= lvl
            with g.region('construct'):
                sm, ov = self._sum1(s['cost'], np.broadcast_to(s['top'], s['cost'].shape))
                hi = g.OR(ov, g.NOT(g.less(sm, s['lvl'])))
                dd, ovd = self._sum1(s['cost'], s['cost'])
                lo = g.AND(g.NOT(ovd), g.NOT(g.less(s['lvl'], dd)))
                f = g.first(g.AND(g.AND(s['v'], hi), lo))
                found = g.any(f)
            if int(found):
                with g.region('construct'):
                    i0 = g.read(f, self.skeys)
                    j0, jok = self._jstart(f, i0)
                    s['ci'] = i0
                    s['cj'] = g.mux(jok, j0, i0)
                    s['fresh'] = np.zeros((), U8)
                self.counters['jstart_fallback'] += int(not int(jok))
            else:
                self.counters['empty_levels'] += 1
                self._level_end(two_top1, top_msb)
                res['round_end'] = 1
            return res
        with g.region('construct'):
            si, sj = g.eq(self.skeys, s['ci']), g.eq(self.skeys, s['cj'])
            vi, vj = g.any(g.AND(si, s['v'])), g.any(g.AND(sj, s['v']))
            ki, kj = g.read(si, s['key']), g.read(sj, s['key'])
            ci, cj = g.read(si, s['cost']), g.read(sj, s['cost'])
            sv = g.N(ki, kj)
            c2, ovf = self._sum1(ci, cj)
            if self.wrap_overflow:
                ovf = np.zeros_like(ovf)
            at_level = g.eq(c2, s['lvl'])
            ok = g.AND(g.AND(g.AND(vi, vj), g.NOT(ovf)), at_level)
            s['ovf_seen'] = g.OR(s['ovf_seen'], g.AND(g.AND(vi, vj), ovf))
            pad = lambda r: np.concatenate((np.zeros(self.PW - self.AB, U8), r))
            p = np.concatenate((pad(s['ci']), pad(s['cj'])))
        wrote, match, full = self._bank(sv, c2, p, ok, kids=(si, sj))
        with g.region('construct'):
            s['top'] = g.mux(wrote, s['lvl'], s['top'])
            s['closed'] = g.OR(s['closed'], full)               # a full store admits nothing more
            one = bits(1, self.AB)
            jn, jc = g.add(s['cj'], one)
            sjn = g.eq(self.skeys, jn)
            cjn = g.read(sjn, s['cost'])
            sn, son = self._sum1(ci, cjn)
            cont = g.AND(g.AND(g.NOT(jc), g.any(g.AND(sjn, s['v']))), g.AND(g.NOT(son), g.NOT(g.less(s['lvl'], sn))))
        res.update(write=int(wrote), match=int(match), full=int(full), ok=int(ok), ovf=int(ovf))
        if int(cont):
            with g.region('construct'):
                s['cj'] = jn
            return res
        with g.region('construct'):
            inn, ic = g.add(s['ci'], one)
            sin_ = g.eq(self.skeys, inn)
            cin = g.read(sin_, s['cost'])
            dd, ovd = self._sum1(cin, cin)
            rowok = g.AND(g.AND(g.NOT(ic), g.any(g.AND(sin_, s['v']))), g.AND(g.NOT(ovd), g.NOT(g.less(s['lvl'], dd))))
        if int(rowok):
            with g.region('construct'):
                j0, jok = self._jstart(sin_, inn)
                s['ci'] = inn
                s['cj'] = g.mux(jok, j0, inn)
            self.counters['jstart_fallback'] += int(not int(jok))
            return res
        self._level_end(two_top1, top_msb)
        res['round_end'] = 1
        return res

    def _level_end(self, two_top1, top_msb):
        g, s = self.g, self.s
        with g.region('construct'):
            nl, oc = g.add(s['lvl'], bits(1, self.CB))
            beyond = g.AND(g.NOT(top_msb), g.less(two_top1, nl))     # no pair can reach level nl
            s['closed'] = g.OR(s['closed'], g.OR(oc, beyond))
            s['ovf_seen'] = g.OR(s['ovf_seen'], oc)
            s['lvl'] = g.mux(oc, s['lvl'], nl)
            s['fresh'] = np.ones((), U8)
            s['ci'] = np.zeros(self.AB, U8); s['cj'] = np.zeros(self.AB, U8)

    def _construct_first_come(self):
        """Matched control: EDI05 ordered pair sweep and first-come admission, with
        the same (sketch) memory datapath."""
        return EDI05._construct(self)

    # ------------------------------------------------------------------ modules
    def _load(self, prog, out):
        r = super()._load(prog, out)
        s, g = self.s, self.g
        if r['slot'] >= 0:
            with g.region('load'):
                sel = g.eq(self.mkeys, bits(r['slot'], self.MB))
                P = s['prog'][r['slot']]                     # just written by the load datapath
                s['prog0'] = g.mux(sel[:, None, None, None], P, s['prog0'])
                s['reorged'] = g.AND(s['reorged'], g.NOT(sel))
                s['reorg_commit'] = g.AND(s['reorg_commit'], g.NOT(sel))
        return r

    def _edit(self, ready):
        g, s = self.g, self.s
        with g.region('schedule'):
            _, _, mid = g.tournament(ready, s['cur'], self.mkeys, prefer_larger=True)
            sel = g.AND(g.eq(self.mkeys, mid), ready)
        with g.region('edit_read'):
            P = g.read(sel, s['prog']); old = g.read(sel, s['out']); oldc = g.read(sel, s['cur'])
        T, L, cost = self._analyze(P)
        with g.region('verify'):
            tgt = g.read(g.eq(self.wkeys, old), T)
            eqv = g.eq(T, tgt)
        with g.region('edit_select'):
            cand = g.AND(eqv, g.less(cost, oldc))
            found, bc, bw = g.tournament(cand, cost, self.wkeys)
        with g.region('edit_commit'):
            new, newc = g.mux(found, bw, old), g.mux(found, bc, oldc)
            s['out'] = g.mux(sel[:, None], new, s['out'])
            s['cur'] = g.mux(sel[:, None], newc, s['cur'])
            s['committed'] = g.OR(s['committed'], g.AND(sel, found))
            s['done'] = g.OR(s['done'], g.AND(sel, g.NOT(found)))
        res = dict(module=num(mid), found=int(found), old=num(old), new=num(new),
                   old_cost=num(oldc), new_cost=num(newc))
        if not int(found) and self.n >= 2:
            f = np.repeat(tgt, 2 ** (self.n - 2))            # wiring: embed the 2-input table
            with g.region('lookup'):
                pass
            hitv = self._assoc(f)
            with g.region('lookup'):
                h = g.any(hitv)
                oc = g.read(hitv, s['cost'])
                s['hit'] = g.mux(sel, np.full_like(sel, h), s['hit'])
                s['opt'] = g.mux(sel[:, None], oc, s['opt'])
            res.update(hit=int(h), opt=num(oc))
        return res

    def _reorg(self, rready):
        """Reorganization transaction: recompile a finished module from the stored
        witness circuit of its function; commit only if valid, certified and cheaper."""
        g, s, K, C = self.g, self.s, self.K, self.C
        with g.region('schedule'):
            _, _, mid = g.tournament(rready, s['cur'], self.mkeys, prefer_larger=True)
            sel = g.AND(g.eq(self.mkeys, mid), rready)
        with g.region('edit_read'):
            P = g.read(sel, s['prog']); old = g.read(sel, s['out']); oldc = g.read(sel, s['cur'])
        T, _, _ = self._analyze(P)
        with g.region('verify'):
            tgt = g.read(g.eq(self.wkeys, old), T)
        f = np.repeat(tgt, 2 ** (self.n - 2))
        hs = self._assoc(f)
        with g.region('reorg'):
            row = g.read(hs, s['reach'])
            internal = g.AND(row, g.NOT(s['leaf']))
            leaves_ok = g.NOT(g.any(g.AND(g.AND(row, s['leaf']), g.NOT(self.leaf_allowed))))
            nint = g.popcount(internal, self.DB)
            fits = g.NOT(g.less(bits(K, self.DB), nint))
            # exclusive prefix rank of internal slots (ripple adders), WB bits
            rank = np.zeros((C, self.WB), U8); acc = np.zeros(self.WB, U8)
            for t in range(C):
                rank[t] = acc
                inc = np.zeros(self.WB, U8); inc[-1] = internal[t]
                acc, _ = g.add(acc, inc)
            four = np.broadcast_to(bits(4, self.WB), rank.shape)
            gw, _ = g.add(rank, four)
            wiresel = g.mux(s['leaf'][:, None], self.leafwire, gw)          # slot -> module wire
            ca, cb_ = s['pay'][:, self.PW - self.AB:self.PW], s['pay'][:, 2 * self.PW - self.AB:]
            wa = self._gather(g.eq(ca[:, None, :], self.skeys[None, :, :]), wiresel)   # wire of child a, per slot
            wb = self._gather(g.eq(cb_[:, None, :], self.skeys[None, :, :]), wiresel)
            gsel = g.AND(internal[None, :], g.eq(rank[None, :, :], self.gkeys[:, None, :]))   # [K, C]
            NP = np.stack([g.read(np.moveaxis(gsel, 0, 0)[i], np.stack([wa, wb], axis=1)) for i in range(K)])
            nout = g.read(hs, wiresel)
            lim = np.array([bits(4 + i, self.WB) for i in range(K)], dtype=U8)
            valid = g.AND(g.all(g.AND(g.less(NP[:, 0], lim), g.less(NP[:, 1], lim))), g.less(nout, bits(4 + K, self.WB)))
        T2, _, cost2 = self._analyze(NP)
        with g.region('verify'):
            cert = g.eq(g.read(g.eq(self.wkeys, nout), T2), tgt)              # 4-lane certificate
            if self.cert_cut:                                                  # negative control: wire cut
                cert = np.ones_like(cert)
        with g.region('reorg'):
            nc = g.read(g.eq(self.wkeys, nout), cost2)
            cheaper = g.less(nc, oldc)
            commit = g.AND(g.AND(g.AND(g.any(hs), leaves_ok), g.AND(fits, valid)), g.AND(cert, cheaper))
            cm = g.AND(sel, commit)
            s['prog'] = g.mux(cm[:, None, None, None], NP, s['prog'])
            s['out'] = g.mux(cm[:, None], nout, s['out'])
            s['cur'] = g.mux(cm[:, None], nc, s['cur'])
            s['reorg_commit'] = g.OR(s['reorg_commit'], cm)
            s['reorged'] = g.OR(s['reorged'], sel)
        return dict(module=num(mid), commit=int(commit), hit=int(g.any(hs)), leaves_ok=int(leaves_ok),
                    fits=int(fits), valid=int(valid), cert=int(cert), old_cost=num(oldc), new_cost=num(nc),
                    witness_dag=num(nint))

    def _gather(self, E, V):
        """out[t] = OR_u E[t, u] AND V[u]  (one-hot row select for every t at once)."""
        g = self.g
        return g.any(np.moveaxis(g.AND(E[:, :, None], V[None, :, :]), 1, -1))

    # ------------------------------------------------------------------ H_clock
    def tick(self, env=None):
        """One transition.  Priority: env packet > construction > edit > reorganize."""
        g, s = self.g, self.s
        e_load = U8(1 if env is not None and env[0] == 'load' else 0)
        e_txn = U8(1 if env is not None and env[0] == 'txn' else 0)
        with g.region('schedule'):
            ready = g.AND(g.AND(s['loaded'], g.NOT(s['done'])), g.NOT(s['fault']))
            any_ready = g.any(ready)
            rready = g.AND(g.AND(g.AND(s['loaded'], s['done']), g.NOT(s['fault'])), g.AND(s['hit'], g.NOT(s['reorged'])))
            any_r = g.any(rready)
            cons = g.AND(s['inited'], g.NOT(s['closed']))
            busy = g.OR(e_load, e_txn)
            do_load = e_load
            do_txn = g.AND(e_txn, g.NOT(e_load))
            do_cons = g.AND(cons, g.NOT(busy))
            do_edit = g.AND(any_ready, g.AND(g.NOT(cons), g.NOT(busy)))
            do_reorg = g.AND(any_r, g.AND(g.NOT(any_ready), g.AND(g.NOT(cons), g.NOT(busy))))
        self.steps += 1
        if int(do_load):
            act, res = 'load', self._load(env[1], env[2])
        elif int(do_txn):
            _, sv, c, p = env
            w, m, f = self._bank(np.asarray(sv, U8), np.asarray(c, U8), np.asarray(p, U8), U8(1))
            act, res = 'txn', dict(write=int(w), match=int(m), full=int(f))
        elif int(do_cons):
            act, res = 'construct', self._construct()
        elif int(do_edit):
            act, res = 'edit', self._edit(ready)
        elif int(do_reorg):
            act, res = 'reorg', self._reorg(rready)
        else:
            act, res = 'idle', {}
        self.action_counts[act] = self.action_counts.get(act, 0) + 1
        res['action'] = act
        return res

    def halted(self):
        s = self.s
        ok = s['loaded'] & (1 - s['fault'])
        ready = (ok & (1 - s['done'])).any()
        rready = (ok & s['done'] & s['hit'] & (1 - s['reorged'])).any()
        return not ready and not rready and (not s['inited'] or s['closed'])
