"""CIE-EDI05 — consolidated persistent neural computer.

One persistent state, one gate-level transition `tick(env)`.  Subsystems share the
same NAND cell, the same lane geometry (a semantic value is its truth-table lane
vector) and the same state:

  * semantic store  — EDI02 associative bank (key = lane vector, cost, payload),
                      payload = two stable child-slot references (EDI03 pointers);
  * construction    — EDI03 relaxation, but candidate generation is endogenous:
                      pair registers (i, j) sweep the occupied prefix of the store,
                      candidate = NAND(key_i, key_j), cost = c_i + c_j + 1 through a
                      ripple adder whose carry *blocks* the decision (no wrap);
  * program memory  — EDI04 two-input NAND modules, validated on load (forward /
                      out-of-range references -> fault, never executed);
  * editor          — EDI04 transaction with the address proxy replaced by the
                      measured live dependency cone (gate-level reachability +
                      popcount); argmin cost among 4-lane-certified equivalents;
  * scheduler       — gate-computed action selection (env packet > construction >
                      editing), module choice by largest measured live cost;
  * knowledge use   — a finished module's function is looked up in the semantic
                      store (associative match) to record its optimal tree cost.

Host channels (exhaustive; see HOST_CHANNELS.md):
  H_init  `__init__` / `init_leaves` : configuration constants and leaf values;
  H_clock `tick`                     : one transition per call;
  H_env   `tick(env)` argument        : 'load' (a module program) or 'txn' (a bank
                                        transaction, used only for EDI02 regression);
  H_obs   `observe`                  : read-only copies of state.
Python branches only on gate-computed bits (clock gating of the chosen datapath).
"""
import hashlib
import itertools
import numpy as np
from gates import Gates, bits, num

U8 = np.uint8


class EDI05:
    FIELDS = ['weights', 'v', 'key', 'cost', 'leaf', 'pay', 'ci', 'cj', 'changed', 'closed', 'inited',
              'full_seen', 'ovf_seen', 'prog', 'out', 'loaded', 'done', 'fault', 'committed', 'cur',
              'hit', 'opt', 'orig']

    def __init__(self, n=3, cap=256, cb=8, modules=256, k=8, wrap_overflow=False):
        assert cap <= 256 and n >= 1
        self.n, self.W, self.C, self.CB, self.M, self.K = n, 2 ** n, cap, cb, modules, k
        self.AB = max(1, (cap - 1).bit_length())          # slot address bits
        self.PW = 8                                       # payload: two 8-bit child refs
        self.WB = max(2, (4 + k - 1).bit_length())        # wire address bits
        self.LB = max(1, k.bit_length())                  # live-cost bits
        self.MB = max(1, (modules - 1).bit_length())      # module index bits
        self.wrap_overflow = wrap_overflow                # NEGATIVE CONTROL ONLY
        # fixed wiring (architecture, not state)
        self.skeys = np.array([bits(i, self.AB) for i in range(cap)], dtype=U8)
        self.wkeys = np.array([bits(i, self.WB) for i in range(4 + k)], dtype=U8)
        self.mkeys = np.array([bits(i, self.MB) for i in range(modules)], dtype=U8)
        self.lanes_n = np.array(list(itertools.product([0, 1], repeat=n)), dtype=U8).T  # [n, W]
        self.base4 = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=U8)
        self.s = dict(
            weights=np.array([-1, -1, 2], dtype=np.int16),
            v=np.zeros(cap, U8), key=np.zeros((cap, self.W), U8), cost=np.zeros((cap, cb), U8),
            leaf=np.zeros(cap, U8), pay=np.zeros((cap, 2 * self.PW), U8),
            ci=np.zeros(self.AB, U8), cj=np.zeros(self.AB, U8), changed=np.zeros((), U8),
            closed=np.zeros((), U8), inited=np.zeros((), U8), full_seen=np.zeros((), U8),
            ovf_seen=np.zeros((), U8),
            prog=np.zeros((modules, k, 2, self.WB), U8), out=np.zeros((modules, self.WB), U8),
            loaded=np.zeros(modules, U8), done=np.zeros(modules, U8), fault=np.zeros(modules, U8),
            committed=np.zeros(modules, U8), cur=np.zeros((modules, self.LB), U8),
            hit=np.zeros(modules, U8), opt=np.zeros((modules, cb), U8), orig=np.zeros((modules, self.WB), U8))
        self.g = Gates(tuple(int(x) for x in self.s['weights']))
        self.steps = 0
        self.action_counts = {}

    # ------------------------------------------------------------------ H_init
    def init_leaves(self):
        """Host initialization: x_0..x_{n-1}, 0, 1 as cost-0 leaves in slots 0..n+1."""
        s = self.s
        vals = list(self.lanes_n) + [np.zeros(self.W, U8), np.ones(self.W, U8)]
        for i, val in enumerate(vals):
            s['v'][i] = 1; s['leaf'][i] = 1; s['key'][i] = val; s['cost'][i] = 0
        s['inited'][()] = 1

    # ------------------------------------------------------------------ H_obs
    def observe(self):
        return {k: v.copy() for k, v in self.s.items()}

    def state_hash(self):
        h = hashlib.sha256()
        for k in self.FIELDS:
            h.update(k.encode()); h.update(np.ascontiguousarray(self.s[k]).tobytes())
        return h.hexdigest()

    def save(self, path):
        np.savez(path, **self.s, _meta=np.array([self.n, self.C, self.CB, self.M, self.K, int(self.wrap_overflow)]))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n, C, CB, M, K, wrap = (int(x) for x in z['_meta'])
        m = cls(n=n, cap=C, cb=CB, modules=M, k=K, wrap_overflow=bool(wrap))
        for k in cls.FIELDS:
            m.s[k] = z[k].copy()
        m.g = Gates(tuple(int(x) for x in m.s['weights']))
        return m

    # ------------------------------------------------------------------ datapaths
    def _bank(self, sv, c, p, enable, leafbit=0):
        """EDI02 associative transaction (all slots in parallel from the old state)."""
        g, s = self.g, self.s
        with g.region('memory'):
            match = g.AND(s['v'], g.eq(s['key'], sv))
            better = g.AND(match, g.less(c, s['cost']))
            anym = g.any(match)
            new = g.NOT(anym)
            free = g.first(g.NOT(s['v']))
            anyfree = g.any(free)
            write = g.AND(enable, g.OR(better, g.AND(new, free)))
            full = g.AND(enable, g.AND(new, g.NOT(anyfree)))
            w = write[:, None]
            s['key'] = g.mux(w, sv, s['key'])
            s['cost'] = g.mux(w, c, s['cost'])
            s['pay'] = g.mux(w, p, s['pay'])
            s['leaf'] = g.mux(write, np.full_like(write, leafbit), s['leaf'])
            s['v'] = g.OR(s['v'], write)
            s['full_seen'] = g.OR(s['full_seen'], full)
            return g.any(write), anym, full

    def _construct(self):
        g, s = self.g, self.s
        with g.region('construct'):
            si, sj = g.eq(self.skeys, s['ci']), g.eq(self.skeys, s['cj'])
            vi, vj = g.any(g.AND(si, s['v'])), g.any(g.AND(sj, s['v']))
            ki, kj = g.read(si, s['key']), g.read(sj, s['key'])
            ci, cj = g.read(si, s['cost']), g.read(sj, s['cost'])
            sv = g.N(ki, kj)
            c1, o1 = g.add(ci, cj)
            c2, o2 = g.add(c1, bits(1, self.CB))
            ovf = g.OR(o1, o2)
            if self.wrap_overflow:            # negative control: carry wire cut
                ovf = np.zeros_like(ovf)
            ok = g.AND(g.AND(vi, vj), g.NOT(ovf))
            s['ovf_seen'] = g.OR(s['ovf_seen'], g.AND(g.AND(vi, vj), g.OR(o1, o2)))
            pad = lambda r: np.concatenate((np.zeros(self.PW - self.AB, U8), r))
            p = np.concatenate((pad(s['ci']), pad(s['cj'])))
        wrote, match, full = self._bank(sv, c2, p, ok)
        with g.region('construct'):
            one = bits(1, self.AB); zero = np.zeros(self.AB, U8)
            jn, jc = g.add(s['cj'], one)
            vjn = g.any(g.AND(g.eq(self.skeys, jn), s['v']))
            jwrap = g.OR(jc, g.NOT(vjn))
            inn, ic = g.add(s['ci'], one)
            vin = g.any(g.AND(g.eq(self.skeys, inn), s['v']))
            iwrap = g.AND(jwrap, g.OR(ic, g.NOT(vin)))
            ch = g.OR(s['changed'], wrote)
            s['cj'] = g.mux(jwrap, zero, jn)
            s['ci'] = g.mux(jwrap, g.mux(iwrap, zero, inn), s['ci'])
            s['closed'] = g.OR(s['closed'], g.AND(iwrap, g.NOT(ch)))
            s['changed'] = g.AND(ch, g.NOT(iwrap))
        return dict(write=int(wrote), match=int(match), full=int(full), ok=int(ok), ovf=int(ovf),
                    round_end=int(iwrap))

    def _analyze(self, P):
        """Wire lanes, live-cone matrix and live cost of every wire of module P."""
        g, K = self.g, self.K
        with g.region('edit_eval'):
            vals = list(self.base4)
            for gi in range(K):
                cur = np.array(vals)
                ra = g.read(g.eq(self.wkeys[:len(vals)], P[gi, 0]), cur)   # EDI04 neural read
                rb = g.read(g.eq(self.wkeys[:len(vals)], P[gi, 1]), cur)
                vals.append(g.N(ra, rb))
            T = np.array(vals)
        with g.region('edit_live'):
            L = np.eye(4 + K, dtype=U8)
            for gi in reversed(range(K)):
                act = L[:, 4 + gi]
                dab = g.OR(g.eq(self.wkeys, P[gi, 0]), g.eq(self.wkeys, P[gi, 1]))
                L = g.OR(L, g.AND(act[:, None], dab[None, :]))
            cost = g.popcount(L[:, 4:], self.LB)
        return T, L, cost

    def _load(self, prog, out):
        g, s, K = self.g, self.s, self.K
        P = np.array([[bits(a, self.WB), bits(b, self.WB)] for a, b in prog], dtype=U8)
        o = bits(out, self.WB)
        with g.region('load'):
            free = g.first(g.NOT(s['loaded']))
            anyfree = g.any(free)
            lim = np.array([bits(4 + i, self.WB) for i in range(K)], dtype=U8)
            okg = g.AND(g.less(P[:, 0], lim), g.less(P[:, 1], lim))
            valid = g.AND(g.all(okg), g.less(o, bits(4 + K, self.WB)))
        T, L, cost = self._analyze(P)
        with g.region('load'):
            oc = g.read(g.eq(self.wkeys, o), cost)
            wm = free
            s['prog'] = g.mux(wm[:, None, None, None], P, s['prog'])
            s['out'] = g.mux(wm[:, None], o, s['out'])
            s['orig'] = g.mux(wm[:, None], o, s['orig'])
            s['cur'] = g.mux(wm[:, None], oc, s['cur'])
            s['loaded'] = g.OR(s['loaded'], wm)
            s['fault'] = g.mux(wm, np.full_like(wm, g.NOT(valid)), s['fault'])
            s['done'] = g.AND(s['done'], g.NOT(wm))
            s['committed'] = g.AND(s['committed'], g.NOT(wm))
            s['hit'] = g.AND(s['hit'], g.NOT(wm))
        return dict(load_rejected=int(g.NOT(anyfree)), fault=int(g.NOT(valid)), slot=num(g.read(free, self.mkeys)) if int(anyfree) else -1)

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
            eqv = g.eq(T, tgt)                                   # full 4-lane certificate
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
            with g.region('lookup'):
                f = np.repeat(tgt, 2 ** (self.n - 2))            # wiring: embed 2-input table
                hitv = g.AND(s['v'], g.eq(s['key'], f))
                h = g.any(hitv)
                oc = g.read(hitv, s['cost'])
                s['hit'] = g.mux(sel, np.full_like(sel, h), s['hit'])
                s['opt'] = g.mux(sel[:, None], oc, s['opt'])
            res.update(hit=int(h), opt=num(oc))
        return res

    # ------------------------------------------------------------------ H_clock
    def tick(self, env=None):
        """One transition.  `env` is None, ('load', prog, out) or ('txn', s, c, p)."""
        g, s = self.g, self.s
        e_load = U8(1 if env is not None and env[0] == 'load' else 0)
        e_txn = U8(1 if env is not None and env[0] == 'txn' else 0)
        with g.region('schedule'):
            ready = g.AND(g.AND(s['loaded'], g.NOT(s['done'])), g.NOT(s['fault']))
            any_ready = g.any(ready)
            cons = g.AND(s['inited'], g.NOT(s['closed']))
            busy = g.OR(e_load, e_txn)
            do_load = e_load
            do_txn = g.AND(e_txn, g.NOT(e_load))
            do_cons = g.AND(cons, g.NOT(busy))
            do_edit = g.AND(any_ready, g.AND(g.NOT(cons), g.NOT(busy)))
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
        else:
            act, res = 'idle', {}
        self.action_counts[act] = self.action_counts.get(act, 0) + 1
        res['action'] = act
        return res

    def halted(self):
        s = self.s
        ready = (s['loaded'] & (1 - s['done']) & (1 - s['fault'])).any()
        return not ready and (not s['inited'] or s['closed'])

    def state_bits(self):
        return {k: int(np.asarray(v).size * (16 if v.dtype == np.int16 else 1)) for k, v in self.s.items()}
