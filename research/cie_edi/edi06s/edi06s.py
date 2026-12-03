"""CIE-EDI06S — structural, dependency, observational and proof geometry on the EDI06 machine.

EDI06S is the EDI06 persistent computer (same cell, same state, same tick interface)
with one added subsystem: a **structural node table**. It answers the supplemental
directive's finding that sparse semantic memory still keys every entry by a complete
2^n-lane truth table.

Identity
--------
- A node's identity is its slot id. Its executable definition is the pair of child
  class ids, so `NAND(child a, child b)` is evaluable without any truth table.
- Leaves are nodes 0..n-1 (x_i), n (constant 0) and n+1 (constant 1).
- Every node carries a class id `n_rep`, a stable executable identity. It is never
  renamed after it is assigned.

Ingestion (one H_env packet 'ckt' loads a circuit; then one gate per tick)
---------------------------------------------------------------------------
Each gate is processed in five stages.

1. **Resolve.** Gate references are resolved through `gmap` to class ids. They are put
   in canonical order (a <= b), which is commutativity.
2. **Proof rules.** Verified local identities (Lean `E06S_Struct`):
   - NAND(x,0)=1;
   - NAND(1,1)=0;
   - NAND(x,1)=NAND(x,x);
   - NAND(¬y,¬y)=y;
   - NAND(x,¬x)=1.
   A rule result needs no observation.
3. **Structural hashing.** CAM match on the child pair. A hit returns the stored class
   (congruence: equal children give an equal function). No observation is needed.
4. **Observation.** On a miss, the signature is the node's values at the active
   observation points, computed by one NAND per lane from the children's signatures.
   The candidate is the class representative with the same signature. By invariant
   there is at most one: representatives are pairwise signature-distinct.
   - No candidate: the node is a new class. This is refutation-sound: a differing
     signature lane proves the functions differ.
   - Candidate, with the observation complete (all 2^n points active): merge. Complete
     observation is sufficient.
   - Candidate, with the observation incomplete:
     - `selective`: run an **exhaustive cone check**. It covers only the 2^s
       assignments of the joint structural support (the other variables are
       irrelevant, by the support theorem) and evaluates only the joint cone.
       - Equal: merge.
       - Different: the counterexample becomes a new observation point. Every stored
         node gains one signature lane, and the gate is retried on the next tick.
     - `sig_trust` (NEGATIVE CONTROL): merge without a check.
5. **Write.** A new class gets a fresh slot.
   - A merged node is written as a retained alternative member only when `retain`
     is set. A later structural hit on it then skips observation and checking.
   - With `retain`, the class's `c_best` member (smallest shared cone, circuit cost)
     is updated by an extraction step that measures cones by backward marking.

Policies (matched, same datapaths)
----------------------------------
| Policy | Observation | Exact? |
|---|---|---|
| `full` (S0) | all 2^n points, static | sound and complete |
| `proof` (S1) | none; rules and strash only | sound, incomplete |
| `selective` (S2) | counterexample-driven points, plus support-reduced cone checks | sound and complete |
| `sig_trust` | signature agreement treated as equality | NEGATIVE CONTROL, unsound |

Host channels: those of EDI06, plus the H_env packet ('ckt', gates, out, length) and the
H_init constants `policy`, `retain`, `rules` and initial observation points `p0`.
Python branches only on gate-computed bits.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'edi06'))
sys.path.insert(2, str(Path(__file__).resolve().parent.parent / 'edi05'))
from gates import Gates, bits, num          # noqa: E402  (EDI05 substrate, unchanged)
from machine import U8                      # noqa: E402
from edi06 import EDI06                     # noqa: E402

POLICIES = ['full', 'proof', 'selective', 'sig_trust']


def keys(count, width):
    return np.array([bits(i, width) for i in range(count)], dtype=U8)


class EDI06S(EDI06):
    FIELDS = EDI06.FIELDS + ['n_v', 'n_int', 'n_a', 'n_b', 'n_rep', 'n_isrep', 'n_sig', 'n_supp', 'n_tree', 'n_tsat',
                             'c_best', 'obs', 'pact', 'cbuf', 'cout', 'clen', 'cload', 'cdone', 'cfault', 'cid',
                             'gptr', 'gmap', 'n_full_seen', 'wbuf', 'wlen', 'wout']

    def __init__(self, n=3, cap=256, cb=8, modules=256, k=8, wrap_overflow=False, layered=True, sketch=True,
                 cert_cut=False, nodes=64, kc=8, circuits=4, policy='selective', retain=False, rules=True,
                 pmax=None, p0=(), support_cut=False):
        super().__init__(n=n, cap=cap, cb=cb, modules=modules, k=k, wrap_overflow=wrap_overflow, layered=layered,
                         sketch=sketch, cert_cut=cert_cut)
        assert policy in POLICIES and nodes >= n + 2
        self.policy, self.retain, self.rules = policy, bool(retain), bool(rules)
        self.support_cut = support_cut                             # NEGATIVE CONTROL ONLY
        self.NC, self.KC, self.CM = nodes, kc, circuits
        self.IB = max(1, (nodes - 1).bit_length())                 # node / class id bits
        self.RN = n + 2 + kc                                       # circuit reference space
        self.RB = max(1, (self.RN - 1).bit_length())
        self.GB = max(1, kc.bit_length())                          # gate index / length bits
        self.CMB = max(1, (circuits - 1).bit_length())
        self.SW = 2 ** n if policy == 'full' else min(pmax or 2 ** n, 2 ** n)   # signature lanes
        self.SPB = max(1, (self.SW - 1).bit_length())
        self.TB = 16                                               # tree-cost bits (saturating)
        self.DB2 = nodes.bit_length()                              # cone-size bits
        # fixed wiring
        self.nkeys, self.rkeys, self.gkeys2 = keys(nodes, self.IB), keys(self.RN, self.RB), keys(kc, self.GB)
        self.ckeys, self.pkeys = keys(circuits, self.CMB), keys(self.SW, self.SPB)
        self.C0, self.C1 = bits(n, self.IB), bits(n + 1, self.IB)
        allpts = np.array([bits(i, n) for i in range(2 ** n)], dtype=U8)       # lane l <-> assignment (x0 = MSB)
        self.allpts = allpts
        s = self.s
        s.update(n_v=np.zeros(nodes, U8), n_int=np.zeros(nodes, U8), n_a=np.zeros((nodes, self.IB), U8),
                 n_b=np.zeros((nodes, self.IB), U8), n_rep=np.zeros((nodes, self.IB), U8), n_isrep=np.zeros(nodes, U8),
                 n_sig=np.zeros((nodes, self.SW), U8), n_supp=np.zeros((nodes, n), U8),
                 n_tree=np.zeros((nodes, self.TB), U8), n_tsat=np.zeros(nodes, U8),
                 c_best=np.zeros((nodes, self.IB), U8), obs=np.zeros((self.SW, n), U8), pact=np.zeros(self.SW, U8),
                 cbuf=np.zeros((circuits, kc, 2, self.RB), U8), cout=np.zeros((circuits, self.RB), U8),
                 clen=np.zeros((circuits, self.GB), U8), cload=np.zeros(circuits, U8), cdone=np.zeros(circuits, U8),
                 cfault=np.zeros(circuits, U8), cid=np.zeros((circuits, self.IB), U8), gptr=np.zeros(self.GB, U8),
                 gmap=np.zeros((self.RN, self.IB), U8), n_full_seen=np.zeros((), U8),
                 wbuf=np.zeros((kc, 2, self.RB), U8), wlen=np.zeros(self.GB, U8), wout=np.zeros(self.RB, U8))
        if policy == 'full':
            s['obs'] = allpts.copy(); s['pact'][:] = 1
        else:
            # H_init precondition: seeded points pairwise distinct.  The completeness test
            # `all(pact)` over 2^n lanes is sound only if active points are distinct (Lean
            # `count_complete_needs_distinct`); refinement points are fresh by construction
            # (Lean `cex_fresh`), so the precondition on p0 maintains the invariant.
            if len({tuple(int(v) for v in p) for p in p0}) != len(p0):
                raise ValueError('H_init: seeded observation points must be pairwise distinct')
            for i, p in enumerate(p0):
                s['obs'][i] = np.asarray(p, U8); s['pact'][i] = 1
        self._init_nodes()
        self.counters.update(ing_gates=0, rule_zero=0, rule_one_one=0, rule_one=0, rule_dneg=0, rule_comp=0,
                             commute=0, strash_hit=0, strash_hit_member=0, new_class=0, merge_complete_obs=0,
                             merge_checked=0, merge_trusted=0, checks=0, check_equal=0, check_refuted=0,
                             points_added=0, check_lanes=0, check_cone_nodes=0, retained=0, best_updates=0,
                             node_full=0, points_full=0, eval_lanes_sig=0, eval_lanes_refine=0,
                             eval_lanes_check=0, compare_lanes=0)
        self.check_log = []

    # ------------------------------------------------------------------ H_init
    def _init_nodes(self):
        """Constant wiring of the leaf nodes x_0..x_{n-1}, 0, 1 (H_init, like init_leaves)."""
        s, n = self.s, self.n
        for i in range(n + 2):
            s['n_v'][i] = 1; s['n_isrep'][i] = 1; s['n_rep'][i] = bits(i, self.IB); s['c_best'][i] = bits(i, self.IB)
            if i < n:
                s['n_supp'][i, i] = 1
        self._leaf_lanes()
        s['gmap'][:n + 2] = self.nkeys[:n + 2]

    def _leaf_lanes(self):
        s, n = self.s, self.n
        for i in range(n):
            s['n_sig'][i] = s['obs'][:, i] & s['pact']
        s['n_sig'][n] = 0; s['n_sig'][n + 1] = s['pact']

    def save(self, path):
        np.savez(path, **self.s, _meta=np.array([self.n, self.C, self.CB, self.M, self.K, int(self.wrap_overflow),
                                                 int(self.layered), int(self.sketch), self.NC, self.KC, self.CM,
                                                 POLICIES.index(self.policy), int(self.retain), int(self.rules),
                                                 self.SW]))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n, C, CB, M, K, wrap, lay, sk, NC, KC, CM, pol, ret, rul, PW = (int(x) for x in z['_meta'])
        m = cls(n=n, cap=C, cb=CB, modules=M, k=K, wrap_overflow=bool(wrap), layered=bool(lay), sketch=bool(sk),
                nodes=NC, kc=KC, circuits=CM, policy=POLICIES[pol], retain=bool(ret), rules=bool(rul), pmax=PW)
        for k in cls.FIELDS:
            m.s[k] = z[k].copy()
        m.g = Gates(tuple(int(x) for x in m.s['weights']))
        return m

    # ------------------------------------------------------------------ helpers (gate compositions)
    def _oh(self, keyset, idx):
        return self.g.eq(keyset, idx)

    def _last(self, a):
        return self.g.first(a[::-1])[::-1]

    def _popcount_tree(self, x, width):
        """Adder-tree popcount of a 0/1 vector (vectorized ripple adders per tree level)."""
        g = self.g
        v = np.zeros((len(x), width), U8); v[:, -1] = x
        while v.shape[0] > 1:
            if v.shape[0] % 2:
                v = np.concatenate((v, np.zeros((1, width), U8)))
            v, _ = g.add(v[::2], v[1::2])
        return v[0]

    # ------------------------------------------------------------------ H_env: circuit load
    def _cload(self, gates, out, length):
        """Store a circuit in the first free circuit slot and validate it by gates:
        every gate j < length must reference only leaves or earlier gates (< n+2+j),
        and the output must reference a leaf or a gate < length."""
        g, s, n = self.g, self.s, self.n
        gates = np.asarray(gates, U8); out = np.asarray(out, U8); length = np.asarray(length, U8)
        with g.region('ckt_load'):
            free = g.first(g.NOT(s['cload']))
            ok_slot = g.any(free)
            bound = np.array([bits(n + 2 + j, self.RB + 1) for j in range(self.KC)], dtype=U8)
            pad = lambda r: np.concatenate((np.zeros(r.shape[:-1] + (1,), U8), r), axis=-1)
            in_len = g.less(np.array([bits(j, self.GB) for j in range(self.KC)], dtype=U8), length)
            fwd_ok = g.AND(g.less(pad(gates[:, 0]), bound), g.less(pad(gates[:, 1]), bound))
            gates_ok = g.all(g.OR(g.NOT(in_len), fwd_ok))
            lim, _ = g.add(pad(length), bits(n + 2, self.RB + 1))
            out_ok = g.less(pad(out), lim)
            nonempty = g.any(length)
            valid = g.AND(gates_ok, g.AND(out_ok, nonempty))
            w = free
            s['cbuf'] = g.mux(w[:, None, None, None], gates, s['cbuf'])
            s['cout'] = g.mux(w[:, None], out, s['cout'])
            s['clen'] = g.mux(w[:, None], length, s['clen'])
            s['cload'] = g.OR(s['cload'], w)
            s['cdone'] = g.AND(s['cdone'], g.NOT(w))
            s['cfault'] = g.OR(g.AND(s['cfault'], g.NOT(w)), g.AND(w, g.NOT(valid)))
        return dict(slot=int(np.flatnonzero(free)[0]) if int(ok_slot) else -1, valid=int(valid))

    # ------------------------------------------------------------------ ingestion (one gate per tick)
    def _ingest(self, ready):
        g, s, n = self.g, self.s, self.n
        with g.region('ingest'):
            msel = g.first(ready)
            start = g.NOT(g.any(s['gptr']))
        if int(start):                                            # working-circuit register, loaded once per circuit
            with g.region('ingest_fetch'):
                s['wbuf'] = g.read(msel, s['cbuf']); s['wlen'] = g.read(msel, s['clen']); s['wout'] = g.read(msel, s['cout'])
        with g.region('ingest'):
            buf = s['wbuf']                                       # [KC, 2, RB]
            gsel = self._oh(self.gkeys2, s['gptr'])
            ra, rb = g.read(gsel, buf[:, 0]), g.read(gsel, buf[:, 1])
            a = g.read(self._oh(self.rkeys, ra), s['gmap'])
            b = g.read(self._oh(self.rkeys, rb), s['gmap'])
            sw = g.less(b, a)
            a, b = g.mux(sw, b, a), g.mux(sw, a, b)              # commutativity: canonical order
        self.counters['ing_gates'] += 1
        self.counters['commute'] += int(sw)
        res = dict(module=int(np.flatnonzero(msel)[0]), gate=num(s['gptr']), a=num(a), b=num(b))
        result, how = self._resolve(a, b, res)
        if result is None:                                    # refinement step: gate stays pending
            res['outcome'] = how
            return res
        res['outcome'], res['result'] = how, num(result)
        with g.region('ingest'):
            gp, _ = g.add(np.concatenate((np.zeros(self.RB - self.GB, U8), s['gptr'])), bits(n + 2, self.RB))
            slot = self._oh(self.rkeys, gp)
            s['gmap'] = g.mux(slot[:, None], result, s['gmap'])
            nxt, _ = g.add(s['gptr'], bits(1, self.GB))
            fin = g.eq(nxt, s['wlen'])
            outv = g.read(self._oh(self.rkeys, s['wout']), s['gmap'])
            s['cid'] = g.mux(g.AND(msel, fin)[:, None], outv, s['cid'])
            s['cdone'] = g.OR(s['cdone'], g.AND(msel, fin))
            s['gptr'] = g.mux(fin, np.zeros(self.GB, U8), nxt)
        res['finished'] = int(fin)
        return res

    def _node_kids(self, x):
        g, s = self.g, self.s
        sel = self._oh(self.nkeys, x)
        return g.any(g.AND(sel, s['n_int'])), g.read(sel, s['n_a']), g.read(sel, s['n_b'])

    def _resolve(self, a, b, res):
        """Rules -> strash -> observation -> (check | refine) -> write.  Returns
        (class id, outcome) or (None, 'refine') when a counterexample point was added."""
        g, s = self.g, self.s
        if self.rules:
            with g.region('rules'):
                a0, b0 = g.eq(a, self.C0), g.eq(b, self.C0)
                a1, b1 = g.eq(a, self.C1), g.eq(b, self.C1)
                zero = g.OR(a0, b0)
                one1 = g.AND(a1, b1)
                one = g.AND(g.OR(a1, b1), g.NOT(one1))
                x = g.mux(a1, b, a)                                   # the non-constant operand
                a, b = g.mux(one, x, a), g.mux(one, x, b)            # NAND(x,1) = NAND(x,x)
                ia, aa, ab = self._node_kids(a)
                ib, ba, bb = self._node_kids(b)
                nota = g.AND(ia, g.eq(aa, ab))                       # a = NOT(aa)
                notb = g.AND(ib, g.eq(ba, bb))
                same = g.eq(a, b)
                dneg = g.AND(same, nota)                              # NAND(NOT y, NOT y) = y
                comp = g.OR(g.AND(notb, g.eq(ba, a)), g.AND(nota, g.eq(aa, b)))   # NAND(x, NOT x) = 1
                fired = g.OR(zero, g.OR(one1, g.OR(dneg, comp)))
                val = g.mux(zero, self.C1, g.mux(one1, self.C0, g.mux(dneg, aa, self.C1)))
            if int(one):
                self.counters['rule_one'] += 1
            if int(fired):
                tag = 'rule_zero' if int(zero) else 'rule_one_one' if int(one1) else 'rule_dneg' if int(dneg) else 'rule_comp'
                self.counters[tag] += 1
                return val, tag
        with g.region('strash'):
            hit = g.AND(g.AND(s['n_v'], s['n_int']), g.AND(g.eq(s['n_a'], a), g.eq(s['n_b'], b)))
            anyhit = g.any(hit)
        if int(anyhit):
            with g.region('strash'):
                h1 = g.first(hit)
                cls = g.read(h1, s['n_rep'])
                member = g.NOT(g.read(h1, s['n_isrep']))
            self.counters['strash_hit'] += 1
            self.counters['strash_hit_member'] += int(member)
            return cls, 'strash_hit'
        with g.region('signature'):
            sa, sb = self._oh(self.nkeys, a), self._oh(self.nkeys, b)
            supp = g.OR(g.read(sa, s['n_supp']), g.read(sb, s['n_supp']))
        if self.policy == 'proof':                                     # no observation at all
            return self._write(a, b, np.zeros(self.SW, U8), supp, None), 'new_class'
        with g.region('signature'):
            idx = np.flatnonzero(s['pact'])                           # lane gating by the point register
            sig = np.zeros(self.SW, U8)
            if len(idx):
                sig[idx] = g.N(g.read(sa, s['n_sig'][:, idx]), g.read(sb, s['n_sig'][:, idx]))
            self.counters['eval_lanes_sig'] += len(idx)
        with g.region('observe'):
            cm = g.AND(g.AND(s['n_v'], s['n_isrep']),
                       g.eq(s['n_sig'][:, idx], sig[idx]) if len(idx) else np.ones(self.NC, U8))
            anyc = g.any(cm)
            self.counters['compare_lanes'] += len(idx) * self.NC
            complete = g.all(s['pact']) if self.SW == 2 ** self.n else np.zeros((), U8)
        if not int(anyc):
            return self._write(a, b, sig, supp, None), 'new_class'
        with g.region('observe'):
            cand = g.read(g.first(cm), self.nkeys)
        if int(complete):
            self.counters['merge_complete_obs'] += 1
            return self._write(a, b, sig, supp, cand), 'merge_complete_obs'
        if self.policy == 'sig_trust':                                 # NEGATIVE CONTROL: no check
            self.counters['merge_trusted'] += 1
            return self._write(a, b, sig, supp, cand), 'merge_trusted'
        equal, cex = self._check(a, b, cand, supp, res)
        if int(equal):
            self.counters['merge_checked'] += 1
            return self._write(a, b, sig, supp, cand), 'merge_checked'
        self._refine(cex)
        return None, 'refine'

    # ------------------------------------------------------------------ exhaustive cone check
    def _cone(self, roots):
        """Backward marking from `roots` (one-hot OR) through the child pointers."""
        g, s = self.g, self.s
        with g.region('check_cone'):
            mark = roots.copy(); todo = g.AND(roots, s['n_int']); visited = []
            while int(g.any(todo)):
                j = self._last(todo)                                    # highest pending node
                jid = g.read(j, self.nkeys)
                ja, jb = g.read(j, s['n_a']), g.read(j, s['n_b'])
                visited.append((jid, ja, jb))
                kids = g.OR(self._oh(self.nkeys, ja), self._oh(self.nkeys, jb))
                new = g.AND(kids, g.NOT(mark))
                mark = g.OR(mark, new)
                todo = g.OR(g.AND(todo, g.NOT(j)), g.AND(new, s['n_int']))
        self._visited = visited[::-1]                                   # strictly decreasing ids -> ascending
        return mark

    def _check(self, a, b, c, supp, res):
        """Exhaustive evaluation of NAND(a, b) and c on all 2^s assignments of their joint
        structural support S (other inputs fixed at 0), inside the joint cone only."""
        g, s, n = self.g, self.s, self.n
        with g.region('check_setup'):
            sc = self._oh(self.nkeys, c)
            S = supp if self.support_cut else g.OR(supp, g.read(sc, s['n_supp']))   # cut: candidate's support dropped
            # rank of each support variable inside S (prefix popcount) -> which pattern bit drives it
            SB = max(1, n.bit_length())
            rank = np.zeros((n, SB), U8); acc = np.zeros(SB, U8)
            for i in range(n):
                rank[i] = acc
                inc = np.zeros(SB, U8); inc[-1] = S[i]
                acc, _ = g.add(acc, inc)
            ssz = num(acc)                                              # |S| (gate-computed)
            L = 2 ** ssz
            pat = np.array([bits(t, max(ssz, 1)) for t in range(L)], dtype=U8).T if ssz else np.zeros((1, 1), U8)
            pat = pat[::-1] if ssz else pat                             # row r = bit r (LSB first) of t
            rkeys = keys(max(ssz, 1), SB)
            lanes = np.zeros((n, L), U8)
            for i in range(n):
                row = g.read(g.eq(rkeys, rank[i]), pat)                 # pattern row of rank(i)
                lanes[i] = g.AND(S[i], row)
        roots = g.OR(g.OR(self._oh(self.nkeys, a), self._oh(self.nkeys, b)), sc)
        cone = self._cone(roots)
        with g.region('check_eval'):
            # cone-local scratch: rows = the n+2 leaves, then the cone's internal nodes in id order;
            # child pointers are translated to scratch rows by an associative match on the row ids
            order = self._visited
            rid = np.concatenate((self.nkeys[:n + 2], np.array([v[0] for v in order], U8).reshape(-1, self.IB)))
            V = np.zeros((len(rid), L), U8)
            V[:n] = lanes; V[n + 1] = 1                                 # leaf wiring
            for r, (jid, ja, jb) in enumerate(order, n + 2):
                V[r] = g.N(g.read(g.eq(rid[:r], ja), V[:r]), g.read(g.eq(rid[:r], jb), V[:r]))
            newv = g.N(g.read(g.eq(rid, a), V), g.read(g.eq(rid, b), V))
            cv = g.read(g.eq(rid, c), V)
            diff = g.XOR(newv, cv)
            equal = g.NOT(g.any(diff))
            cex = np.zeros(n, U8)
            if not int(equal):
                lane = g.first(diff)
                cex = g.read(lane, lanes.T)                              # the separating assignment
        self.counters['checks'] += 1
        self.counters['check_equal' if int(equal) else 'check_refuted'] += 1
        self.counters['check_lanes'] += L
        self.counters['eval_lanes_check'] += L * (len(order) + 1)
        self.counters['check_cone_nodes'] += len(order)
        self.check_log.append(dict(a=num(a), b=num(b), cand=num(c), support=ssz, cone=int(len(order)),
                                   equal=int(equal), cex=cex.tolist()))
        res.update(check_support=ssz, check_cone=int(len(order)), check_equal=int(equal))
        return equal, cex

    def _refine(self, x):
        """Counterexample-guided observation: activate a new point and extend every
        stored node's signature by one lane (topological, one NAND per node)."""
        g, s, n = self.g, self.s, self.n
        with g.region('refine'):
            free = g.first(g.NOT(s['pact']))
            if not int(g.any(free)):
                self.counters['points_full'] += 1
                raise RuntimeError('observation point register full')
            s['obs'] = g.mux(free[:, None], x, s['obs'])
            s['pact'] = g.OR(s['pact'], free)
            col = np.zeros(self.NC, U8)
            col[:n] = x; col[n + 1] = 1
            reps = np.flatnonzero(g.AND(g.AND(s['n_v'], s['n_int']), s['n_isrep']))   # clock gating
            for j in reps:                                              # representatives only: member
                sj = self._oh(self.nkeys, self.nkeys[j])                # signatures are never read
                ja, jb = g.read(sj, s['n_a']), g.read(sj, s['n_b'])
                col[j] = g.N(g.read(self._oh(self.nkeys, ja), col), g.read(self._oh(self.nkeys, jb), col))
            col = g.AND(col, g.AND(s['n_v'], s['n_isrep']))
            s['n_sig'] = g.mux(free[None, :], col[:, None], s['n_sig'])
        self.counters['points_added'] += 1
        self.counters['eval_lanes_refine'] += len(reps)

    # ------------------------------------------------------------------ write
    def _write(self, a, b, sig, supp, cand):
        """New class (cand None) or verified merge into class `cand`.  Merged nodes are
        written only under the retention policy (as alternative members)."""
        g, s = self.g, self.s
        merge = cand is not None
        if merge and not self.retain:
            return cand
        with g.region('write'):
            free = g.first(g.NOT(s['n_v']))
            if not int(g.any(free)):
                self.counters['node_full'] += 1
                s['n_full_seen'] = np.ones((), U8)
                raise RuntimeError('node table full')
            wid = g.read(free, self.nkeys)
            cls = cand if merge else wid
            sa, sb = self._oh(self.nkeys, a), self._oh(self.nkeys, b)
            t1, o1 = g.add(g.read(sa, s['n_tree']), g.read(sb, s['n_tree']))
            t2, o2 = g.add(t1, bits(1, self.TB))
            tsat = g.OR(g.OR(o1, o2), g.OR(g.any(g.AND(sa, s['n_tsat'])), g.any(g.AND(sb, s['n_tsat']))))
            w = free[:, None]
            s['n_a'] = g.mux(w, a, s['n_a']); s['n_b'] = g.mux(w, b, s['n_b'])
            s['n_rep'] = g.mux(w, cls, s['n_rep'])
            s['n_sig'] = g.mux(w, sig, s['n_sig']); s['n_supp'] = g.mux(w, supp, s['n_supp'])
            s['n_tree'] = g.mux(w, t2, s['n_tree']); s['n_tsat'] = g.mux(free, np.full_like(free, tsat), s['n_tsat'])
            s['n_int'] = g.OR(s['n_int'], free); s['n_v'] = g.OR(s['n_v'], free)
            s['n_isrep'] = g.OR(g.AND(s['n_isrep'], g.NOT(free)), g.AND(free, np.full_like(free, U8(0 if merge else 1))))
            if not merge:
                s['c_best'] = g.mux(w, wid, s['c_best'])
        if merge:
            self.counters['retained'] += 1
            self._extract(cand, wid)
        else:
            self.counters['new_class'] += 1
        return cls

    def _extract(self, c, w):
        """Lifecycle choice of the class's executable member: keep the member with the
        smallest shared cone (circuit cost).  The class id itself never changes."""
        g, s = self.g, self.s
        sc = self._oh(self.nkeys, c)
        best = g.read(sc, s['c_best'])
        cw = self._popcount_tree(g.AND(self._cone(self._oh(self.nkeys, w)), s['n_int']), self.DB2)
        cb_ = self._popcount_tree(g.AND(self._cone(self._oh(self.nkeys, best)), s['n_int']), self.DB2)
        with g.region('extract'):
            better = g.less(cw, cb_)
            s['c_best'] = g.mux(g.AND(sc, better)[:, None], w, s['c_best'])
        self.counters['best_updates'] += int(better)

    # ------------------------------------------------------------------ H_clock
    def tick(self, env=None):
        """One transition.  Priority: env packet > ingest > construction > edit > reorganize."""
        g, s = self.g, self.s
        e_ckt = U8(1 if env is not None and env[0] == 'ckt' else 0)
        with g.region('schedule'):
            cready = g.AND(g.AND(s['cload'], g.NOT(s['cdone'])), g.NOT(s['cfault']))
            any_c = g.AND(g.any(cready), U8(1 - int(env is not None)))
        if int(e_ckt):
            self.steps += 1
            res = self._cload(env[1], env[2], env[3]); res['action'] = 'ckt'
            self.action_counts['ckt'] = self.action_counts.get('ckt', 0) + 1
            return res
        if int(any_c):
            self.steps += 1
            res = self._ingest(cready); res['action'] = 'ingest'
            self.action_counts['ingest'] = self.action_counts.get('ingest', 0) + 1
            return res
        return super().tick(env)

    def halted(self):
        s = self.s
        busy = (s['cload'] & (1 - s['cdone']) & (1 - s['cfault'])).any()
        return not busy and super().halted()

    # ------------------------------------------------------------------ accounting
    def node_bits(self):
        """Persistent bits per node of the structural table."""
        return 2 + 3 * self.IB + 1 + self.SW + self.n + self.TB + 1 + self.IB
