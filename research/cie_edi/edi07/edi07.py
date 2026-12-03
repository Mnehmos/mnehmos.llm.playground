"""CIE-EDI07 — endogenous proof construction on the EDI06S machine.

EDI06S showed a split. A signature lane refutes equivalence cheaply. Proving
equivalence by observation, however, takes an exhaustive check over the joint support,
and in selective mode such a check is the only observational route to a merge. EDI07
adds a **lemma memory**: the machine turns verified equivalences into universal rewrite
rules and reuses them, so recurring equivalences need no further observation.
(Measured afterwards: checks are a small share of the activations; refinement after
*refuted* checks dominates at n = 10, and rules cannot replace a refutation. See README.)

Learning (after every `merge_checked`; a programmed mechanism with discovered content)
-------------------------------------------------------------------------------------
1. **Dependency analysis.** Backward marking gives the cone of the new node
   N = NAND(a, b) and the cone of the class c. Shared nodes are those in both cones.
   The *exclusive* parts are the nodes in only one cone; the virtual root N is
   exclusive by definition.
2. **Abstraction (scope).** The frontier is every child of an exclusive node that is
   not itself exclusive. Frontier nodes become formal variables v_0..v_{k-1}.
   - LHS = N's exclusive DAG over the variables.
   - RHS = c's exclusive DAG, or a single variable when c is shared.
   - Rules are bounded: k <= KV variables, at most EP nodes per side.
3. **Generalization certificate.** Both sides are evaluated on all 2^k assignments of
   the *formal* variables.
   - If they agree, the rule is a universal identity and every instance is sound by
     substitution (Lean O15 `table_identity_subst`).
   - If they disagree, the instance equivalence depended on relations among the
     frontier nodes (O15 `partial_identity_not_stable`). It is recorded as
     instance-only, not learned.
4. **Consolidation.** Duplicate rules are not stored. The rule memory has a fixed
   capacity; when it is full, learning stops (no reclamation in EDI07).

Use (at ingestion, after the built-in rules and a structural-hash miss)
-----------------------------------------------------------------------
- Each stored rule's LHS is matched at the pending node (a, b). Matching is
  unordered at every pattern node (commutativity) and requires consistent variable
  bindings.
- The RHS is then instantiated **only through structural-hash lookups**. If a lookup
  misses, the rule does not apply and nothing is created.
- A successful match proves N ≡ class(RHS) with no observation: no signature
  comparison, no check and no counterexample.

Verdicts are three-way, and every node records its justification in `n_just` (and the
rule slot in `n_rule` for a learned-rule merge):
- *verified equivalence*: built-in rule, structural hash, learned rule, check, or
  complete observation;
- *refuted*: a signature lane or a check counterexample;
- *unresolved*: signature agreement alone. This never authorizes a merge; it
  triggers a check.

Negative control: `gen_cut=True` stores rules **without** the generalization
certificate.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'edi06s'))
sys.path.insert(2, str(Path(__file__).resolve().parent.parent / 'edi06'))
sys.path.insert(3, str(Path(__file__).resolve().parent.parent / 'edi05'))
from gates import Gates, bits, num          # noqa: E402
from machine import U8                      # noqa: E402
from edi06s import EDI06S, POLICIES, keys   # noqa: E402

JUST = ['leaf', 'refuted_new_class', 'unresolved_new_class', 'learned_rule', 'check', 'complete_obs', 'trusted', 'none']


class EDI07(EDI06S):
    FIELDS = EDI06S.FIELDS + ['r_v', 'r_k', 'r_lhs', 'r_lv', 'r_lroot', 'r_rhs', 'r_rv', 'r_rroot', 'r_uses',
                              'r_key', 'n_just', 'n_rule']

    def __init__(self, *args, rule_cap=64, kv=6, ep=12, learn=True, use_rules=True, gen_cut=False, index=True,
                 rule_min_support=0, **kw):
        super().__init__(*args, **kw)
        self.RC, self.KV, self.EP = rule_cap, kv, ep
        self.learn, self.use_rules, self.gen_cut = learn, use_rules, gen_cut     # gen_cut: NEGATIVE CONTROL
        self.PRB = max(1, (kv + ep - 1).bit_length())
        self.KB = max(1, kv.bit_length())
        self.UB = 16
        self.index = index                                          # discrimination index on rule keys
        # Support gate (EXPLORATORY ABLATION, threshold chosen after the n = 6 cost diagnostic):
        # try lemmas only when the pending check would cover >= 2^rule_min_support lanes.
        self.rule_min_support = rule_min_support
        self.RIB = max(1, (rule_cap - 1).bit_length())
        self.rlkeys = keys(rule_cap, self.RIB)
        self.prkeys = keys(kv + ep, self.PRB)
        s = self.s
        s.update(r_v=np.zeros(rule_cap, U8), r_k=np.zeros((rule_cap, self.KB), U8),
                 r_lhs=np.zeros((rule_cap, ep, 2, self.PRB), U8), r_lv=np.zeros((rule_cap, ep), U8),
                 r_lroot=np.zeros((rule_cap, self.PRB), U8),
                 r_rhs=np.zeros((rule_cap, ep, 2, self.PRB), U8), r_rv=np.zeros((rule_cap, ep), U8),
                 r_rroot=np.zeros((rule_cap, self.PRB), U8), r_uses=np.zeros((rule_cap, self.UB), U8),
                 r_key=np.zeros((rule_cap, 2, 2), U8), n_just=np.zeros((self.NC, 3), U8),
                 n_rule=np.zeros((self.NC, self.RIB), U8))
        self.counters.update(rule_learned_hits=0, rule_result_is_candidate=0, ws_fetches=0, rule_attempts=0, rule_match_fail=0, rule_rhs_miss=0,
                             learn_attempts=0, learned=0, learn_too_large=0, learn_instance_only=0,
                             learn_duplicate=0, learn_full=0, learn_lanes=0, learn_skipped_full=0,
                             rule_gated_small_support=0)
        self.learn_log = []

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        np.savez(path, **self.s, _meta=np.array([self.n, self.C, self.CB, self.M, self.K, int(self.wrap_overflow),
                                                 int(self.layered), int(self.sketch), self.NC, self.KC, self.CM,
                                                 POLICIES.index(self.policy), int(self.retain), int(self.rules),
                                                 self.SW, self.RC, self.KV, self.EP, int(self.learn),
                                                 int(self.use_rules), int(self.index), int(self.gen_cut),
                                                 self.rule_min_support]))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        (n, C, CB, M, K, wrap, lay, sk, NC, KC, CM, pol, ret, rul, SW, RC, KV, EP, lrn, use, idx, gcut,
         rms) = (int(x) for x in z['_meta'])
        m = cls(n=n, cap=C, cb=CB, modules=M, k=K, wrap_overflow=bool(wrap), layered=bool(lay), sketch=bool(sk),
                nodes=NC, kc=KC, circuits=CM, policy=POLICIES[pol], retain=bool(ret), rules=bool(rul), pmax=SW,
                rule_cap=RC, kv=KV, ep=EP, learn=bool(lrn), use_rules=bool(use), index=bool(idx),
                gen_cut=bool(gcut), rule_min_support=rms)
        for k in cls.FIELDS:
            m.s[k] = z[k].copy()
        m.g = Gates(tuple(int(x) for x in m.s['weights']))
        return m

    def migrate_rules(self, other):
        """H_init migration: copy another machine's lemma memory (rules are n-independent)."""
        for k in ['r_v', 'r_k', 'r_lhs', 'r_lv', 'r_lroot', 'r_rhs', 'r_rv', 'r_rroot', 'r_key']:
            self.s[k] = other.s[k].copy()
        self.s['r_uses'] = np.zeros_like(self.s['r_uses'])

    # ------------------------------------------------------------------ justification record
    def _write(self, a, b, sig, supp, cand):
        """EDI06S write, plus the node's justification (and learned-rule id) in the same slot."""
        g, s = self.g, self.s
        merge = cand is not None
        if merge and not self.retain:
            return super()._write(a, b, sig, supp, cand)
        with g.region('write'):
            free = g.first(g.NOT(s['n_v']))
        cls = super()._write(a, b, sig, supp, cand)
        with g.region('write'):
            s['n_just'] = g.mux(free[:, None], bits(JUST.index(self._just), 3), s['n_just'])
            s['n_rule'] = g.mux(free[:, None], bits(self._rule_id, self.RIB), s['n_rule'])
        return cls

    # ------------------------------------------------------------------ resolution with lemma memory
    def _resolve(self, a, b, res):
        self._rule_id = 0
        self._just = 'none'
        return self._resolve_inner(a, b, res)

    def _resolve_inner(self, a, b, res):
        """EDI06S resolution with the learned-rule stage inserted after the structural hash."""
        g, s = self.g, self.s
        if self.rules:
            val, tag, (a, b) = self._builtin(a, b)
            if val is not None:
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
        return self._observe_stage(a, b, res)

    def _builtin(self, a, b):
        """The EDI06S built-in rules, factored out (identical gates)."""
        g = self.g
        with g.region('rules'):
            a0, b0 = g.eq(a, self.C0), g.eq(b, self.C0)
            a1, b1 = g.eq(a, self.C1), g.eq(b, self.C1)
            zero = g.OR(a0, b0)
            one1 = g.AND(a1, b1)
            one = g.AND(g.OR(a1, b1), g.NOT(one1))
            x = g.mux(a1, b, a)
            a, b = g.mux(one, x, a), g.mux(one, x, b)
            ia, aa, ab = self._node_kids(a)
            ib, ba, bb = self._node_kids(b)
            nota = g.AND(ia, g.eq(aa, ab))
            notb = g.AND(ib, g.eq(ba, bb))
            self._desc = (ia, nota, ib, notb)                        # reused by the rule index
            same = g.eq(a, b)
            dneg = g.AND(same, nota)
            comp = g.OR(g.AND(notb, g.eq(ba, a)), g.AND(nota, g.eq(aa, b)))
            fired = g.OR(zero, g.OR(one1, g.OR(dneg, comp)))
            val = g.mux(zero, self.C1, g.mux(one1, self.C0, g.mux(dneg, aa, self.C1)))
        if int(one):
            self.counters['rule_one'] += 1
        if int(fired):
            tag = 'rule_zero' if int(zero) else 'rule_one_one' if int(one1) else 'rule_dneg' if int(dneg) else 'rule_comp'
            self.counters[tag] += 1
            return val, tag, (a, b)
        return None, None, (a, b)

    def _observe_stage(self, a, b, res):
        """EDI06S signature / check / refine stage, followed by lemma learning on a
        checked merge."""
        g, s = self.g, self.s
        with g.region('signature'):
            sa, sb = self._oh(self.nkeys, a), self._oh(self.nkeys, b)
            supp = g.OR(g.read(sa, s['n_supp']), g.read(sb, s['n_supp']))
        if self.policy == 'proof':
            self._just = 'unresolved_new_class'                      # distinctness not established
            return self._write(a, b, np.zeros(self.SW, U8), supp, None), 'new_class'
        with g.region('signature'):
            idx = np.flatnonzero(s['pact'])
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
            self._just = 'refuted_new_class'
            return self._write(a, b, sig, supp, None), 'new_class'
        with g.region('observe'):
            cand = g.read(g.first(cm), self.nkeys)
        if int(complete):
            self.counters['merge_complete_obs'] += 1
            self._just = 'complete_obs'
            return self._write(a, b, sig, supp, cand), 'merge_complete_obs'
        if self.policy == 'sig_trust':
            self.counters['merge_trusted'] += 1
            self._just = 'trusted'
            return self._write(a, b, sig, supp, cand), 'merge_trusted'
        # unresolved (signature agreement only): try a proof by lemma before any check
        if self.use_rules and int(g.any(s['r_v'])) and self._support_gate(supp, cand):
            cls = self._apply_rules(a, b)
            if cls is not None:
                self.counters['rule_learned_hits'] += 1
                self.counters['rule_result_is_candidate'] += int(g.eq(cls, cand))
                self._just = 'learned_rule'
                return self._write(a, b, sig, supp, cls), 'learned_rule'
        equal, cex = self._check(a, b, cand, supp, res)
        if int(equal):
            self.counters['merge_checked'] += 1
            if self.learn:
                self._learn(a, b, cand)
            self._just = 'check'
            return self._write(a, b, sig, supp, cand), 'merge_checked'
        self._refine(cex)
        return None, 'refine'

    # ------------------------------------------------------------------ learning
    def _support_gate(self, supp, cand):
        """Gate-computed |supp(a,b) OR supp(c)| >= rule_min_support (always open when 0)."""
        if not self.rule_min_support:
            return True
        g, s = self.g, self.s
        SB = max(1, self.n.bit_length())
        with g.region('rule_gate'):
            S = g.OR(supp, g.read(self._oh(self.nkeys, cand), s['n_supp']))
            small = g.less(self._popcount_tree(S, SB), bits(self.rule_min_support, SB))
        if int(small):
            self.counters['rule_gated_small_support'] += 1
            return False
        return True

    def _learn(self, a, b, c):
        """Dependency analysis, abstraction at the exclusive cut, generalization certificate;
        on failure deepen the cut through shared nodes (up to the size bounds).
        Learning stops when the lemma memory has no free slot (no reclamation in EDI07).

        ACCOUNTING DISCLOSURE: the cone marking, child reads, formal-verification lanes and
        rule store are gate operations and are charged.  The rule *construction* bookkeeping
        (frontier set, sorting, renumbering into pattern references, the deepening loop) runs
        in host Python on pointers already read through gates, and is NOT charged as
        activations.  Likewise the matcher's recursion and binding dictionary in `_match`
        are host control flow; only its node fetches and equality comparisons are charged.
        The reported `learn` and `rule_match` costs are therefore lower bounds."""
        g, s, n = self.g, self.s, self.n
        with g.region('learn'):
            anyfree = g.any(g.NOT(s['r_v']))
        if not int(anyfree):
            self.counters['learn_skipped_full'] += 1
            return
        self.counters['learn_attempts'] += 1
        A, B, Cc = num(a), num(b), num(c)
        with g.region('learn'):
            mN = self._cone(g.OR(self._oh(self.nkeys, a), self._oh(self.nkeys, b)))
            mC = self._cone(self._oh(self.nkeys, c))
            shared = g.AND(mN, mC)
            exN = g.AND(g.AND(mN, g.NOT(shared)), s['n_int'])
            exC = g.AND(g.AND(mC, g.NOT(shared)), s['n_int'])
            eN, eC = [int(x) for x in np.flatnonzero(exN)], [int(x) for x in np.flatnonzero(exC)]   # clock gating
            kids = {}

            def kid(j):
                if j not in kids:
                    sj = self._oh(self.nkeys, self.nkeys[j])
                    kids[j] = (num(g.read(sj, s['n_a'])), num(g.read(sj, s['n_b']))) if int(g.any(g.AND(sj, s['n_int']))) else None
                return kids[j]
            for j in eN + eC:
                kid(j)
        X = []                                                       # shared nodes expanded into both sides
        rec = dict(a=A, b=B, c=Cc, depth=0)
        while True:
            body = set(eN) | set(eC) | set(X)
            front = sorted(({x for j in body for x in kids[j]} | {A, B} | ({Cc} if Cc not in body else set())) - body)
            k = len(front)
            lnodes = sorted(set(eN) | set(X)); rnodes = sorted(set(eC) | set(X))
            rec.update(k=k, lhs_nodes=len(lnodes) + 1, rhs_nodes=len(rnodes))
            if k > self.KV or len(lnodes) + 1 > self.EP or len(rnodes) > self.EP:
                self.counters['learn_too_large'] += 1; rec['result'] = 'too_large'; self.learn_log.append(rec); return
            vref = {x: i for i, x in enumerate(front)}
            lref, lhs = dict(vref), []
            for j in lnodes:
                lref[j] = self.KV + len(lhs); lhs.append((lref[kids[j][0]], lref[kids[j][1]]))
            lhs.append((lref[A], lref[B])); lroot = self.KV + len(lhs) - 1
            rref, rhs = dict(vref), []
            for j in rnodes:
                rref[j] = self.KV + len(rhs); rhs.append((rref[kids[j][0]], rref[kids[j][1]]))
            rroot = rref[Cc]
            ok = self._formal_equal(k, lhs, lroot, rhs, rroot)
            rec.update(rule=dict(k=k, lhs=lhs, lroot=lroot, rhs=rhs, rroot=rroot), formal_equal=int(ok))
            if ok or self.gen_cut:
                break
            grow = [x for x in front if kid(x) is not None]          # internal shared frontier nodes
            if not grow:                                             # no internal frontier node to expand.  Observed
                # (diagnostics/instance_only_probe.py): the frontier held a CONSTANT node (const1), which the
                # abstraction treats as a formal variable; constants are not pattern constants in EDI07.
                self.counters['learn_instance_only'] += 1; rec['result'] = 'instance_only'; self.learn_log.append(rec); return
            X += grow; rec['depth'] += 1
        self._store_rule(k, lhs, lroot, rhs, rroot, rec)

    def _formal_equal(self, k, lhs, lroot, rhs, rroot):
        g = self.g
        L = 2 ** k
        with g.region('learn_verify'):
            V = np.zeros((self.KV + self.EP, L), U8)
            for i in range(k):
                V[i] = [(t >> i) & 1 for t in range(L)]                 # fixed wiring: formal variable lanes
            def ev(nodes):
                W = V.copy()
                for r, (x, y) in enumerate(nodes):
                    W[self.KV + r] = g.N(g.read(g.eq(self.prkeys, bits(x, self.PRB)), W),
                                         g.read(g.eq(self.prkeys, bits(y, self.PRB)), W))
                return W
            WL, WR = ev(lhs), ev(rhs)
            lv = g.read(g.eq(self.prkeys, bits(lroot, self.PRB)), WL)
            rv = g.read(g.eq(self.prkeys, bits(rroot, self.PRB)), WR)
            eq = g.eq(lv, rv)
        self.counters['learn_lanes'] += L * (len(lhs) + len(rhs))
        return int(eq)

    def _encode(self, k, lhs, lroot, rhs, rroot):
        L = np.zeros((self.EP, 2, self.PRB), U8); Lv = np.zeros(self.EP, U8)
        R_ = np.zeros((self.EP, 2, self.PRB), U8); Rv = np.zeros(self.EP, U8)
        for i, (x, y) in enumerate(lhs):
            L[i, 0], L[i, 1], Lv[i] = bits(x, self.PRB), bits(y, self.PRB), 1
        for i, (x, y) in enumerate(rhs):
            R_[i, 0], R_[i, 1], Rv[i] = bits(x, self.PRB), bits(y, self.PRB), 1
        return bits(k, self.KB), L, Lv, bits(lroot, self.PRB), R_, Rv, bits(rroot, self.PRB)

    def _desc_of(self, lhs, ref):
        """Index descriptor of a pattern ref: 0 variable (wildcard), 1 internal, 2 internal NOT (x, x)."""
        if ref < self.KV:
            return 0
        x, y = lhs[ref - self.KV]
        return 2 if x == y else 1

    def _store_rule(self, k, lhs, lroot, rhs, rroot, rec):
        g, s = self.g, self.s
        K_, L, Lv, lr, R_, Rv, rr = self._encode(k, lhs, lroot, rhs, rroot)
        px, py = lhs[lroot - self.KV]
        key = np.array([bits(self._desc_of(lhs, px), 2), bits(self._desc_of(lhs, py), 2)], U8)
        with g.region('learn_store'):
            dup = g.AND(s['r_v'], g.AND(g.AND(g.eq(s['r_k'], K_), g.eq(s['r_lhs'].reshape(self.RC, -1), L.reshape(-1))),
                                        g.AND(g.eq(s['r_rhs'].reshape(self.RC, -1), R_.reshape(-1)),
                                              g.AND(g.eq(s['r_lroot'], lr), g.eq(s['r_rroot'], rr)))))
            isdup = g.any(dup)
            free = g.first(g.NOT(s['r_v']))
            anyfree = g.any(free)
        if int(isdup):
            self.counters['learn_duplicate'] += 1; rec['result'] = 'duplicate'; self.learn_log.append(rec); return
        if not int(anyfree):
            self.counters['learn_full'] += 1; rec['result'] = 'memory_full'; self.learn_log.append(rec); return
        with g.region('learn_store'):
            w = free
            s['r_k'] = g.mux(w[:, None], K_, s['r_k'])
            s['r_lhs'] = g.mux(w[:, None, None, None], L, s['r_lhs']); s['r_lv'] = g.mux(w[:, None], Lv, s['r_lv'])
            s['r_lroot'] = g.mux(w[:, None], lr, s['r_lroot'])
            s['r_rhs'] = g.mux(w[:, None, None, None], R_, s['r_rhs']); s['r_rv'] = g.mux(w[:, None], Rv, s['r_rv'])
            s['r_rroot'] = g.mux(w[:, None], rr, s['r_rroot'])
            s['r_key'] = g.mux(w[:, None, None], key, s['r_key'])
            s['r_v'] = g.OR(s['r_v'], w)
        self.counters['learned'] += 1
        rec['result'] = 'learned'; rec['slot'] = int(np.flatnonzero(free)[0]); self.learn_log.append(rec)

    # ------------------------------------------------------------------ rule application
    def _rule_index(self):
        """Discrimination index: rules whose root-child descriptors are compatible with the
        pending node's children (wildcard / internal / NOT), in either order."""
        g, s = self.g, self.s
        ia, nota, ib, notb = self._desc
        with g.region('rule_index'):
            def compat(d, isint, isnot):                             # d: [RC, 2] descriptor bits
                d0 = g.AND(g.NOT(d[:, 0]), g.NOT(d[:, 1]))           # 00 wildcard
                d1 = g.AND(g.NOT(d[:, 0]), d[:, 1])                  # 01 internal
                d2 = g.AND(d[:, 0], g.NOT(d[:, 1]))                  # 10 NOT
                return g.OR(d0, g.OR(g.AND(d1, isint), g.AND(d2, isnot)))
            k0, k1 = s['r_key'][:, 0], s['r_key'][:, 1]
            fwd = g.AND(compat(k0, ia, nota), compat(k1, ib, notb))
            rev = g.AND(compat(k0, ib, notb), compat(k1, ia, nota))
            return g.AND(s['r_v'], g.OR(fwd, rev))

    def _apply_rules(self, a, b):
        g, s = self.g, self.s
        cand = self._rule_index() if self.index and self.rules else s['r_v']
        self._ws = {}                                                # match working set: fetched graph nodes
        for r in np.flatnonzero(cand):                              # clock gating by indexed rule bits
            self.counters['rule_attempts'] += 1
            with g.region('rule_match'):
                rsel = g.eq(keys(self.RC, max(1, (self.RC - 1).bit_length())), bits(int(r), max(1, (self.RC - 1).bit_length())))
                k = num(g.read(rsel, s['r_k']))
                L = g.read(rsel, s['r_lhs']); Lv = g.read(rsel, s['r_lv']); lroot = num(g.read(rsel, s['r_lroot']))
                R_ = g.read(rsel, s['r_rhs']); Rv = g.read(rsel, s['r_rv']); rroot = num(g.read(rsel, s['r_rroot']))
            lhs = [(num(L[i, 0]), num(L[i, 1])) for i in range(self.EP) if Lv[i]]
            rhs = [(num(R_[i, 0]), num(R_[i, 1])) for i in range(self.EP) if Rv[i]]
            px, py = lhs[lroot - self.KV]
            bind = None
            for (u, v) in ((a, b), (b, a)):                         # unordered root
                bind = self._match(lhs, px, u, {})
                if bind is not None:
                    bind = self._match(lhs, py, v, bind)
                if bind is not None:
                    break
            if bind is None:
                self.counters['rule_match_fail'] += 1
                continue
            res = self._instantiate(rhs, rroot, bind)
            if res is None:
                self.counters['rule_rhs_miss'] += 1
                continue
            with g.region('rule_match'):
                u, _ = g.add(g.read(rsel, s['r_uses']), bits(1, self.UB))
                s['r_uses'] = g.mux(rsel[:, None], u, s['r_uses'])
            self._rule_id = int(r)
            return res
        return None

    def _match(self, lhs, pref, gid, bind):
        """Match pattern ref `pref` against graph class id `gid`; returns extended bindings or None."""
        g, s = self.g, self.s
        with g.region('rule_match'):
            if pref < self.KV:
                if pref in bind:
                    return bind if int(g.eq(bind[pref], gid)) else None
                nb = dict(bind); nb[pref] = gid
                return nb
            key = num(gid)                                           # register address of the fetched node
            if key not in self._ws:
                self._ws[key] = self._node_kids(gid)
                self.counters['ws_fetches'] += 1
            isint, ga, gb = self._ws[key]
        if not int(isint):
            return None
        qx, qy = lhs[pref - self.KV]
        for (u, v) in ((ga, gb), (gb, ga)):                         # unordered children (commutativity)
            b1 = self._match(lhs, qx, u, bind)
            if b1 is not None:
                b2 = self._match(lhs, qy, v, b1)
                if b2 is not None:
                    return b2
        return None

    def _instantiate(self, rhs, rroot, bind):
        """Build the RHS only through structural-hash lookups (no node creation)."""
        g, s = self.g, self.s
        val = dict(bind)
        with g.region('rule_rhs'):
            for i, (x, y) in enumerate(rhs):
                if x not in val or y not in val:
                    return None
                u, v = val[x], val[y]
                sw = g.less(v, u)
                u, v = g.mux(sw, v, u), g.mux(sw, u, v)
                hit = g.AND(g.AND(s['n_v'], s['n_int']), g.AND(g.eq(s['n_a'], u), g.eq(s['n_b'], v)))
                if not int(g.any(hit)):
                    return None
                val[self.KV + i] = g.read(g.first(hit), s['n_rep'])
            if rroot not in val:
                return None
            return val[rroot]
