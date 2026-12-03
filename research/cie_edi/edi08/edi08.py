"""CIE-EDI08 — developmental judgment, consequential knowledge and economic investigation.

`EDI08` subclasses `EDI07`. With every new switch at its default (`admit='trusted'`,
`lazy=None`, `judge='always'`, `neg_cache=False`, `const_pat=False`, `reclaim=None`), it
makes EDI07's decisions. The regression in `run.py regress` checks this.

New mechanisms
==============

1. Transactional knowledge admission (`admit_rules`; closes the EDI07 migration trust
   boundary)
   - Incoming rules are staged. A rule is enabled only after the receiving machine checks
     it, using gates:
     - **structure**: `k <= KV`; every pattern reference points to a formal variable `< k`
       or to an *earlier* pattern node; a contiguous valid prefix; an internal LHS root; a
       valid RHS root;
     - **semantics**: equality of both sides on all `2^k` formal lanes (`_formal_equal`,
       the EDI07 generalization certificate).
   - Modes:
     - `trusted`: the EDI07 behaviour, no checks (control);
     - `full`: every incoming rule is checked before admission;
     - `incremental`: a rule identical to one already certified in the receiver is
       admitted by certificate reuse; only new rules are checked;
     - `lazy`: structure is checked at admission; semantics are checked at the rule's first
       successful match, before it may justify anything (dependency-aware: rules that
       never fire are never paid for).
   - A rule that fails is not enabled. Its slot is marked quarantined (`r_q`) and is never
     matched.

2. Dependency-local refinement (`lazy='exact' | 'loose'`)
   - EDI06S/EDI07 refinement recomputes the new point's lane for **every representative**
     by pointer reads over the whole node table (up to 73% of activations at n = 10).
   - Here every lane has a validity bit (`n_sval`). A refinement writes the new lane only
     for the cone of the refuted pair, and the values come **from the refuted check's own
     scratch evaluation** at the counterexample (reusable counterexample evaluation: no
     re-simulation at all).
   - Candidate selection compares a node with a representative only on lanes valid for
     both (masked agreement).
   - Masked agreement is necessary for equivalence: a true equivalent is always a
     candidate. A merge never rests on signature agreement. Soundness and functional
     reduction are therefore unchanged (Lean `E08_Local`).
   - `exact`: before a candidate is checked, the missing lanes of the pending node and of
     the candidate are completed by cone-local evaluation (memoized by write-back). The
     surviving candidate is exactly the eager candidate, so decisions equal EDI06S/EDI07
     eager (checked in `run.py lazy`).
   - `loose`: no completion; spurious candidates are resolved by checks.

3. Developmental judgment over lemma use (`judge=`)
   - `always` (B1);
   - `random` (B2; an in-machine 16-bit LFSR, attempt probability `jq/65536`);
   - `fixed` (B3; attempt iff the joint support satisfies `|S| >= jt`);
   - `cost` (B4; programmed cost model on gate-computed observations);
   - `learned` (B5; per-support-bucket experience registers);
   - `hybrid` (B6; B4's cost model with learned per-rule admission).

   Decision logs (`dec_log`) and optional shadow checks (`shadow=True`, region `shadow`,
   diagnostic only) give the retrospective oracle B7.

4. Economical acquisition
   - `neg_cache`: failure certificates for abstraction attempts, keyed by the immutable
     node ids (a, b, c).
   - `learn_gate`: learn only from merges whose check covered `>= 2^learn_gate` lanes.

5. Constant-aware patterns (`const_pat=True`, P7.2). Frontier constants become pattern
   constants (refs `CREF0`, `CREF1`), not formal variables.

6. Reclamation (`reclaim='uses'`). When the memory is full, the least-used *unreferenced*
   rule may be replaced. Rules referenced by a retained node's justification (`n_rule`)
   are never reclaimed.

Accounting
==========
- Every new mechanism runs in gate regions.
- Host computation that remains outside the gates (Python control flow on gate-read
  values: loop scheduling, the matcher's recursion, the rule-construction bookkeeping) is
  counted in `host_ops` with a declared unit cost (see `HOST_CHANNELS.md`).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for i, d in enumerate(('edi07', 'edi06s', 'edi06', 'edi05'), 1):
    sys.path.insert(i, str(HERE.parent / d))
from gates import bits, num                  # noqa: E402
from machine import U8                       # noqa: E402
from edi06s import keys                      # noqa: E402
from edi07 import EDI07, JUST                # noqa: E402

JUDGES = ('always', 'random', 'fixed', 'cost', 'learned', 'hybrid', 'never')
SB_MAX = 4                                    # support-size bits (n <= 15)


class EDI08(EDI07):
    FIELDS = EDI07.FIELDS + ['n_sval', 'r_cert', 'r_q', 'r_att', 'r_hit', 'j_att', 'j_hit', 'j_cone', 'j_cnt',
                             'j_work', 'j_lfsr', 'nc_key', 'nc_v', 'nc_ptr']

    def __init__(self, *args, lazy=None, judge='always', jq=32768, jt=0, cost_ratio=64, neg_cache=False,
                 nc_size=64, learn_gate=0, const_pat=False, reclaim=None, shadow=False, explore=16, judge_learn=False, **kw):
        super().__init__(*args, **kw)
        assert lazy in (None, 'exact', 'loose') and judge in JUDGES
        self.lazy, self.judge, self.jq, self.jt = lazy, judge, jq, jt
        self.cost_ratio = cost_ratio              # B4/B6 programmed constant (activations per check lane-node / per rule attempt)
        self.neg_cache, self.NCS, self.learn_gate = neg_cache, nc_size, learn_gate
        self.const_pat, self.reclaim, self.shadow, self.explore = const_pat, reclaim, shadow, explore
        self.judge_learn = judge_learn            # acquisition judgment: learn only where use is judged worthwhile
        assert not judge_learn or judge in ('cost', 'learned', 'hybrid')
        self.CREF0, self.CREF1 = self.KV + self.EP, self.KV + self.EP + 1
        assert self.CREF1 < 2 ** self.PRB
        self.prkeys2 = keys(2 ** self.PRB, self.PRB)
        SB = max(1, self.n.bit_length()); self.SBn = SB
        nb = self.n + 1                           # support buckets 0..n
        s = self.s
        s.update(n_sval=np.zeros((self.NC, self.SW), U8), r_cert=np.zeros(self.RC, U8), r_q=np.zeros(self.RC, U8),
                 r_att=np.zeros((self.RC, 12), U8), r_hit=np.zeros((self.RC, 12), U8),
                 j_att=np.zeros((nb, 12), U8), j_hit=np.zeros((nb, 12), U8), j_cone=np.zeros((nb, 16), U8),
                 j_cnt=np.zeros((nb, 12), U8), j_work=np.zeros((nb, 16), U8), j_lfsr=bits(0xACE1, 16).astype(U8),
                 nc_key=np.zeros((nc_size, 3, self.IB), U8), nc_v=np.zeros(nc_size, U8), nc_ptr=np.zeros(max(1, (nc_size - 1).bit_length()), U8))
        if self.lazy:
            s['n_sval'][:self.n + 2] = s['pact'][None, :]            # leaves are valid on every active lane
        self.counters.update(admit_offered=0, admit_structural_fail=0, admit_semantic_fail=0, admit_reused=0,
                             admit_accepted=0, admit_dropped_full=0, lazy_cert_checks=0, lazy_cert_fail=0,
                             complete_calls=0, complete_lanes=0, complete_nodes=0, refine_local_nodes=0,
                             judge_decisions=0, judge_attempt=0, judge_skip=0, shadow_checks=0,
                             negc_hits=0, negc_stores=0, learn_gated=0, const_frontier=0, reclaimed=0,
                             reclaim_blocked=0, quarantined_match_skips=0, host_ops=0, learn_judged_out=0)
        self.dec_log = []
        self._val = None
        self._cone_region = None
        self.ACCOUNTING = 2

    # ================================================================== 1. admission
    def admit_rules(self, other, mode='full', rules=None):
        """Transactional admission of another machine's lemma memory (H_init channel).
        `rules`: optional explicit list of slot indices of `other` to offer."""
        assert mode in ('trusted', 'full', 'incremental', 'lazy')
        g, s, o = self.g, self.s, other.s
        offered = [int(r) for r in (rules if rules is not None else np.flatnonzero(o['r_v']))]
        if not hasattr(self, 'admit_log'):
            self.admit_log = []
        for r in offered:
            self.counters['admit_offered'] += 1
            self.admit_log.append(dict(src=r, mode=mode, verdict='pending'))
            rec = {k: o[k][r].copy() for k in ('r_k', 'r_lhs', 'r_lv', 'r_lroot', 'r_rhs', 'r_rv', 'r_rroot', 'r_key')}
            if mode == 'incremental':
                # certificate reuse FIRST: a record bit-identical to a rule this machine has already
                # certified is valid (same registers, same semantics) and needs neither a slot nor checks
                with g.region('admit'):
                    dup = g.AND(g.AND(s['r_v'], s['r_cert']), g.AND(
                        g.AND(g.eq(s['r_k'], rec['r_k']), g.eq(s['r_lhs'].reshape(self.RC, -1), rec['r_lhs'].reshape(-1))),
                        g.AND(g.eq(s['r_rhs'].reshape(self.RC, -1), rec['r_rhs'].reshape(-1)),
                              g.AND(g.eq(s['r_lroot'], rec['r_lroot']), g.eq(s['r_rroot'], rec['r_rroot'])))))
                    reused = int(g.any(dup))
                if reused:
                    self.counters['admit_reused'] += 1; self.admit_log[-1]['verdict'] = 'reused'; continue
            with g.region('admit'):
                free = g.first(g.NOT(g.OR(s['r_v'], s['r_q'])))
                anyfree = g.any(free)
            if not int(anyfree):
                self.counters['admit_dropped_full'] += 1; self.admit_log[-1]['verdict'] = 'dropped_full'; continue
            cert = 0
            if mode != 'trusted':
                ok_struct = self._struct_ok(rec)
                if not ok_struct:
                    self.counters['admit_structural_fail'] += 1; self.admit_log[-1]['verdict'] = 'quarantined_structural'
                    self._stage(free, rec, valid=0, cert=0, quar=1); continue
                if mode in ('full', 'incremental'):
                    if not self._sem_ok(rec):
                        self.counters['admit_semantic_fail'] += 1; self.admit_log[-1]['verdict'] = 'quarantined_semantic'
                        self._stage(free, rec, valid=0, cert=0, quar=1); continue
                    cert = 1
            else:
                cert = 1                                             # trusted: treated as certified (EDI07 behaviour)
            self._stage(free, rec, valid=1, cert=cert, quar=0)
            self.counters['admit_accepted'] += 1
            self.admit_log[-1]['verdict'] = 'accepted_certified' if cert else 'accepted_uncertified'

    def _stage(self, w, rec, valid, cert, quar):
        g, s = self.g, self.s
        with g.region('admit'):
            for k, v in rec.items():
                s[k] = g.mux(w.reshape((-1,) + (1,) * v.ndim), v, s[k])
            s['r_uses'] = g.mux(w[:, None], np.zeros(self.UB, U8), s['r_uses'])
            s['r_v'] = g.OR(g.AND(s['r_v'], g.NOT(w)), g.AND(w, U8(valid)))
            s['r_cert'] = g.OR(g.AND(s['r_cert'], g.NOT(w)), g.AND(w, U8(cert)))
            s['r_q'] = g.OR(g.AND(s['r_q'], g.NOT(w)), g.AND(w, U8(quar)))

    def _decode(self, rec):
        k = num(rec['r_k'])
        lhs = [(num(rec['r_lhs'][i, 0]), num(rec['r_lhs'][i, 1])) for i in range(self.EP) if rec['r_lv'][i]]
        rhs = [(num(rec['r_rhs'][i, 0]), num(rec['r_rhs'][i, 1])) for i in range(self.EP) if rec['r_rv'][i]]
        return k, lhs, num(rec['r_lroot']), rhs, num(rec['r_rroot'])

    def _struct_ok(self, rec):
        """Gate-level structural validation of one staged rule."""
        g = self.g
        PRB, KV = self.PRB, self.KV
        with g.region('admit_struct'):
            k = rec['r_k']
            ok = g.NOT(g.less(bits(KV, self.KB), k))                              # k <= KV
            for side, valid, root, is_l in (('r_lhs', 'r_lv', 'r_lroot', True), ('r_rhs', 'r_rv', 'r_rroot', False)):
                P, V = rec[side], rec[valid]
                for i in range(self.EP - 1):                                         # contiguous valid prefix
                    ok = g.AND(ok, g.OR(V[i], g.NOT(V[i + 1])))
                kk = np.concatenate((np.zeros(PRB - self.KB, U8), k))
                for i in range(self.EP):
                    lim = bits(KV + i, PRB)
                    for c in range(2):
                        x = P[i, c]
                        isvar = g.less(x, kk)
                        isnode = g.AND(g.NOT(g.less(x, bits(KV, PRB))), g.less(x, lim))       # earlier pattern node
                        isconst = g.OR(g.eq(x, bits(self.CREF0, PRB)), g.eq(x, bits(self.CREF1, PRB))) if self.const_pat else U8(0)
                        ok = g.AND(ok, g.OR(g.NOT(V[i]), g.OR(isvar, g.OR(isnode, isconst))))
                rt = rec[root]
                node_ok = g.AND(g.NOT(g.less(rt, bits(KV, PRB))), g.less(rt, bits(KV + self.EP, PRB)))
                idx = g.eq(self.prkeys2[KV:KV + self.EP], rt)                       # one-hot pattern node of the root
                node_ok = g.AND(node_ok, g.any(g.AND(idx, V)))
                if is_l:
                    ok = g.AND(ok, node_ok)                                          # LHS root must be an internal node
                else:
                    rconst = g.OR(g.eq(rt, bits(self.CREF0, PRB)), g.eq(rt, bits(self.CREF1, PRB))) if self.const_pat else U8(0)
                    ok = g.AND(ok, g.OR(node_ok, g.OR(g.less(rt, kk), rconst)))     # RHS: node, variable, or (const_pat) constant
        self.counters['host_ops'] += 4 * self.EP                                     # loop scheduling (declared)
        return int(ok)

    def _sem_ok(self, rec):
        k, lhs, lroot, rhs, rroot = self._decode(rec)
        with self.g.region('admit_sem'):
            return self._formal_equal(k, lhs, lroot, rhs, rroot)

    # ================================================================== 2. dependency-local refinement
    def _leaf_lanes(self):
        super()._leaf_lanes()
        if getattr(self, 'lazy', None) and 'n_sval' in self.s:
            self.s['n_sval'][:self.n + 2] = self.s['pact'][None, :]

    def _lane_eval(self, roots, P):
        """Cone-local evaluation of the nodes reachable from one-hot `roots` at the
        observation lanes `P` (list of lane indices).  Writes the values back (memo) and
        returns {node id: lane values}."""
        g, s, n = self.g, self.s, self.n
        self._cone(roots, region='complete')
        order = self._visited
        with g.region('complete'):
            pts = s['obs'][P]                                              # [|P|, n]
            rid = np.concatenate((self.nkeys[:n + 2], np.array([v[0] for v in order], U8).reshape(-1, self.IB)))
            V = np.zeros((len(rid), len(P)), U8)
            V[:n] = pts.T; V[n + 1] = 1
            for r, (jid, ja, jb) in enumerate(order, n + 2):
                V[r] = g.N(g.read(g.eq(rid[:r], ja), V[:r]), g.read(g.eq(rid[:r], jb), V[:r]))
            col_sig = s['n_sig'][:, P]; col_val = s['n_sval'][:, P]
            for r, (jid, ja, jb) in enumerate(order, n + 2):              # write-back (memo)
                w = self._oh(self.nkeys, jid)[:, None]
                col_sig = g.mux(w, V[r][None, :], col_sig)
                col_val = g.OR(col_val, w)
            s['n_sig'][:, P] = col_sig; s['n_sval'][:, P] = col_val
        self.counters['complete_calls'] += 1
        self.counters['complete_lanes'] += len(P)
        self.counters['complete_nodes'] += len(order)
        return {num(v[0]): V[r] for r, v in enumerate(order, n + 2)} | {i: V[i] for i in range(n + 2)}

    def _cone(self, roots, region=None):
        """EDI06S backward marking, with the accounting region as a parameter (identical gates).
        Callers that inherit EDI06S/EDI07 code (learning's dependency analysis, the retained
        best-member update) reach this with region=None; they are attributed through
        `self._cone_region` (accounting v2).  EDI07 and EDI08 runs before v2 charged them to
        `check_cone` -- activation totals were unaffected."""
        g, s = self.g, self.s
        region = region or getattr(self, '_cone_region', None) or 'check_cone'
        with g.region(region):
            mark = roots.copy(); todo = g.AND(roots, s['n_int']); visited = []
            while int(g.any(todo)):
                j = self._last(todo)
                jid = g.read(j, self.nkeys)
                ja, jb = g.read(j, s['n_a']), g.read(j, s['n_b'])
                visited.append((jid, ja, jb))
                kids = g.OR(self._oh(self.nkeys, ja), self._oh(self.nkeys, jb))
                new = g.AND(kids, g.NOT(mark))
                mark = g.OR(mark, new)
                todo = g.OR(g.AND(todo, g.NOT(j)), g.AND(new, s['n_int']))
        self._visited = visited[::-1]
        return mark

    def _masked_candidates(self, sig, val, idx):
        g, s = self.g, self.s
        with g.region('observe'):
            if not len(idx):
                return g.AND(s['n_v'], s['n_isrep'])
            mism = g.AND(g.XOR(s['n_sig'][:, idx], sig[idx]), g.AND(s['n_sval'][:, idx], val[idx][None, :]))
            cm = g.AND(g.AND(s['n_v'], s['n_isrep']), g.NOT(g.any(mism)))
            self.counters['compare_lanes'] += len(idx) * self.NC
        return cm

    def _observe_stage(self, a, b, res):
        if not self.lazy:
            return self._observe_eager(a, b, res)
        g, s = self.g, self.s
        with g.region('signature'):
            sa, sb = self._oh(self.nkeys, a), self._oh(self.nkeys, b)
            supp = g.OR(g.read(sa, s['n_supp']), g.read(sb, s['n_supp']))
            idx = np.flatnonzero(s['pact'])
            sig = np.zeros(self.SW, U8); val = np.zeros(self.SW, U8)
            if len(idx):
                sig[idx] = g.N(g.read(sa, s['n_sig'][:, idx]), g.read(sb, s['n_sig'][:, idx]))
                val[idx] = g.AND(g.read(sa, s['n_sval'][:, idx]), g.read(sb, s['n_sval'][:, idx]))
            self.counters['eval_lanes_sig'] += len(idx)
        cm = self._masked_candidates(sig, val, idx)
        with g.region('observe'):
            anyc = g.any(cm)
        if int(anyc) and self.lazy == 'exact':
            miss = [int(i) for i in idx if not val[i]]
            if miss:                                                       # complete the pending node
                vals = self._lane_eval(g.OR(sa, sb), miss)
                with g.region('complete'):
                    sig[miss] = g.N(vals[num(a)], vals[num(b)]); val[miss] = 1
                cm = self._masked_candidates(sig, val, idx)
            while True:                                                     # complete candidates in id order
                with g.region('observe'):
                    anyc = g.any(cm)
                    if not int(anyc):
                        break
                    f = g.first(cm)
                    cval = g.read(f, s['n_sval'][:, idx]) if len(idx) else np.ones(0, U8)
                cmiss = [int(i) for j, i in enumerate(idx) if not cval[j]]
                if not cmiss:
                    break
                self._lane_eval(f, cmiss)
                cm = self._masked_candidates(sig, val, idx)
        with g.region('observe'):
            anyc = g.any(cm)
            complete = g.all(s['pact']) if self.SW == 2 ** self.n else np.zeros((), U8)
        self._val = val
        if not int(anyc):
            self._just = 'refuted_new_class'
            return self._write(a, b, sig, supp, None), 'new_class'
        with g.region('observe'):
            f = g.first(cm)
            cand = g.read(f, self.nkeys)
            if int(complete):                                              # complete observation needs full validity
                complete = g.AND(complete, g.AND(g.all(val[idx]), g.all(g.read(f, s['n_sval'][:, idx]))))
        return self._decide(a, b, res, sig, supp, cand, complete)

    def _observe_eager(self, a, b, res):
        """EDI07 eager observation stage, with the decision tail factored into `_decide`."""
        g, s = self.g, self.s
        with g.region('signature'):
            sa, sb = self._oh(self.nkeys, a), self._oh(self.nkeys, b)
            supp = g.OR(g.read(sa, s['n_supp']), g.read(sb, s['n_supp']))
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
        return self._decide(a, b, res, sig, supp, cand, complete)

    def _decide(self, a, b, res, sig, supp, cand, complete):
        g, s = self.g, self.s
        if int(complete):
            self.counters['merge_complete_obs'] += 1
            self._just = 'complete_obs'
            return self._write(a, b, sig, supp, cand), 'merge_complete_obs'
        if self.policy == 'sig_trust':
            self.counters['merge_trusted'] += 1
            self._just = 'trusted'
            return self._write(a, b, sig, supp, cand), 'merge_trusted'
        dec = None
        if self.use_rules and int(g.any(s['r_v'])) and self._support_gate(supp, cand):
            t0 = g.ticks
            S = self._joint_support(supp, cand)
            attempt = self._judge(S)
            dec = dict(S=num(S), attempt=int(attempt), t_judge=g.ticks - t0)
            if attempt:
                t1 = g.ticks
                cls = self._apply_rules(a, b)
                dec.update(t_attempt=g.ticks - t1, hit=int(cls is not None))
                self._judge_update(S, cls is not None)
                if cls is not None:
                    self.counters['rule_learned_hits'] += 1
                    self.counters['rule_result_is_candidate'] += int(g.eq(cls, cand))
                    self._just = 'learned_rule'
                    if self.shadow:                                       # DIAGNOSTIC ONLY: what the check would cost
                        dec['t_shadow'] = self._shadow_check(a, b, cand, supp, res)
                    self.dec_log.append(dec)
                    return self._write(a, b, sig, supp, cls), 'learned_rule'
        t2 = g.ticks
        equal, cex = self._check(a, b, cand, supp, res)
        if dec is not None:
            dec.update(t_check=g.ticks - t2, equal=int(equal)); self.dec_log.append(dec)
        if int(equal):
            self.counters['merge_checked'] += 1
            if self.learn:
                self._learn_gated(a, b, cand, supp)
            self._just = 'check'
            return self._write(a, b, sig, supp, cand), 'merge_checked'
        self._refine(cex)
        return None, 'refine'

    def _shadow_check(self, a, b, c, supp, res):
        """DIAGNOSTIC ONLY.  Runs the check a rule hit replaced, measures its activations,
        then removes them (and every side effect) from the machine's accounting."""
        g = self.g
        c0, nlog, vis = dict(self.counters), len(self.check_log), getattr(self, '_visited', None)
        stash, lc = getattr(self, '_cex_cone', None), getattr(self, '_last_check', None)
        t0, r0 = g.ticks, dict(g.by_region)
        self._shadow_on = True
        try:
            self._check(a, b, c, supp, dict(res))
        finally:
            self._shadow_on = False
        t = g.ticks - t0
        g.ticks, g.by_region = t0, r0
        self.counters = c0; del self.check_log[nlog:]; self._visited = vis; self._cex_cone = stash; self._last_check = lc
        self.counters['shadow_checks'] += 1
        self.shadow_ticks = getattr(self, 'shadow_ticks', 0) + t
        return t

    def _check(self, a, b, c, supp, res):
        """EDI06S exhaustive cone check, also stashing the cone's values at the
        counterexample lane for dependency-local refinement (no re-simulation)."""
        g, s, n = self.g, self.s, self.n
        shadow = getattr(self, '_shadow_on', False)
        R = g.region
        with R('check_setup'):
            sc = self._oh(self.nkeys, c)
            S = supp if self.support_cut else g.OR(supp, g.read(sc, s['n_supp']))
            SB = max(1, n.bit_length())
            rank = np.zeros((n, SB), U8); acc = np.zeros(SB, U8)
            for i in range(n):
                rank[i] = acc
                inc = np.zeros(SB, U8); inc[-1] = S[i]
                acc, _ = g.add(acc, inc)
            ssz = num(acc)
            L = 2 ** ssz
            pat = np.array([bits(t, max(ssz, 1)) for t in range(L)], dtype=U8).T if ssz else np.zeros((1, 1), U8)
            pat = pat[::-1] if ssz else pat
            rkeys = keys(max(ssz, 1), SB)
            lanes = np.zeros((n, L), U8)
            for i in range(n):
                row = g.read(g.eq(rkeys, rank[i]), pat)
                lanes[i] = g.AND(S[i], row)
        roots = g.OR(g.OR(self._oh(self.nkeys, a), self._oh(self.nkeys, b)), sc)
        cone = self._cone(roots, region='check_cone')
        with R('check_eval'):
            order = self._visited
            rid = np.concatenate((self.nkeys[:n + 2], np.array([v[0] for v in order], U8).reshape(-1, self.IB)))
            V = np.zeros((len(rid), L), U8)
            V[:n] = lanes; V[n + 1] = 1
            for r, (jid, ja, jb) in enumerate(order, n + 2):
                V[r] = g.N(g.read(g.eq(rid[:r], ja), V[:r]), g.read(g.eq(rid[:r], jb), V[:r]))
            newv = g.N(g.read(g.eq(rid, a), V), g.read(g.eq(rid, b), V))
            cv = g.read(g.eq(rid, c), V)
            diff = g.XOR(newv, cv)
            equal = g.NOT(g.any(diff))
            cex = np.zeros(n, U8)
            if not int(equal):
                lane = g.first(diff)
                cex = g.read(lane, lanes.T)
                if not shadow:
                    self._cex_cone = [(v[0], g.read(lane, V[r])) for r, v in enumerate(order, n + 2)]
        if shadow:
            return equal, cex
        self.counters['checks'] += 1
        self.counters['check_equal' if int(equal) else 'check_refuted'] += 1
        self.counters['check_lanes'] += L
        self.counters['eval_lanes_check'] += L * (len(order) + 1)
        self.counters['check_cone_nodes'] += len(order)
        self._last_check = dict(L=L, cone=len(order), S=ssz)
        self._check_stat()
        self.check_log.append(dict(a=num(a), b=num(b), cand=num(c), support=ssz, cone=int(len(order)),
                                   equal=int(equal), cex=cex.tolist()))
        res.update(check_support=ssz, check_cone=int(len(order)), check_equal=int(equal))
        return equal, cex

    def _refine(self, x):
        if not self.lazy:
            return super()._refine(x)
        g, s, n = self.g, self.s, self.n
        with g.region('refine'):
            free = g.first(g.NOT(s['pact']))
            if not int(g.any(free)):
                self.counters['points_full'] += 1
                raise RuntimeError('observation point register full')
            s['obs'] = g.mux(free[:, None], x, s['obs'])
            s['pact'] = g.OR(s['pact'], free)
            p = int(np.flatnonzero(free)[0])
            col = s['n_sig'][:, p].copy(); cv = s['n_sval'][:, p].copy()
            leaf = np.zeros(self.NC, U8); leaf[:n + 2] = 1
            lv = np.zeros(self.NC, U8); lv[:n] = x; lv[n + 1] = 1
            col = g.mux(leaf, lv, col); cv = g.OR(cv, leaf)
            for jid, v in self._cex_cone:                                   # values from the refuted check's scratch
                w = self._oh(self.nkeys, jid)
                col = g.mux(w, v, col); cv = g.OR(cv, w)
            s['n_sig'][:, p] = col; s['n_sval'][:, p] = cv
        self.counters['points_added'] += 1
        self.counters['refine_local_nodes'] += len(self._cex_cone)

    def _write(self, a, b, sig, supp, cand):
        self._cone_region = 'best_cone'                   # retained best-member update (EDI06S) -- accounting v2
        try:
            return self._write08(a, b, sig, supp, cand)
        finally:
            self._cone_region = None

    def _write08(self, a, b, sig, supp, cand):
        g, s = self.g, self.s
        merge = cand is not None
        if self.lazy and not (merge and not self.retain):
            with g.region('write'):
                free = g.first(g.NOT(s['n_v']))
            cls = super()._write(a, b, sig, supp, cand)
            with g.region('write'):
                s['n_sval'] = g.mux(free[:, None], self._val, s['n_sval'])
            return cls
        return super()._write(a, b, sig, supp, cand)

    # ================================================================== 3. judgment
    def _joint_support(self, supp, cand):
        g, s = self.g, self.s
        with g.region('judge'):
            S = g.OR(supp, g.read(self._oh(self.nkeys, cand), s['n_supp']))
            return self._popcount_tree(S, self.SBn)

    def _msb(self, v):
        """floor(log2 v) as SB_MAX+1 bits (0 for v = 0), by a priority encoder."""
        g = self.g
        f = g.first(v)                                            # one-hot of the most significant set bit
        w = v.shape[-1]
        pos = np.array([bits(w - 1 - i, 5) for i in range(w)], U8)
        return g.read(f, pos)

    def _judge(self, S):
        g, s = self.g, self.s
        self.counters['judge_decisions'] += 1
        J = self.judge
        with g.region('judge'):
            if J == 'always':
                att = U8(1)
            elif J == 'never':
                att = U8(0)
            elif J == 'random':
                l = s['j_lfsr']
                fb = g.XOR(g.XOR(l[15], l[13]), g.XOR(l[12], l[10]))
                s['j_lfsr'] = np.concatenate(([fb], l[:-1])).astype(U8)
                att = g.less(s['j_lfsr'], bits(self.jq, 16))
            elif J == 'fixed':
                att = g.NOT(g.less(S, bits(self.jt, self.SBn)))
            else:
                att = self._judge_model(S)
        a = int(att)
        self.counters['judge_attempt' if a else 'judge_skip'] += 1
        return a

    # programmed cost constants (log2 activations), derived once from the EDI07 n = 6 L phase-A
    # cost diagnostic (results/learn_n6.json there): marking one cone node ~ 2^20, one check
    # lane-node ~ 2^8, one rule attempt ~ 2^18.  Used by B4/B5/B6 alike (architecture knowledge).
    LM, LL, LR = 20, 8, 18

    def _judge_model(self, S):
        """Cost-sensitive decision in the log domain; every quantity is gate-computed.
        check cost   ~ cone * (2^LM + 2^(|S|+LL))   -> log2 ~ log2 cone + max(LM, |S|+LL)
        attempt cost ~ indexed rules * 2^LR
        - cost (B4, programmed): hit prior 1/4, cone prior 2|S|+2:
              log2(2|S|+2) + max(LM, |S|+LL)  >=  log2 #indexed + LR + 2
        - learned (B5): per support bucket, hits/att, cone_sum/checks, work_sum/att:
              hits * cone_sum * c(|S|)  >=  work_sum * checks * 2^LR
          (attempt while the bucket is young: < `explore` attempts or no check yet)
        - hybrid (B6): B4, plus learned per-rule exclusion in `_apply_rules`."""
        g, s = self.g, self.s
        w = 8
        pad = lambda v: np.concatenate((np.zeros(w - v.shape[-1], U8), v)) if v.shape[-1] < w else v[-w:]
        Sx = pad(S)
        sl, _ = g.add(Sx, bits(self.LL, w))
        lm = bits(self.LM, w)
        cS = g.mux(g.less(sl, lm), lm, sl)                              # max(LM, |S| + LL)
        if self.judge in ('cost', 'hybrid'):
            s2, _ = g.add(Sx, Sx); s2, _ = g.add(s2, bits(2, w))
            lhs, _ = g.add(pad(self._msb(s2)), cS)
            nidx = self._popcount_tree(self._rule_index() if self.index else s['r_v'], 7)
            rhs, _ = g.add(pad(self._msb(nidx)), bits(self.LR + 2, w))
            return g.NOT(g.less(lhs, rhs))
        bsel = g.eq(keys(self.n + 1, self.SBn), S)
        att, hit = g.read(bsel, s['j_att']), g.read(bsel, s['j_hit'])
        cnt, cone, work = g.read(bsel, s['j_cnt']), g.read(bsel, s['j_cone']), g.read(bsel, s['j_work'])
        young = g.OR(g.less(att, bits(self.explore, 12)), g.NOT(g.any(cnt)))
        nohit = g.NOT(g.any(hit))
        l1, _ = g.add(pad(self._msb(hit)), pad(self._msb(cone)))
        lhs, _ = g.add(l1, cS)
        r1, _ = g.add(pad(self._msb(work)), pad(self._msb(cnt)))
        rhs, _ = g.add(r1, bits(self.LR, w))
        return g.OR(young, g.AND(g.NOT(nohit), g.NOT(g.less(lhs, rhs))))

    def _judge_update(self, S, hit):
        """Experience registers: per support bucket attempts / hits / attempt work."""
        if self.judge not in ('learned',):
            return
        g, s = self.g, self.s
        with g.region('judge_update'):
            bsel = g.eq(keys(self.n + 1, self.SBn), S)[:, None]
            a1, _ = g.add(s['j_att'], bits(1, 12)); s['j_att'] = g.mux(bsel, a1, s['j_att'])
            if hit:
                h1, _ = g.add(s['j_hit'], bits(1, 12)); s['j_hit'] = g.mux(bsel, h1, s['j_hit'])
            wk = np.concatenate((np.zeros(16 - self._att_work.shape[-1], U8), self._att_work))
            w1, _ = g.add(s['j_work'], wk); s['j_work'] = g.mux(bsel, w1, s['j_work'])

    def _check_stat(self):
        """After every check (judge='learned'): bucket check count and cone-size sum."""
        if self.judge != 'learned':
            return
        g, s = self.g, self.s
        lc = self._last_check
        with g.region('judge_update'):
            bsel = g.eq(keys(self.n + 1, self.SBn), bits(lc['S'], self.SBn))[:, None]
            c1, _ = g.add(s['j_cnt'], bits(1, 12)); s['j_cnt'] = g.mux(bsel, c1, s['j_cnt'])
            k1, _ = g.add(s['j_cone'], bits(min(65535, lc['cone'] + 1), 16)); s['j_cone'] = g.mux(bsel, k1, s['j_cone'])

    # ------------------------------------------------------------------ rule application with lazy certification
    def _apply_rules(self, a, b):
        g, s = self.g, self.s
        with g.region('rule_index'):
            cand = self._rule_index() if self.index and self.rules else s['r_v']
            cand = g.AND(cand, g.NOT(s['r_q']))
            if self.judge == 'hybrid':                                     # learned per-rule exclusion
                fails = g.less(bits(8, 12), s['r_att'])                    # > 8 attempts
                nohit = g.NOT(g.any(s['r_hit']))
                cand = g.AND(cand, g.NOT(g.AND(fails, nohit)))
            self._att_work = self._popcount_tree(cand, 7)                 # work proxy: indexed rules (gate-computed)
        self._ws = {}
        for r in np.flatnonzero(cand):
            self.counters['rule_attempts'] += 1
            self.counters['host_ops'] += 1
            with g.region('rule_match'):
                rsel = g.eq(self.rlkeys, bits(int(r), self.RIB))
                k = num(g.read(rsel, s['r_k']))
                L = g.read(rsel, s['r_lhs']); Lv = g.read(rsel, s['r_lv']); lroot = num(g.read(rsel, s['r_lroot']))
                R_ = g.read(rsel, s['r_rhs']); Rv = g.read(rsel, s['r_rv']); rroot = num(g.read(rsel, s['r_rroot']))
                if self.judge == 'hybrid':
                    at, _ = g.add(g.read(rsel, s['r_att']), bits(1, 12)); s['r_att'] = g.mux(rsel[:, None], at, s['r_att'])
            lhs = [(num(L[i, 0]), num(L[i, 1])) for i in range(self.EP) if Lv[i]]
            rhs = [(num(R_[i, 0]), num(R_[i, 1])) for i in range(self.EP) if Rv[i]]
            px, py = lhs[lroot - self.KV]
            bind = None
            for (u, v) in ((a, b), (b, a)):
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
                certified = int(g.read(rsel, s['r_cert']))
            if not certified:                                              # lazy admission: certify before first use
                self.counters['lazy_cert_checks'] += 1
                with g.region('admit_sem'):
                    ok = self._formal_equal(k, lhs, lroot, rhs, rroot)
                with g.region('admit'):
                    if ok:
                        s['r_cert'] = g.OR(s['r_cert'], rsel)
                    else:
                        s['r_v'] = g.AND(s['r_v'], g.NOT(rsel)); s['r_q'] = g.OR(s['r_q'], rsel)
                if not ok:
                    self.counters['lazy_cert_fail'] += 1
                    continue
            with g.region('rule_match'):
                u, _ = g.add(g.read(rsel, s['r_uses']), bits(1, self.UB))
                s['r_uses'] = g.mux(rsel[:, None], u, s['r_uses'])
                if self.judge == 'hybrid':
                    h, _ = g.add(g.read(rsel, s['r_hit']), bits(1, 12)); s['r_hit'] = g.mux(rsel[:, None], h, s['r_hit'])
            self._rule_id = int(r)
            return res
        return None

    # ------------------------------------------------------------------ constants in patterns
    def _match(self, lhs, pref, gid, bind):
        if self.const_pat and pref in (self.CREF0, self.CREF1):
            with self.g.region('rule_match'):
                ok = self.g.eq(gid, self.C0 if pref == self.CREF0 else self.C1)
            return bind if int(ok) else None
        self.counters['host_ops'] += 1
        return super()._match(lhs, pref, gid, bind)

    def _instantiate(self, rhs, rroot, bind):
        if self.const_pat:
            bind = dict(bind); bind[self.CREF0] = self.C0; bind[self.CREF1] = self.C1
        return super()._instantiate(rhs, rroot, bind)

    def _formal_equal(self, k, lhs, lroot, rhs, rroot):
        if not self.const_pat:
            return super()._formal_equal(k, lhs, lroot, rhs, rroot)
        g = self.g
        L = 2 ** k
        with g.region('learn_verify'):
            V = np.zeros((2 ** self.PRB, L), U8)
            for i in range(k):
                V[i] = [(t >> i) & 1 for t in range(L)]
            V[self.CREF1] = 1                                              # constant wiring
            def ev(nodes):
                W = V.copy()
                for r, (x, y) in enumerate(nodes):
                    W[self.KV + r] = g.N(g.read(g.eq(self.prkeys2, bits(x, self.PRB)), W),
                                         g.read(g.eq(self.prkeys2, bits(y, self.PRB)), W))
                return W
            WL, WR = ev(lhs), ev(rhs)
            lv = g.read(g.eq(self.prkeys2, bits(lroot, self.PRB)), WL)
            rv = g.read(g.eq(self.prkeys2, bits(rroot, self.PRB)), WR)
            eq = g.eq(lv, rv)
        self.counters['learn_lanes'] += L * (len(lhs) + len(rhs))
        return int(eq)

    # ================================================================== 4. economical acquisition
    def _learn_gated(self, a, b, c, supp):
        g, s = self.g, self.s
        if self.learn_gate and self._last_check['S'] < self.learn_gate:
            self.counters['learn_gated'] += 1
            return
        if self.judge_learn:
            # acquisition judgment: the same gate-level cost model that decides USE decides
            # whether knowledge for this support regime is worth ACQUIRING.  A rule learned here
            # would only ever be attempted where the model says attempt.
            with g.region('judge_learn'):
                worth = int(self._judge_model(bits(self._last_check['S'], self.SBn)))
            if not worth:
                self.counters['learn_judged_out'] += 1
                return
        if self.neg_cache:
            key = np.stack((a, b, c))
            with g.region('negc'):
                hit = g.AND(s['nc_v'], g.eq(s['nc_key'].reshape(self.NCS, -1), key.reshape(-1)))
                if int(g.any(hit)):
                    self.counters['negc_hits'] += 1
                    return
        n0 = len(self.learn_log)
        self._cone_region = 'learn_cone'
        try:
            self._learn(a, b, c)
        finally:
            self._cone_region = None
        if self.neg_cache and len(self.learn_log) > n0 and self.learn_log[-1]['result'] in ('instance_only', 'too_large'):
            with g.region('negc'):                                         # failure certificate (ring buffer)
                w = g.eq(keys(self.NCS, len(s['nc_ptr'])), s['nc_ptr'])
                s['nc_key'] = g.mux(w[:, None, None], np.stack((a, b, c)), s['nc_key'])
                s['nc_v'] = g.OR(s['nc_v'], w)
                s['nc_ptr'], _ = g.add(s['nc_ptr'], bits(1, len(s['nc_ptr'])))
            self.counters['negc_stores'] += 1

    def _learn(self, a, b, c):
        if self.const_pat or self.reclaim:
            return self._learn08(a, b, c)
        return super()._learn(a, b, c)

    def _learn08(self, a, b, c):
        """EDI07 `_learn` with constant frontier nodes abstracted as pattern constants
        (const_pat) and with reclamation of the least-used unreferenced rule (reclaim)."""
        g, s, n = self.g, self.s, self.n
        if not self.reclaim:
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
            eN, eC = [int(x) for x in np.flatnonzero(exN)], [int(x) for x in np.flatnonzero(exC)]
            kids = {}

            def kid(j):
                if j not in kids:
                    sj = self._oh(self.nkeys, self.nkeys[j])
                    kids[j] = (num(g.read(sj, s['n_a'])), num(g.read(sj, s['n_b']))) if int(g.any(g.AND(sj, s['n_int']))) else None
                return kids[j]
            for j in eN + eC:
                kid(j)
        consts = {n: self.CREF0, n + 1: self.CREF1} if self.const_pat else {}
        X = []
        rec = dict(a=A, b=B, c=Cc, depth=0)
        while True:
            body = set(eN) | set(eC) | set(X)
            front_all = sorted(({x for j in body for x in kids[j]} | {A, B} | ({Cc} if Cc not in body else set())) - body)
            front = [x for x in front_all if x not in consts]
            self.counters['const_frontier'] += len(front_all) - len(front)
            self.counters['host_ops'] += len(body) + len(front_all)
            k = len(front)
            lnodes = sorted(set(eN) | set(X)); rnodes = sorted(set(eC) | set(X))
            rec.update(k=k, lhs_nodes=len(lnodes) + 1, rhs_nodes=len(rnodes))
            if k > self.KV or len(lnodes) + 1 > self.EP or len(rnodes) > self.EP:
                self.counters['learn_too_large'] += 1; rec['result'] = 'too_large'; self.learn_log.append(rec); return
            vref = {x: i for i, x in enumerate(front)} | consts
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
            grow = [x for x in front if kid(x) is not None]
            if not grow:
                self.counters['learn_instance_only'] += 1; rec['result'] = 'instance_only'; self.learn_log.append(rec); return
            X += grow; rec['depth'] += 1
        self._store_rule08(k, lhs, lroot, rhs, rroot, rec)

    def _store_rule08(self, k, lhs, lroot, rhs, rroot, rec):
        g, s = self.g, self.s
        if self.reclaim:
            with g.region('learn_store'):
                anyfree = g.any(g.NOT(g.OR(s['r_v'], s['r_q'])))
            if not int(anyfree):
                victim = self._reclaim_victim()
                if victim is None:
                    self.counters['reclaim_blocked'] += 1
                    self.counters['learn_full'] += 1; rec['result'] = 'memory_full'; self.learn_log.append(rec); return
                with g.region('reclaim'):
                    s['r_v'] = g.AND(s['r_v'], g.NOT(victim))
                    s['r_uses'] = g.mux(victim[:, None], np.zeros(self.UB, U8), s['r_uses'])
                self.counters['reclaimed'] += 1
        self._store_rule(k, lhs, lroot, rhs, rroot, rec)

    def _store_rule(self, k, lhs, lroot, rhs, rroot, rec):
        g, s = self.g, self.s
        n0 = self.counters['learned']
        super()._store_rule(k, lhs, lroot, rhs, rroot, rec)
        if self.counters['learned'] > n0:
            w = g.eq(self.rlkeys, self.rlkeys[rec['slot']])
            with g.region('learn_store'):
                s['r_cert'] = g.OR(s['r_cert'], w)                         # learned rules carry their own certificate
                s['r_q'] = g.AND(s['r_q'], g.NOT(w))

    def _reclaim_victim(self):
        """Least-used valid rule not referenced by any stored node's justification."""
        g, s = self.g, self.s
        with g.region('reclaim'):
            ref = np.zeros(self.RC, U8)
            just_rule = g.AND(s['n_v'], g.eq(s['n_just'], bits(JUST.index('learned_rule'), 3)))
            if int(g.any(just_rule)):
                for j in np.flatnonzero(just_rule):
                    ref = g.OR(ref, g.eq(self.rlkeys, s['n_rule'][j]))
            elig = g.AND(s['r_v'], g.NOT(ref))
            if not int(g.any(elig)):
                return None
            uses = s['r_uses']
            # minimum-uses eligible rule: tournament on (uses), ties -> lowest slot
            found, _, rid = g.tournament(elig, uses, self.rlkeys)
            return g.eq(self.rlkeys, rid)

    # ================================================================== persistence
    def save(self, path):
        super().save(path)

    @classmethod
    def load(cls, path, **kw):
        z = np.load(path)
        m = EDI07.load.__func__(cls, path)
        for k in cls.FIELDS:
            if k in z.files:
                m.s[k] = z[k].copy()
        for k, v in kw.items():
            setattr(m, k, v)
        return m
