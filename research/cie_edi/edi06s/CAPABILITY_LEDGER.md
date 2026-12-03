# EDI06S capability ledger

Labels are those of `../edi06/CAPABILITY_LEDGER.md`.
- **Origin:** programmed, trained (EDI06S has none), or discovered.
- **Evidence:** T = Lean theorem, K = kernel certificate on a persisted state,
  X = experiment against the independent reference (`reference06s.py`), R = regression.

**Retained.** Every EDI05 and EDI06 capability is retained in the same machine:
- the EDI06 regress and controls are re-run with identical decisions (R);
- the full EDI06 main experiment is re-run through EDI06S with identical decisions and
  every EDI06 state field bitwise equal (R).

## New capabilities

| # | Capability | Mechanism | Origin | Evidence |
|---|---|---|---|---|
| 1 | Stable executable identity without a truth table | Node = slot, definition = canonical child pair, class id `n_rep` never renamed | programmed mechanism; discovered classes | T `fr_exact`; K C6S (n = 4, 6); X class-id equality = function equality in every complete configuration, n = 4–10 |
| 2 | Structural hashing / shared intermediates | CAM on the child pair; congruence | programmed | T `strash_congr`; X strash hits in every policy |
| 3 | Verified local rewriting | Five built-in identities, plus canonical order (commutativity) | programmed (rules supplied, not discovered) | T `rule_*`; X |
| 4 | Proof-certified equivalence classes | Merge only by rule, strash, support-reduced check or complete observation | programmed policy; discovered equivalences | T `addNew_preserves`, `addMember_preserves`, `support_sufficient`, `complete_sufficient`; K C6S `_classes`, `_reduced`; X `check_audit` 100% correct |
| 5 | Retained alternative representations | `retain`: merged nodes kept as class members | programmed switch | X replay cost, and checks avoided on replay |
| 6 | Tree-, circuit- and stable-identity distinction | `n_tree` (saturating tree cost), cone size by backward marking, `c_best` extraction | programmed | X `best_member_minimal_cone` = every class; measured classes where the tree-optimal member differs from the circuit-optimal member, and where the stable-id member is not circuit-optimal |
| 7 | Selective observation by unresolved distinctions | Points are added only from counterexamples of failed checks | programmed rule; discovered points | T `refine_separates`, `refine_keeps`, `cex_fresh`; X `points_added = check_refuted` |
| 8 | Certificates replace observation only when sufficient | Complete-observation test with distinct points; support-reduced exhaustive check | programmed | T `complete_sufficient`, `support_sufficient`, `sig_insufficient`, `count_complete_needs_distinct`; controls `sig_trust`, `support_cut` |
| 9 | Full cost accounting | Per-region activations, lane-evaluation counters, node and point storage bits, replay cost | — | `results/geometry_n*.json`, `results/summary.json` |

## Remaining external dependencies
1. **Task supply (H_env):** the circuits and their order.
2. **The rule set is supplied.** The five built-in identities are programmed. Learning
   new identities is EDI07.
3. **The policy is supplied.** The full, proof, selective and retain policies are
   constructor switches. Choosing among them by measured cost is judgment (EDI08).
4. **Independent verification** stays external: `reference06s.py`, the audit, and Lean
   C6S.

## Negative results and limitations
- **A soundness defect was found and fixed.**
  - The complete-observation test counted active lanes. It assumed distinct points, but
    seeded H_init points could repeat.
  - Caught by the independent audit at n = 4 (S2_p32: 2 unsound pairs).
  - Now an enforced precondition (`HOST_CHANNELS.md`).
- **Selective observation is not cheaper than full observation in activations** at these
  sizes. Global resimulation of every representative per counterexample, and exhaustive
  checks of true equivalences, dominate (see README).
- **Proof-only (S1) is sound but incomplete.** Rules and strash alone leave hundreds of
  pair errors (missed merges, never false merges) at every n.
- **No SAT and no word-parallel simulation.** Checks are exhaustive over the joint
  structural support, so the cost is 2^|S| times the cone size.
- **No deferred rebuilding, no saturation and no eviction.**
- **NumPy simulation** of the gate machine; per-region activation counts are those of
  the simulator's cost model (one-hot `read` = rows × width).
