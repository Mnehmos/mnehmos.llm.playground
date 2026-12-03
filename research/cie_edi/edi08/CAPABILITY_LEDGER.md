# EDI08 capability ledger

Labels as in `../edi07/CAPABILITY_LEDGER.md`.
- **Origin:** programmed, trained (registers updated by the machine from the outcomes of
  its own decisions; no gradient training) or discovered (content the machine produced
  from its own verified work).
- **Evidence:** T = Lean model theorem; K = kernel certificate on a persisted export;
  X = experiment against the independent reference; R = regression.

**Retained.**
- With every EDI08 mechanism off, EDI08 reproduces EDI07 bit for bit, and therefore
  EDI06S and EDI06 (R, `results/regress.json`).
- The EDI06 regress and controls, EDI06S and EDI07 runs reproduce through EDI08 with
  identical decisions and fields (R).
- Disclosed: the activation counts of EDI07 included a per-activation overhead that this
  regression exposes. They are corrected in `HOST_CHANNELS.md`. Decisions are unaffected.

## New capabilities

| # | Capability | Mechanism | Origin | Evidence |
|---|---|---|---|---|
| 1 | **Endogenous certification of migrated knowledge** | Staged slot; gate-level structural test; `2^k`-lane semantic test; quarantine | programmed | T `admit_sound`, `admitOK_universal`; K C8.1 (verdicts = kernel, both directions, n = 6, 8, intact and corrupted); X 0 errors / 0 unsound with corrupted memories, `trusted` control unsound |
| 2 | Certificate reuse | Duplicate CAM checked first; a bit-identical certified rule is reused, not re-checked | programmed | T `admit_reuse`; X readmit 59/59 reused, 6.79 M vs 10.70 M activations |
| 3 | Deferred certification | `lazy` admission: semantics at first match, uncertified rules never justify merges | programmed | T `lazy_sound`; X 0 errors; one unused corrupt rule stays resident, uncertified |
| 4 | **Dependency-local refinement** | A refutation writes the new lane only for the refuted check's cone, from the check's scratch values | programmed mechanism; **discovered content** (the counterexample lanes are the machine's own distinctions) | T `local_refine_separates`, `sigok_update`; X refine region 70–74% → < 1.1% (n = 10); exact/eager 0.40–0.46 (n = 10), 0.55–0.67 (n = 8) |
| 5 | Partial signatures with exact decisions | Validity bits; masked candidates; on-demand cone-local lane completion with memo write-back | programmed | T `masked_complete`, `new_class_sound`, `magree_total_iff`, `sigok_nand`; X outcome traces identical to eager in every run; audit on every valid lane |
| 6 | Distinction knowledge as persistent lanes | A separating lane never disappears, so a refuted pair is never a candidate again | programmed (consequence of 4) | T `local_refine_separates`; T `ineq_not_stable`, `cond_ineq_subst`, `dependency_certificate` (why reusable distinctions need preconditions) |
| 7 | Judgment over lemma use | `random` (LFSR), `fixed`, `cost` (log-domain model), `learned` (support-bucket experience registers), `hybrid` | B4: programmed. B5 and B6: **trained** on the machine's own attempt and hit counts | T `attempt_pays_iff`; `log_compare_sound` hypothesis **not met** (margin 0). X Judgment table. |
| 8 | Judgment over acquisition | The same model decides whether a check-proved merge is learned | programmed (B4A) / trained (B5A, B6A) | X Judgment table (`_acq`) |
| 9 | Failure certificates | Negative cache keyed by immutable node ids | programmed | T `analysis_append_stable` (append-only table), `overwrite_breaks` |
| 10 | Constant-aware abstraction | Frontier constants become pattern constants `CREF0/1` | programmed | T `const_subst_fixed`, `const_rule_universal`; K C8.2; X `instance_only` 6 → 0 (n = 6), 10 → 0 (n = 8) |
| 11 | Rule reclamation | Least-used rule not referenced by a `learned_rule` justification | programmed | T `rule_reclaim_preserves`, `reclaim_referenced_breaks`; X 0 errors with 199–293 reclamations |
| 12 | Complete diagnostic accounting | Regions `admit_*`, `complete`, `judge*`, `negcache`, `learn_cone`, `best_cone`; shadow checks restored from the totals; `dec_log`, `admit_log` | — | `results/*.json` (`accounting = 2`). Host bookkeeping is `host_ops`, not activations. |

## Remaining external dependencies
1. **Task supply (H_env):** circuits, their order, and the held families.
2. **Supplied constants:**
   - bounds: rule capacity, `KV`, `EP`, node table 1536;
   - judgment constants `LM, LL, LR`, derived once from EDI07 measurements;
   - B3's threshold and B2's rate (offline calibration and rate matching);
   - learn gate 4, reclamation capacity 16.
3. **Host control** (`HOST_CHANNELS.md`): loop scheduling, recursive matching, frontier
   construction and renumbering remain host code on gate-read values. Determinism of
   host decisions is not neural execution.
4. **Independent verification stays external:** `reference06s.py`, `audit08`,
   `_rule_tt08`, C8, and the generator's well-formedness re-check. These are controls on
   the endogenous certification, not part of it.

## Negative results and limitations
- **No lemma configuration beats lemmas-off.** This holds on the standard family and
  on every held family.
  - Policies tested: every programmed, trained and hybrid policy, with or without
    acquisition judgment, and the B7 oracle except on Fvar.
  - The measured ceiling (2.7–10% and shrinking with n) explains it.
- **Laziness has an ingestion tax.** At n = 6 phase B, one seed out of three is slower
  than eager (1.155).
- **Experience does not reliably help.** Genuine history is best on one family of
  three.
- **Learned judgment (B5) over-attempts.** It is the worst judged policy, except with
  acquisition judgment.
- **The programmed fixed control (B3) is cheapest on Frand and Fvar,** where hardly any
  lemma applies. Judgment does not beat fixed controls everywhere (criterion 8).
- **Reclamation keeps learning alive but costs more** than a small, never-reclaimed
  memory.
- **Lazy admission can leave a resident, uncertified rule** that occupies a slot.
- **The cost comparator is heuristic.** `log_compare_sound` needs margin ≥ 2, and the
  machine uses 0.
- **Simulation only.** This is a NumPy simulation of the gate machine under the
  simulator's cost model, with no cost theorem (P8.2).
