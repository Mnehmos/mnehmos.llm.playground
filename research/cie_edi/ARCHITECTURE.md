# Architecture changes justified by the proofs

Each change below is derived from a proved theorem or counterexample. None of them is
applied to the preserved checkpoints.

**Status (EDI05, `edi05/`):** A1, A2, A3, A5, A6 and A7 are implemented in the
consolidated machine and verified experimentally (`edi05/README.md`). A1 is also proved
for the model (`E05_LiveEdit.lean`, E5.a–f), and A6 is shipped as the kernel certificates
C5.a and C5.b (`E05_Certificates.lean`). A4 is measured but not acted on: per-module DAG
live cost is compared with the tree optimum. A8–A12 remain proposals (EDI06–EDI09).

**Status (EDI06, `edi06/`):**
- A4 is acted on. `dag` registers separate tree cost from the shared witness circuit, and
  certified reorganization (E6.a–e) brings every module to or below its tree optimum.
- A9 is partially addressed: reorganization keeps dependency integrity and the original
  interface. Reclamation is not implemented.
- New architecture change, justified by P5.4 and P6.1: **cost-layered admission** for
  sparse stores.

**Status (EDI06S, `edi06s/`):**
- A8 is acted on. Observation points are acquired only from counterexamples of failed
  exact checks (`refine_separates`). Checks are exhaustive over the joint structural
  support only (`support_sufficient`). Bare signature agreement never authorizes a merge
  (`sig_insufficient`).
- A6 is extended with C6S, a kernel certificate over persisted node tables.
- **New, A13. A count is not a coverage certificate.** "All lanes active" certifies
  complete observation only under pairwise-distinct points
  (`count_complete_needs_distinct`).
  - Refinement maintains distinctness (`cex_fresh`).
  - Seeded points are a checked H_init precondition.
  - Found by the independent audit, not by design.
- **New, A14. Stable identity and optimal extraction are separate registers.** The class
  id is never renamed. The optimal member is extracted into `c_best`. Tree-optimal and
  circuit-optimal members differ in measured classes.

**Status (EDI07, `edi07/`):**
- A6 is extended with C7, a kernel certificate over persisted lemma memories.
- **New, A15. Re-certify the abstraction, not just the instance.** A merge proved on an
  instance must be re-checked on its own formal `2^k` table before it is stored as a rule
  (`instance_not_general`, `table_identity_subst`).
  - Storing the abstraction without this check (`gen_cut`) produced unsound merges at
    every `n`.
- **New, A16. Migrated knowledge is a trust boundary.** A rule memory crossing H_init is
  sound only under `MemOK` (`migrate_preserves`).
  - EDI07 does not re-check migrated rules. The corrupted-memory control was used
    unchecked and caused unsound merges.
  - The architecture change justified here is to re-run the generalization certificate
    on migration (P7.3, not yet implemented).
- **New, A17. Charge a proof mechanism against the work it can actually replace.**
  - A learned equivalence rule can only replace an *equivalence* check, never a
    refutation and its refinement.
  - In EDI07 the replaceable share was small (exhaustive checks were 4–17% of the S2
    activations), and matching cost more than it saved.
  - Proof reuse must be gated by a measured cost model (EDI08 judgment), not applied
    unconditionally.

**Status (EDI08, `edi08/`):**
- **A16 implemented.** Migrated rules are admitted transactionally by the receiver:
  - a gate-level structural test, then a `2^k`-lane semantic test, before any use;
  - quarantine on failure;
  - certificate reuse and lazy certification as alternatives;
  - `admit_sound`, `lazy_sound`; C8.1 agreement with the kernel.
  - The `trusted` mode remains only as a control.
- **A17 measured.**
  - The shadow-check ceiling of equality lemmas is 8–10% (n = 6), 3–5.5% (n = 8) and
    2.7–2.9% (n = 10) of the exact base.
  - Every tested judgment policy stays above lemmas-off.
- **New, A18. Refine where the refutation is, not everywhere.**
  - A refuted check already holds the values of the refuted pair's cone at the
    counterexample.
  - Writing that lane only for that cone (`local_refine_separates`) and completing other
    lanes on demand (`magree_total_iff`) keeps every decision identical to the eager
    machine.
  - It cuts total activations to 0.40–0.46× (n = 10) and 0.55–0.67× (n = 8).
  - The change pays only when points are added often. A per-ingestion tax makes it a loss
    at n = 6 phase B in one seed of three.
- **New, A19. Admit, then reuse, then defer, in that order of preference only when
  overlap exists.**
  - Certificate reuse is cheaper than re-certification only when the receiver already
    holds the rules.
  - Otherwise the duplicate search costs more than a `2^k ≤ 64` re-check.
- **New, A20. Charge cone marking to the mechanism that requests it.**
  - Accounting v2 attributes learning's and best-member update's cone marking to
    `learn_cone` and `best_cone`. EDI07 charged both to `check_cone`.
  - Totals were unaffected.

### A1. Use the live cone, not the address, as the edit cost (EDI04)
*(implemented in EDI05: gate-level live-cone sweep; E5.a–f)*
- **Evidence:** `address_proxy_counterexample` shows that a commit can lower the address while
  raising the live cone. The recorded trials happen to decrease the cone
  (`edi04_trials_correct`), but that is a property of the trial distribution, not of the
  editor.
- **Change:** extend `valid` with `liveSize(w) < liveSize(old)`, computed by a
  reachability sweep (bounded by `k` gates), and keep the earliest such `w`.
- **What the proofs give after the change:** `edit_transaction` still applies, and strict
  decrease becomes a decrease of *actual* cost.

### A2. Enforce well-formedness at the read port (EDI04 and any program memory)
*(implemented in EDI05: load-time well-formedness circuit sets `fault`; E5.e)*
- **Evidence:** `forward_reference_reads_zero`.
- **Change:** add a gate-computed `addr < 4+i` check per gate. A violation should raise a
  fault flag instead of reading 0.
- **Value:** this turns a silent semantic change into a rejected transaction (O4
  `txn_rejected`).

### A3. Cost width must be sized to the optimum, and overflow must stay flagged (EDI03)
*(implemented in EDI05: the adder carry blocks the write; overflow experiment)*
- **Evidence:**
  - `overflow_absent`: optima `≥ B` vanish from the table.
  - `wraparound_unsound`: wrap-around breaks the certificate.
  - `counting_lower_bound`: `(n+4)^(2s+1) < 2^(2^n)` forces some function to need
    more than `s ≈ 2^n / (2·log₂(n+4))` cells. So no fixed width suffices for full
    coverage as `n` grows.
- **Change:**
  - Keep the carry-out flags. They are essential.
  - Report "absent" as "optimum ≥ B", never as "unrealizable".
  - Size the width as `⌈log₂(max expected optimum + 1)⌉`.

### A4. Distinguish tree optimality from circuit (DAG) optimality
- **Evidence:** `edi03_nochange_round_optimal` certifies **tree** cost only.
  `edi03_n2_xor_tree_five` and `xor_dag_vs_tree` show the gap (5 vs 4).
- **Change:** if circuit cost is the target, the memory must store shared nodes with
  reference counts. O14 gives the sound reuse (`evalD_unfold`), replacement
  (`replace_preserves`) and reclamation (`reclaim_preserves`) rules.

### A5. Read "no change" only as closure under the operations that were tested
*(implemented in EDI05: full-round `changed` latch over the occupied prefix)*
- **Evidence:** `nowrite_closure` covers only the `(pc, j)` pairs that were actually swept.
- **Change:**
  - Keep the full-round `changed` latch.
  - Never infer halting from a partial sweep.
  - Halting certifies optimality only together with the witness invariant (O7).

### A6. Ship certificates with results
*(implemented in EDI05: certificates C5.a, C5.b)*
- **Evidence:** `tableCheck_sound`. A recorded table plus its own child pointers is a
  self-contained optimality certificate, checkable in Lean without re-running the machine
  (`edi03_n2_optimal`).
- **Change:** export `v, c, a, b, leaf` with every run, as EDI03 already does, and
  verify it with `Certificates.lean`.

### A7. Make the host interface explicit, and do not count decisions
*(implemented in EDI05: `edi05/HOST_CHANNELS.md`, causal controls)*
- **Evidence:**
  - `decision_count_insufficient`: an uncounted channel can steer the trace.
  - `noninterference`/`trace_equiv_implies_independent`: closure is *exactly*
    host-independence of the transition.
- **Change:**
  - Type each machine as `δ : S → E → H → S`.
  - List the `H` channels: clock, enable, initialization, candidate injection.
  - Claim closure only for the decision channels proved to be ignored. EDI03 qualifies.
    EDI02 qualifies with candidates as `E`. EDI01 does not qualify.

### A8. Selective observation is NP-hard combinatorics; budget it as such
- **Evidence:** `sufficient_iff_hits` and `hitting_set_reduces` (exact interreduction with
  hitting set). `proof_cost_pairs_k5` shows that acquisition cost and proof cost differ.
- **Change:**
  - Use greedy hitting set (the log-approximation is standard, not proved here).
  - Account separately for probes bought and pairs certified.

### A9. Reclaim only after an integrity check
- **Evidence:** `reclaim_preserves` holds under the "no live reader" closure condition.
  `reclaim_live_dependency_breaks` shows what happens without it.
- **Change:** before tombstoning, compute live readers with the same reachability sweep as
  A1.

### A10. Power-of-two padding in reductions (EDI01 `equal`)
- **Evidence:** EDI01's pairwise OR reduction has no odd-length padding. EDI02's `any`
  does pad, with OR-neutral 0.
- **Change:** use the padded `any` everywhere. The audit in `CORRESPONDENCE.md` records the
  EDI01 hazard.

### A11. Judgment requires uniform error bounds and default abstention
- **Evidence:** `regret_two_eps` and `abstention_safety` need a *uniform* `ε`.
  `nonuniform_error_unbounded_regret` shows the guarantee fails without it.
- **Change:** a learned estimator should come with a per-action validated error bound. Act
  only when the estimated margin over abstention exceeds `2ε`.

### A12. Hypothesis expansion must not be read as a correction of the truth
- **Evidence:** `expansion_not_truth`, `predict_sound`.
- **Change:** after expanding to restore consistency, keep predicting by unanimity with
  abstention. A non-empty version space alone carries no correctness guarantee.
