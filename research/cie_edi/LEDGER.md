# CIE-EDI01–04 — Lean 4 theorem ledger (EDI-M01)

Formalization: `research/cie_edi/lean/` (Lean `v4.24.0`, core only, no Mathlib, no
external dependencies). The original evidence is in `research/cie_edi/handoff/`, a
byte-identical import of `CIE-EDI-Lean4-handoff.zip`. The formalization never writes there.

**Qualification status (checked):**
- A clean `lake build` succeeds: 31 jobs (`lean/logs/build.txt`).
- There are 0 `sorry`, 0 `admit`, 0 `axiom` declarations, and no `native_decide`,
  `implemented_by` or `extern`.
- `#print axioms` was run over all 258 theorems (219 for EDI-M01, 14 for EDI05, 25 for EDI06) (`lean/logs/axioms.txt`). Each depends on a
  subset of `{propext, Classical.choice, Quot.sound}`, the standard Lean axioms. None
  depends on `sorryAx` or `Lean.ofReduceBool`.
- Direct dependencies of all theorems are listed in `lean/logs/deps.txt`.
- The EDI05 state certificates build separately: `lake build EDI05Cert` succeeded (18 jobs,
  10 min 21 s, `lean/logs/edi05cert_build.txt`). Their axioms (`lean/logs/axioms05.txt`) are
  also standard only. `lake build EDI06Cert` succeeded (22 jobs, 2 min 34 s,
  `lean/logs/edi06cert_build.txt`). Its axioms (`lean/logs/axioms06.txt`) are standard only.
- EDI06S: the 26 theorems of `E06S_Struct.lean` are in the default build
  (`lean/logs/axioms06s.txt`). `lake build EDI06SCert` succeeded (19 jobs, 197 s, peak
  10.4 GB, `lean/logs/edi06scert_build.txt`). Its axioms (`lean/logs/axioms06scert.txt`)
  are `propext` and `Quot.sound` only.
- EDI07: the 9 theorems of `E07_Lemma.lean` are in the default build
  (`lean/logs/axioms07.txt`; standard axioms only). `lake build EDI07Cert` succeeded
  (9 jobs, 9 s, `lean/logs/edi07cert_build.txt`). Its axioms are in
  `lean/logs/axioms07cert.txt`: the per-memory `decide +kernel` checks use no axioms, and
  the universality corollaries use the standard axioms.

- EDI08: the 27 theorems of `E08_Local.lean` are in the default build
  (`edi08/logs/axioms08.txt`; standard axioms only). A clean default `lake build`
  including them succeeded (32 jobs, 47 s, `edi08/logs/build.txt`). `lake build EDI08Cert`
  succeeded (11 jobs, 19 s, `edi08/logs/edi08cert_build.txt`). Its axioms are in
  `edi08/logs/axioms08cert.txt`: the per-export `decide +kernel` checks use no axioms, and
  the universality corollaries use the standard axioms.

## Status legend

| Tag | Meaning |
|---|---|
| **P** | Proved: an unconditional universal theorem. |
| **C** | Conditional guarantee: proved under hypotheses that are stated in the theorem and listed here. |
| **R** | Refuted: a naive or stronger version of the claim is false. A counterexample is proved in Lean. |
| **K** | Kernel certificate: a finite fact about the *recorded* checkpoint data, checked by `decide`. |
| **F** | Refinement: a Lean model is proved equal to a gate-level construction from the Python source. |
| **E** | Empirical only: supported by the Python run's assertions, not formalized. |
| **O** | Open: not established. |

---

## 1. NAND threshold, completeness, transition realizability — `O01_Nand.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `neuron_realizes_nand` | The cell `(−1,−1, bias 2, >0)` computes NAND on all binary inputs. |
| R | `nonstrict_threshold_is_not_nand` | With the threshold `≥0` the same weights give constant 1. Strictness is necessary. |
| P | `neuron_output_binary` | The cell output is always 0/1. |
| P | `functional_completeness` | Every `f` that depends only on `x₀..x_{n-1}` is computed by a NAND expression over those variables and the constants. |
| C | `transition_realizable` | If each next-state bit depends only on `k` state and `m` input bits, a bank of NAND circuits reproduces the abstract trace at every time and for every input stream. |

## 2. Complete semantics and identifiability — `O02_Semantics.lean`
| Status | Theorem | Statement |
|---|---|---|
| C | `tt_eq_iff_equiv` | For formulas scoped to `n` variables, equal truth tables ⇔ pointwise equivalence. |
| P | `identifies_iff_separates` | Observations `O` identify `g` in class `H` iff every `h ∈ H`, `h ≠ g`, disagrees with `g` on some point of `O`. |
| P | `complete_observation_identifies` | Complete observation identifies relative to every class. |
| R | `unobserved_point_breaks_identification` | If `H` contains `g` flipped at an unobserved point, `O` does not identify `g`. Relative to *all* functions, only complete observation identifies. |
| P | `constants_identified_by_one_point` | Relative to the class `{0,1}`, one point suffices. Identifiability is relative to the hypothesis class. |

## 3. Semantic quotient — `O03_Quotient.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `equiv_congr_ctx`, `equiv_nand` | Equivalence is a congruence for every pure context. |
| C | `cheaper_rep_in_context` | With context-independent additive costs, swapping in an equivalent, no-more-expensive subterm preserves semantics and never raises cost, in every context. |
| P | `quotient_coverage` | The EDI01 quotient run through `D` covers the semantics of every expression of size `≤ D`, at a layer `≤` its size. |
| P | `quotient_cheapest` | The kept representative of such a semantics has minimum size. |
| P | `quotient_layer_unique`, `quotient_seen_sound` | Each semantics is kept on one layer only, and every seen key has a representative. |
| K | `edi01_quotient_n2`, `edi01_quotient_n3` | The Lean enumerator reproduces the recorded EDI01 rows: `[4,3,3,3,1]`/14 and `[5,6,12,25,31]`/79. |
| K | `edi01_n2_two_missing` | 2 of the 16 two-input functions (XOR, XNOR) need more than 4 NANDs. |

## 4. Preservation, rejected-state equality — `O04_Preservation.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `txn_rejected` | A rejected transaction leaves the state identical. |
| C | `interface_invariant` | If the validator only accepts interface-preserving proposals, the interface is invariant over any finite sequence of transactions. |
| F | `bank_rejected` | EDI02: if no slot is written, the bank is unchanged. |
| F | `bank_frame` | EDI02: every valid slot with a different key is untouched. Protected interface = all other keys. |
| F/C | `bank_step_cases`, `bank_uniq_preserved` | Under unique valid keys, a bank step is exactly a finite-map update: no change, replace on a strictly cheaper match, or insert into the first free slot. Uniqueness is preserved. |
| F | `lessAux_correct` | The MSB-first bit-serial NAND comparator computes unsigned `<`. |
| F | `xor_four_nand`, `mux_nand` | The 4-NAND XOR and the NAND mux used by the gate library are correct. |
| E | — | The Hillis–Steele `first` (one-hot first free slot) at gate level: covered by the 1800 EDI02 assertions, not proved. `firstFree` is its specification. |

## 5. Construction — `O05_Construction.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `raw_complete`, `closure_contains_all` | Every finite expression appears in the raw enumeration at the layer equal to its size (structural induction). |
| P | `raw_sound` | Every enumerated expression is well-scoped and has the size of its layer. |

## 6. Cost optimality (Bellman) — `O06_Bellman.lean`
| Status | Theorem | Statement |
|---|---|---|
| C | `bellman_exact` | Closed table + witness-sound pointers + `κ ≥ 1` + entries `< B` ⇒ the table is *exactly* the minimum tree cost, on precisely the semantics with optimum `< B`. |
| C | `bellman_recurrence`, `bellman_unique` | Under the same hypotheses, the Bellman recurrence holds with equality and the certified table is unique. |
| R | `zero_cost_cycle_counterexample` | With `κ = 0`, a cyclic, self-justifying all-zero table passes both checks yet is wrong. Positivity is necessary. |
| C | `overflow_absent` | Semantics with optimum `≥ B` are never valid. An 8-bit cost certifies only optima `≤ 255`. |
| R | `wraparound_unsound` | Modular (wrap-around) costs break the certificate. Overflow must be flagged, as EDI03 does. |
| — | (scope) | All of this is **tree** cost. DAG sharing is O14, where `xor_dag_vs_tree` shows 4 < 5. |

## 7. Executable memory (EDI03) — `O07_Memory.lean`
| Status | Theorem | Statement |
|---|---|---|
| C | `step_preserves_inv` | Every EDI03 tick preserves semantic addressing, address bounds `< cap`, child validity, and strict cost decrease along child pointers. Needs `op` closed on `[0,cap)`. |
| P | `no_pointer_cycle`, `follow_rank` | Child pointers strictly decrease cost, so the dependency graph is acyclic. |
| C | `recon_correct` | Fuel-bounded reconstruction terminates and yields a tree denoting the address, using only genuine leaves, at cost `≤` the stored cost. |
| C | `stable_reference` | Along any run, a valid address stays valid, its cost never rises, and its reconstruction keeps the same denotation even when the children are rewritten. |

## 8. Termination — `O08_Termination.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `ranking_terminates` | Strict decrease of a natural potential reaches a fixed point within `Φ(s)` steps. |
| F | `tournament_eq_argmin`, `pick_assoc` | EDI03's pairwise tournament (ties → left) = linear argmin, for any number of rounds. |
| F | `step3_is_Step` | The deterministic tick refines the relational tick of O7, so all O7 invariants apply. |
| C | `nowrite_closure` | A no-write tick at `pc` certifies closure **only** for pairs `(pc, j)`. No-change certifies closure under the tested operations, nothing more. |
| C | `edi03_terminates`, `pot_bound` | Bounded sweep ranking: a no-change sweep occurs within `pot ≤ cap·B` rounds. |
| C | `edi03_nochange_round_optimal` | From the EDI03 initial state, the table at **every** no-change round (in particular the first, where Python raises `halt`) is the exact min-tree-cost table. |
| C | `edi03_halted_table_optimal` | Combined O6+O7+O8: such a round exists within `cap·B` rounds. |
| K | `edi03_n1_optimal`, `edi03_n2_optimal` | The *recorded* halted tables (n = 1, 2) are closed, witness-sound and Bellman-optimal, checked from `results.json` independently of the Python `reference`. |
| K | `edi03_n2_xor_tree_five` | All 16 functions are present; XOR and XNOR have tree optimum 5. |
| E | — | Gate-level ripple adder, overflow flags, equality decoder, `changed`/`halt` latches: modelled at the arithmetic/sweep level, checked by the Python run. |

## 9. Adaptive judgment — `O09_Judgment.lean`
| Status | Theorem | Statement |
|---|---|---|
| C | `regret_two_eps` | A uniform `ε` estimate ⇒ greedy regret `≤ 2ε` over a finite action set including abstention. |
| C | `abstention_safety` | Greedy is never `> 2ε` worse than abstaining, and an estimated margin `> 2ε` implies true improvement. |
| R | `nonuniform_error_unbounded_regret` | Without uniformity (exact on abstention, +101 on one action), regret is 100. |
| O | — | Whether any *learned* value estimator meets a uniform `ε` bound. No EDI checkpoint contains one. |

## 10. Compositional geometry — `O10_Geometry.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `geometry_hom_and_sufficient` | The lane geometry is a NAND homomorphism and separates exactly the inequivalent formulas. |
| P | `hom_key_collisions_congruence` | Collisions of a homomorphic key form a congruence. |
| R | `lossy_collision_not_equivalence` | A lossy key collides `x₀` with `1`. Collision ≠ equivalence. |
| R | `nonhom_key_not_congruence` | Popcount collisions are not preserved under composition. |
| P | `counting_lower_bound` | `(n+4)^(2s+1) < 2^(2^n)` ⇒ some `n`-input function needs more than `s` NAND cells (prefix-code counting argument). |
| P | `sixteen_input_function_needs_7000` | Some 16-input function needs more than 7000 cells. |

## 11. Proof calculus — `O11_ProofCalculus.lean`
| Status | Theorem | Statement |
|---|---|---|
| C | `deriv_sound` | refl/symm/trans/congruence/axiom/substitution derivations are sound given valid axioms. |
| P | `deriv_ctx` | Derivations lift through any context. |
| C | `matchP_sound`, `tryRules_sound`, `rewrite_sound` | The EDI01 matcher/rewriter with valid rules returns an equivalent, no-larger formula, for any fuel and any width. |
| P | `local_certificate_global` | EDI04's 4-lane equality certificate = full 2-variable truth table ⇒ the replacement is sound in **every** caller, with arbitrary argument formulas. |
| R | `partial_local_certificate_unsound` | Three of four lanes is not a certificate. |
| K | `edi01_rules_sound` | All 19 rules extracted by EDI01 `transfer.py` are valid identities and strictly size-reducing. |
| K+P | `edi01_transfer_sound` | Therefore rewriting **any** expression (any `n`) with the recorded rules is sound and non-increasing. EDI01 sampled 1000 expressions; this is universal. |

## 12. Transactional editing (EDI04) — `O12_Editing.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `edit_transaction` | Atomic commit or rollback. A commit makes the output an earlier wire with the same Boolean function of the module inputs (validity + preservation + strict address decrease). A rollback leaves the output identical and only sets `done`. |
| P | `module_fn_of_wtab` | Equal 4-lane tables ⇒ equal functions of the module inputs. |
| P | `edit_idempotent` | After committing to the earliest equivalent wire, the next transaction finds nothing. This explains the exact 240/240 commit/no-improvement split. |
| F | `tick_frame`, `chosen_not_done` | The scheduler edits only the chosen, unfinished module. |
| C | `m2_terminates` | From any invariant state (incl. the EDI04 initial state), the editor halts within 4 ticks. |
| R | `address_proxy_counterexample` | Committing 6 → 5 (address decrease) *grows* the live cone 1 → 2. The address is only a proxy for cost. |
| R | `forward_reference_reads_zero` | Without well-formedness, the neural read silently returns 0 for a forward reference. |
| K | `edi04_trials_correct` | For all 120 recorded trials × 2 modules: the program is well formed, the commit equals the recorded output, it is the earliest 4-lane-equivalent wire, the second transaction rejects, and the live cone strictly shrinks (per trial, not in general). |
| — | (scope) | EDI04 edits output references of synthetic predicate modules, not operative optimizer logic. |

## 13. Selective observation — `O13_Observation.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `sufficient_iff_separated` | A probe subset is sufficient iff every pair disagreeing on the target is separated by a probe. |
| P | `sufficient_iff_hits` | Sufficiency = hitting the family of separation sets. |
| P | `hitting_set_reduces` | Conversely, every hitting-set instance is a sufficiency instance. The two problems are interreducible. |
| P | `cert_sound` | A pair-by-pair separation certificate proves sufficiency. |
| P | `acquisition_one_probe`, `proof_cost_pairs_k5` | Acquisition cost (1 probe) and proof cost (10 pairs at `k = 5`) differ. |
| O | — | NP-hardness itself (a polynomial-time reduction in a complexity model) is not formalized. Only the exact combinatorial equivalence is. |

## 14. Reorganization — `O14_Reorganization.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `evalD_unfold` | Shared-DAG evaluation = evaluation of the unfolded tree (purity). |
| C | `replace_preserves` | Under dependency integrity, an equal-value node replacement preserves every node's value. |
| C | `reclaim_preserves` | Reclaiming a set closed under "no live reader" preserves all live nodes. |
| R | `reclaim_live_dependency_breaks` | Reclaiming a live dependency changes the output. |
| P | `xor_dag_vs_tree` | XOR: DAG of 4 NANDs vs tree of 5. |
| P | `lifecycle`, `lifecycle_no_saving` | A reorganization with cost `R` and per-use saving `δ` pays off over `u` uses ⇔ `R ≤ u·δ`. With no saving it never pays off. |

## 15. Abstraction — `O15_Abstraction.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `identity_subst`, `eval_subst` | Universal identities survive every substitution. |
| C | `table_identity_subst` | An identity checked on the complete table of its `k` formal variables survives every well-typed substitution into any width. |
| R | `partial_identity_not_stable` | A partially checked identity is not substitution-stable. |
| — | (scope) | Identities are *discovered* by EDI01 (collisions). The extraction algorithm (`transfer.py`, size-reducing filter) is *supplied*, not discovered. See `CORRESPONDENCE.md`. |

## 16. Hypothesis expansion — `O16_Hypothesis.lean`
| Status | Theorem | Statement |
|---|---|---|
| C | `empty_version_space` | With truthful data, an empty version space ⇒ the truth is not in the class (inconsistency relative to the assumption only). |
| C | `predict_sound` | Truth in class + truthful data ⇒ every non-abstaining prediction is correct. |
| P | `predict_abstains_on_empty` | An empty version space forces abstention. |
| P | `expansion_retention` | A confident answer of an expanded class is shared by the whole original version space. |
| R | `expansion_not_truth` | Expansion restores consistency, not truth: the consistent expanded class confidently mispredicts. |

## 17. Endogenous closure — `O17_Closure.lean`
| Status | Theorem | Statement |
|---|---|---|
| P | `noninterference` | Transition `δ : S → E → H → S` independent of host channel `H` ⇒ identical traces under all host streams, for each environment stream. |
| P | `trace_equiv_implies_independent` | The converse: trace equality for all host streams ⇒ independence. |
| P | `trace_determined` | The trace is a function of the initial state and the environment stream. |
| R | `decision_count_insufficient` | A clock-enable channel with decision count 0 still changes the trace. Decision counts do not establish independence. |
| F | `edi03_noninterference` | EDI03 `(memory, pc)` tick is closed for the host interface {initialize, clock, observe `halt`}. |
| P | `realizable_not_efficient` | Some 1-bit next-state function of 16 bits is realizable (O1) but by no formula with `≤ 7000` NAND cells (O10). Realizability ≠ efficiency. |
| — | (scope) | EDI01 is **not** closed (host enumerates, stores, decides retention). EDI02 is closed for decisions given the candidate stream as environment. EDI04 is closed for edit decisions on host-supplied modules. See `CORRESPONDENCE.md`. |

## EDI05 consolidation — `E05_LiveEdit.lean`, `E05_Sparse.lean`, `E05_Certificates.lean`
Implementation: `edi05/` (see `edi05/README.md`, `edi05/LEAN_HANDOFF.md`).

| Status | Theorem | Statement |
|---|---|---|
| P | `editL_transaction` (E5.a) | A live-cost transaction either commits a function-equivalent wire with a strictly smaller live cone, minimal among such wires, or rolls back exactly when none exists. |
| P | `editL_two_step` (E5.b) | After a commit, the next transaction rolls back: at most two transactions per module. |
| P | `editL_cost_mono` (E5.c) | Live cost never increases along transactions. |
| R | `address_proxy_counterexample_fixed` (E5.d) | On the EDI04 counterexample, `editL` keeps output 6 while EDI04's `edit` commits 5. |
| P | `forward_reference_refused` (E5.e) | Forward and out-of-range references fail `ValidModule`. |
| C | `editL_vs_edit` (E5.f) | Whenever EDI04's earliest equivalent wire was cheaper, `editL` commits a wire at least as cheap. |
| C | `sparse_exact_iff` (P5.4) | In a store that is witness-sound and closed relative to itself (κ ≥ 1), a stored cost is optimal iff some optimal tree has all its intermediates stored. |
| C | `sparse_sound` | Every stored cost of a witness-sound sparse store is attained by a real tree. |
| C | `sparse_lower`, `sparse_witness` | The lemmas behind P5.4. |
| K | `edi05_store_checked`, `edi05_store_optimal`, `edi05_store_complete` (C5.a) | The persisted EDI05 n = 3 store holds all 256 functions at their exact minimum NAND-tree cost. |
| K | `edi05_modules_checked`, `edi05_modules_correct` (C5.b) | Each of the 488 persisted modules is either an invalid module refused at load and untouched, or in exactly the state `editL` prescribes. |
| E | (gate level) | The gate-level `first`, popcount, live-cone sweep and pair-sweep coverage match `reference.py` on every run. They are not refined in Lean (P5.1–P5.3 are open). |
| O | P5.1, P5.2, P5.3 | Slot-indexed to address-indexed refinement, prefix/sweep coverage, and gate-level live-cone refinement (`edi05/LEAN_HANDOFF.md` §2). |

## EDI06 sparse geometry — `E06_Layered.lean`, `E06_Sketch.lean`, `E06_Reorg.lean`, `E06_SparseCert.lean`, `E06_Certificates.lean`
Implementation: `edi06/` (see `edi06/README.md`, `edi06/LEAN_HANDOFF.md`).

| Status | Theorem | Statement |
|---|---|---|
| C | `downward_closed_exact` (P6.1) | A store that is witness-sound, closed relative to itself, holds the leaves and is downward closed in the optimum stores every entry at exactly its optimum. |
| C | `allIn_of_cheap` | Every tree cheaper than the bound has all its intermediates stored. |
| C | `lowClosed_tree`, `layered_optimal` (P6.1′), `layered_complete` | Closure below level `T`, plus costs ≤ `T`, implies optimality of every stored cost and completeness below `T`. |
| P | `sketch_complete`, `sketch_distinct_sound`, `certified_match_exact` | Sketch disagreement soundly refutes equality. A certified match is exactly full equality. |
| R | `sketch_collision` | Sketch agreement does not imply equality. |
| P | `collision_lane`, `expand_separates`, `expand_keeps` | A collision exposes an unmasked separating lane. Expanding the mask with it separates the pair permanently. |
| P | `full_space_needs_all_lanes` | A mask sufficient for the whole function space contains every lane (no universal exact compression). |
| P | `reorg_cases`, `reorg_preserves`, `reorg_cost`, `reorg_valid` (E6.a–d) | Reorganization transaction semantics, interface preservation, monotone cost, validity. |
| P | `step_preserves`, `steps_preserve` (E6.e) | Finite sequences of edits and reorganizations preserve the original 4-lane table. |
| C | `sparseCheck_sound`, `sparseCheck_optimal`, `sparseCheck_complete` | A finite entry-list check implies the hypotheses of P6.1′: exact costs and completeness below `T`, with no address-indexed table. |
| K | `edi06_n4_checked`, `edi06_n4_leaves`, `edi06_n4_optimal`, `edi06_n4_complete` (C6.a) | The persisted n = 4 sparse store (256 of 65,536 functions) is exact and complete below its level. |
| K | `edi06_n5_checked`, `edi06_n5_leaves`, `edi06_n5_optimal` (C6.a) | The same for n = 5 (256 of 2³² functions). |
| K | `edi06_modules_checked`, `edi06_modules_correct` (C6.b) | All 668 persisted modules either preserve the original 4-lane table with no larger live cost, or are faulted and untouched. |
| E | (gate level) | The sorted level sweep, `dag` registers and reorganization compiler match `reference06.py` on every run. They are not refined in Lean. |
| O | P6.2, P6.3, P6.4 | Sweep coverage, DAG-register refinement, and the minimal sketch (hitting set). |

## EDI06S structural / proof / observational geometry — `E06S_Struct.lean`, `E06S_Certificates.lean`
Implementation: `edi06s/` (see `edi06s/README.md`, `edi06s/LEAN_HANDOFF.md`).

| Status | Theorem | Statement |
|---|---|---|
| P | `rule_comm`, `rule_zero`, `rule_one_one`, `rule_one`, `rule_dneg`, `rule_comp`, `strash_congr` | The built-in rewrite rules are universal identities, and structural hashing on class ids is congruence. |
| P | `VarsIn.mono`, `eval_supp`, `support_sufficient` | Equivalence is decided by the assignments of the joint structural support (support-reduced exhaustive check). |
| R | `support_cut_unsound` | Dropping a support variable makes unequal functions look equal. |
| P | `sig_refutes`, `complete_sufficient` | One differing lane refutes. Complete coverage makes signature agreement exactly equivalence. |
| R | `sig_insufficient` | Agreement on any set of points that misses an assignment never certifies equivalence. |
| P | `fr_exact`, `sigDistinct_reduced`, `unique_candidate`, `addNew_preserves`, `addMember_preserves` | The functional-reduction invariant makes class ids exact. It is preserved by refuted-new classes and by equivalent members. |
| P | `refine_separates`, `refine_keeps`, `cex_fresh` | Counterexample refinement separates the pair, keeps earlier separations, and never duplicates an active point. |
| R | `count_complete_needs_distinct` | A full register with a duplicated point is not complete observation. Found by the EDI06S S2_p32 n = 4 audit failure, and now an enforced H_init precondition. |
| C | `nodeOK_sound`, `circOK_sound`, `all_of_chunks`, `allDistinct_sound` | Unpacking and reassembly of the per-node, per-circuit chunked checks. |
| K | `edi06s_n4_semantics`, `_classes`, `_reduced`, `_circuits` (C6S) | The persisted n = 4 S2+retain node table (355 nodes): claimed tables are the NAND semantics of the stored child pointers; the table is class-consistent and functionally reduced; all 208 circuits compute their class's function (truth-table semantics). |
| K | `edi06s_n6_semantics`, `_classes`, `_reduced`, `_circuits` (C6S) | The same at n = 6 (572 nodes). |
| K | `edi06s_n4_corrupt_rejected`, `edi06s_n6_corrupt_rejected` | Negative control: a node with a redirected class pointer fails the check. |
| E | (gate level) | Ingestion, support registers, cone-local checks and extraction match `reference06s.py` on every run (n = 4–10). |
| O | P6S.1–P6S.5 | Pigeonhole coverage, datapath refinement, cone-local check, extraction, and the `opN` table ↔ `Expr` bridge. |

## EDI07 endogenous proof construction — `E07_Lemma.lean`, `E07_Certificates.lean`
Implementation: `edi07/` (see `edi07/README.md`, `edi07/LEAN_HANDOFF.md`).

| Status | Theorem | Statement |
|---|---|---|
| R | `instance_not_general` | A verified instance (`NAND(x, NAND(x, x)) ≡ 1`) does not license its cut abstraction. Learning must re-certify the abstraction; the `gen_cut` control that skips this is unsound at every `n`. |
| P | `general_gives_instance`, `subst_subst`, `deepen_sound` | A certified rule re-proves its instance; deepening the cut is sound. |
| P | `rule_apply_sound`, `rule_resolves_candidate` | Applying a universal rule by matching on exact class ids proves the merge without observation. |
| P | `MemOK`, `store_preserves`, `migrate_preserves`, `corrupt_breaks` | The lemma-memory invariant is preserved by certified stores and by migration to any `n`, and is broken by a corrupted rule. |
| C | `lemmaOK_universal`, `lemmas_universal` | Unpacking: `lemmaOK` plus `table_identity_subst` gives universality under every substitution. |
| K | `edi07_n6_checked`, `_universal`; `edi07_n8_*`; `edi07_n10_*` (C7) | Every rule in the persisted lemma memories (64, 64 and 62 rules) is a universal identity. |
| K | `edi07_corrupt_rejected` | Negative control: the memory with one redirected RHS root fails. |
| E | (gate level) | Learning and rule use leave 0 pair errors and 0 unsound pairs in every sound configuration (n = 6, 8, 10, two phases); the migrated corrupted memory is used unchecked and causes unsound merges (`controls`). |
| O | P7.1–P7.4 | Matcher refinement, constants in patterns, endogenous migration check, and any cost theorem. |

## EDI08 developmental judgment and consequential knowledge — `E08_Local.lean`, `E08_Certificates.lean`
Implementation: `edi08/` (see `edi08/README.md`, `edi08/LEAN_HANDOFF.md`).

| Status | Theorem | Statement |
|---|---|---|
| P | `masked_complete`, `new_class_sound`, `magree_total_iff`, `sigok_update`, `sigok_nand` | Partial signatures never lose a true equivalent; completing the compared signatures reproduces the eager decision; memo write-back and NAND propagation preserve validity soundness. |
| P | `local_refine_separates` | Writing the counterexample lane only for the refuted pair's cone separates the pair permanently: dependency-local refinement suffices for progress. |
| R | `ineq_not_stable` | Inequality is not substitution-stable. |
| P | `cond_ineq_subst`, `dependency_certificate`, `dependency_ineq` | Preconditions under which a distinction transfers; dependency gives inequivalence with an explicit separating assignment. |
| P | `admitOK_universal`, `admit_sound`, `admit_reuse`, `lazy_sound`, `admit_rejects_example` | Receiver-side admission closes the EDI07 migration trust boundary (P7.3). |
| P / R | `readT_append`, `analysis_append_stable`; `overwrite_breaks` | Failure certificates keyed by immutable ids stay valid under appends, not under overwrites. |
| P | `equality_lemmas_cannot_refute`, `ceiling`, `never_pays` | Equality lemmas replace only equal checks; a fixed repertoire with overhead ≥ replaceable work never pays. |
| P | `const_subst_fixed`, `const_rule_universal` | Constant-aware patterns (P7.2). |
| P / R | `rule_reclaim_preserves`; `reclaim_referenced_breaks` | Reclaiming only unreferenced rules preserves justifications. |
| P | `attempt_pays_iff`, `log_compare_sound` | Attempt threshold; log-domain comparator sound at margin ≥ 2 (the machine uses margin 0: hypothesis not met). |
| K | `edi08_admit_n{6,8}_{intact,semantic,structural,multi}`, `_multi_rejects` (C8.1) | The receiver's admission verdict equals the kernel's `lemmaOK` verdict for every offered rule, in both directions; the corrupted memories contain rejected rules. |
| K | `edi08_const_n{6,8}_checked`, `_universal`, `edi08_const_n6_nonvacuous` (C8.2) | Constant-pattern memories are universal identities and contain constants. |
| E | (gate level) | 0 pair errors / 0 unsound pairs in every run; exact lazy mode decides identically to eager in every run; `trusted` admission of a corrupted memory is unsound. |
| O | P8.1–P8.5 | Matcher refinement, cost semantics, exact-mode completion order, reuse up to renaming, resource-bounded accessibility. |

## Explicitly not claimed
- No universal compression claim: O10 proves that most functions are incompressible.
- No unrestricted termination claim: every termination theorem has a finite ranking under stated hypotheses.
- No autonomous recursive self-improvement: excluded from the assignment. EDI04 edits synthetic predicates only.
- No claim about any learned estimator (O9 is open).
- The `K` certificates are facts about the recorded runs only.
- EDI07 does not show that lemma memory reduces computational cost: it reduces the number of exhaustive checks but increased activations in every learning configuration at n = 6, 8, 10 and in every transfer arm (`edi07/README.md`).
- EDI08 does not show that equality lemmas reduce cost under any tested judgment policy (programmed, trained, hybrid, with or without acquisition judgment); its measured saving comes from dependency-local refinement at n ≥ 8 (`edi08/README.md`).
- EDI08's `trained` judgment is counting on the machine's own outcomes, not a learned estimator with error bounds.
