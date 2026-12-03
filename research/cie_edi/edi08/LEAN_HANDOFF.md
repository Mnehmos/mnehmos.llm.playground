# EDI08 → Claude / Lean 4 mathematical handoff

This follows `../edi07/LEAN_HANDOFF.md`. Formal results concern **models**. They touch the
implementation only through:
- the kernel certificate C8 about **persisted exports** (admission verdicts, constant-pattern
  rule memories); or
- experiments against the independent reference (`../edi06s/reference06s.py`, `audit08`,
  `run._rule_tt08`, the certificate generator's independent well-formedness check).

**No theorem here proves the NumPy machine correct.** Exact-mode decision equality with the
eager machine is an *experimental* result (outcome traces equal in every run), explained by
`magree_total_iff`, not proved of the code.

## 1. Model theorems (default build; `lean/EDI/E08_Local.lean`)
Axioms: `logs/axioms08.txt` — 27 theorems, all among `propext`, `Classical.choice`,
`Quot.sound`; no `sorryAx`. Core Lean 4 only (v4.24.0, no Mathlib).

| § | Theorem | Statement | Role in EDI08 | Status |
|---|---|---|---|---|
| A | `masked_complete` | Validity-sound partial signatures of equivalent expressions agree wherever both are valid | A true equivalent is always a masked candidate: lazy lanes never lose a merge | Proved |
| A | `new_class_sound` | No masked candidate ⇒ inequivalent to every representative | Functional reduction survives lazy lanes | Proved |
| A | `magree_total_iff` | On total signatures, masked agreement = equality | **Exact mode = eager mode**: completing the pending node and the candidate reproduces the eager candidate test | Proved |
| A | `sigok_update`, `sigok_nand` | Writing a true value, and NAND of valid children, preserve validity soundness | Memo write-back (`_lane_eval`) and lane propagation | Proved |
| A | `local_refine_separates` | Writing lane `m` only for the refuted pair (their counterexample values) makes them non-candidates on `m+1` lanes | **Dependency-local refinement suffices for progress**: no other node's lane is needed | Proved |
| B | `ineq_not_stable` | `x₀ ≢ x₁` but `x₀[σ] ≡ x₁[σ]` for σ = (all ↦ x₀) | Inequality is not substitution-stable: a reusable distinction needs preconditions | Counterexample |
| B | `cond_ineq_subst` | A distinguishing assignment survives σ if some ρ realizes it through σ | The precondition a reusable distinction certificate must carry | Proved |
| B | `dependency_certificate`, `dependency_ineq` | `e` depends on `xᵢ`, `xᵢ ∉ supp f` ⇒ `e ≢ f`, with an explicit separating assignment | A distinction certificate that needs no exhaustive check | Proved |
| C | `admitOK_universal`, `admit_sound` | Every rule passing the receiver's test is a universal identity, whatever was offered | Closes the EDI07 trust boundary: no external `MemOK` | Proved |
| C | `admit_reuse` | A rule identical to a certified one needs no new check | Incremental admission | Proved |
| C | `lazy_sound` | If only certified rules may justify merges, every applied rule is universal | Lazy admission | Proved |
| C | `admit_rejects_example` | An RHS-redirected identity fails `admitOK` | Illustration (decide) | Proved |
| D | `readT_append`, `analysis_append_stable` | Analyses reading only ids `< |T|` are unchanged by appends | Failure certificates keyed by immutable node ids stay valid (negative cache) | Proved |
| D | `overwrite_breaks` | Overwriting a row changes the read | Why the cache would be unsound under reclamation of nodes | Counterexample |
| E | `equality_lemmas_cannot_refute` | A sound equality memory resolving `e` to `c` gives `e ≡ c`: it never refutes | Lemmas replace only *equal* checks; refinement after refutation is out of their reach | Proved |
| E | `ceiling`, `never_pays` | Additive cost model: removing at most `R` with overhead `O ≥ R` never pays | Economic ceiling of a fixed repertoire | Proved |
| F | `const_subst_fixed`, `const_rule_universal` | Constants are fixed by substitution; `NAND(x, NAND(x,x)) ≡ 1` is universal with a pattern constant | P7.2 constant-aware abstraction | Proved |
| G | `rule_reclaim_preserves` | Clearing a slot no justification references keeps every justification's rule present | Reclamation preserves justification dependencies | Proved |
| G | `reclaim_referenced_breaks` | Clearing a referenced slot breaks a justification | Why referenced rules are never victims | Proved |
| H | `attempt_pays_iff` | Over `N` decisions with `h` hits: attempting is cheaper iff `N·a < h·c` | Admission threshold for a judgment policy | Proved |
| H | `log_compare_sound` | With `2^m ≤ x < 2^(m+1)` brackets, a margin of 2 in exponent sums proves the product inequality | The machine's `msb`-based comparator never gives a false "attempt pays" at margin ≥ 2 | Proved |

## 2. Kernel certificate C8 (`lake build EDI08Cert`)
- **Files.** `lean/EDI/E08_Certificates.lean` (statements); `lean/EDI/E08CertData.lean`
  (generated, header records the SHA-256 of every input).
- **Generator.** `lean/scripts/gen_edi08_certificates.py`. It unfolds rule DAGs into `Expr`
  trees and independently re-checks that every *structurally quarantined* record is ill
  formed and every exported record well formed (an assertion failure aborts generation).
- **C8.1 admission agreement** (`edi08_admit_n{6,8}_{intact,semantic,structural,multi}`):
  for every rule offered to a receiver in `run.py admit` (mode `full`), the receiver's
  verdict (accept-and-certify vs quarantine) equals the kernel's `lemmaOK` verdict, in both
  directions. `edi08_admit_n{6,8}_multi_rejects`: the corrupted memories really contain
  rejected rules (non-vacuous). `admitted_universal`: admitted ⇒ universal identity.
- **C8.2 constant-pattern memories** (`edi08_const_n{6,8}_checked/_universal`): every rule
  learned with `const_pat` is a universal identity; `edi08_const_n6_nonvacuous`: at least
  one contains a constant.
- **Negative check of the checker.** A deliberately false statement
  (`edi08AdmitN6Multi.all (·.1)`, "everything was accepted") is rejected by `decide`
  (verified during development; not part of the build).
- **Scope.** C8 certifies persisted verdicts and memories of particular runs. It does not
  certify the admission *circuit* (that is `admit_sound` in the model plus these
  agreements) nor the matcher (P7.1, open).

## 3. Hypotheses vs implementation

| Mechanism | Theorem | Hypothesis | Holds in EDI08? |
|---|---|---|---|
| Lazy lanes | `masked_complete`, `new_class_sound` | Every valid lane holds the true value (`SigOK`) | X `audit08`: representative signatures correct on every valid lane in every lazy run |
| Exact = eager | `magree_total_iff` | Pending node and candidate completed before comparison | X outcome traces equal (S2/S2_exact, S2_retain/…_exact, L/L_exact) in every run |
| Local refinement | `local_refine_separates`, `sigok_update` | Values written are the counterexample values of the refuted pair's cone | By construction (scratch of the refuting check); X audit |
| Admission | `admit_sound` | Structural test implies `VarsLt`; semantic test is the full `2^k` table | X 0 errors / 0 unsound with corrupted memories; K C8.1 |
| Lazy admission | `lazy_sound` | `r_cert` set only by a passing `_formal_equal` | By construction; X 0 errors; one corrupted rule stays *resident uncertified* (never matched) |
| Negative cache | `analysis_append_stable` | Node table append-only (no node reclamation) | Holds: EDI08 reclaims **rules**, never nodes |
| Rule reclamation | `rule_reclaim_preserves` | Victim not in any `n_rule` of a `learned_rule` node | By construction (`_reclaim_victim` mask) |
| Constant patterns | `const_rule_universal`, `table_identity_subst` | Constants map to `CREF0/1` and are not substituted | X rules independently valid (`_rule_tt08`); K C8.2 |
| Judgment comparator | `log_compare_sound` | Margin ≥ 2 | **Not satisfied**: B4 and B5 compare at margin 0 (the `+2` in B4 is its 1/4 hit prior, not a margin). Their verdicts are heuristic estimates, not sound inequalities. |
| Ceiling | `ceiling`, `never_pays` | Additive costs | Approximation: trajectories change when a rule hits (different later merges) |

## 4. Open obligations
1. **P7.1 / P8.1 matcher refinement.** Still open (slot-level proof of `_match`).
2. **P8.2 cost semantics.** No theorem relates gate activations to the model; all economic
   claims are measurements.
3. **P8.3 exact-mode refinement proof.** `magree_total_iff` explains decision equality; a
   proof that the *code's* completion order reaches total signatures before every
   comparison is open (it is checked experimentally only).
4. **P8.4 incremental certificate reuse up to renaming.** `admit_reuse` is for identical
   records; reuse up to formal-variable renaming / commutativity is not implemented.
5. **P8.5 resource-bounded accessibility.** Not formalized: which rules remain reachable
   under a fixed index and capacity.

## 5. Build
```bash
cd research/cie_edi/lean
lake build                                     # default library incl. E08_Local (32 jobs)
lake env lean EDI/Audit08.lean                 # axioms of E08_Local  -> edi08/logs/axioms08.txt
python3 -I scripts/gen_edi08_certificates.py \
  Admit:N6Intact=../edi08/results/admit_offered_n6_intact.json ... \
  Rules:ConstN6=../edi08/results/rules_L_const_n6_s0.json Rules:ConstN8=../edi08/results/rules_L_const_n8_s0.json
lake build EDI08Cert                           # C8
lake env lean EDI/Audit08Cert.lean             # axioms of C8 -> edi08/logs/axioms08cert.txt
```
(The exact generator command line is in `edi08/logs/gen08_args.txt`; re-running it
reproduces `E08CertData.lean` byte for byte.)

**Build note.** A clean build (`rm -rf .lake/build; lake build`) found a name clash that
incremental builds had hidden: `EDI.reclaim_preserves` existed both in `O14_Reorganization`
(node reclamation, EDI-M01) and in `E08_Local` (rule reclamation), and the root `EDI.lean`
imports both. The EDI08 theorem is now `rule_reclaim_preserves`. After the rename the clean
default build succeeds (32 jobs) and `EDI08Cert` builds (11 jobs).
