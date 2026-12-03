# EDI06S → Claude / Lean 4 mathematical handoff

This document follows `../edi06/LEAN_HANDOFF.md`. Formal results concern **models**. Where
they touch the implementation, they do so through:
- a kernel certificate about a **persisted state** (C6S); or
- experiments against the independent reference (`reference06s.py`).

They are labelled that way. **No theorem here proves the NumPy machine correct.**

## 1. Theorems (default build, `lean/EDI/E06S_Struct.lean`; axioms in `lean/logs/axioms06s.txt`)

| § | Theorem | Statement | Status |
|---|---|---|---|
| A | `rule_comm`, `rule_zero`, `rule_one_one`, `rule_one`, `rule_dneg`, `rule_comp` | The built-in rewrite rules are equivalences of `Expr` (universal over assignments). | Proved |
| A | `strash_congr` | Equivalent children give equivalent NAND nodes. Structural hashing on class ids is sound. | Proved |
| B | `VarsIn`, `VarsIn.mono`, `eval_supp` | Evaluation depends only on the variables in the support. | Proved |
| B | `support_sufficient` | Two expressions whose variables lie in `S` are equivalent iff they agree on every assignment restricted to `S`. This is the support-reduced exhaustive check. | Proved |
| B | `support_cut_unsound` | Dropping a support variable can make unequal functions look equal. | Refutation (counterexample) |
| C | `sig_refutes` | A differing signature lane proves non-equivalence. | Proved |
| C | `sig_insufficient` | If the points miss an assignment `q`, then `0` and `minterm q` agree on every point but are not equivalent. Bare signature agreement never authorizes a merge. | Proved (counterexample family) |
| C | `complete_sufficient` | Points covering every assignment on `n` variables make signature agreement equal to equivalence. | Proved |
| D | `FR`, `fr_exact` | Functional reduction (representatives pairwise inequivalent, members equivalent to their class) makes class-id equality exactly function equality. | Proved |
| D | `sigDistinct_reduced`, `unique_candidate` | Signature-distinct representatives are functionally reduced, and the signature candidate is unique. | Proved |
| D | `addNew_preserves`, `addMember_preserves` | Adding a refuted-new class, or an equivalent member, preserves `FR`. | Proved |
| D | `refine_separates`, `refine_keeps` | A counterexample point separates the refuted pair, and earlier separations survive. | Proved |
| E | `count_complete_needs_distinct` | A register of `2^n` lanes holding a duplicated point is full by count but does not certify equivalence. | Refutation, found by the S2_p32 n = 4 anomaly |
| E | `cex_fresh` | A counterexample to signature agreement differs from every active point on the first `n` variables. | Proved |

## 2. Kernel certificate C6S (`lake build EDI06SCert`)

Files: `lean/EDI/E06S_CertCore.lean` (definitions, generic lemmas), `E06SCertData.lean`
and `E06SCertChunks.lean` (generated), `E06S_Certificates.lean` (statements).

- **Input.** `run.py persist` re-runs S2+retain on the n = 4 and n = 6 workloads and saves
  `results/edi06s_n{4,6}_retain.npz` and `results/workload_n{4,6}.json`. Their audits
  equal the geometry runs' (`results/persist.json`).
- **Generator.** `scripts/gen_edi06s_certificates.py` re-indexes them. It exports child
  pointers, class pointers and flags, plus each node's truth table as an **untrusted
  claim**.
- **`nodeOK`** checks each claim locally:
  - a leaf's claim is its definition (`leafTbl`);
  - an internal node has canonical, earlier, valid children, and its claim is `opN` of
    its children's claims;
  - the node's table equals its class representative's;
  - the class id names a self-representative.

  Because children are earlier, the claims are thereby the NAND semantics of the stored
  pointers.
- **`circOK`** recomputes each ingested circuit's table from its gates and compares it
  with its class.
- **Theorems** (n = 4 and n = 6):
  - `edi06s_n*_semantics`, `_classes`;
  - `_reduced` (representatives pairwise distinct);
  - `_circuits` (all 208 circuits);
  - `e6sN*_ids_increasing`.
- **Negative control.** `edi06s_n{4,6}_corrupt_rejected`: a stored node whose class
  pointer is redirected fails `nodeOK`.
- **Engineering record.**
  - Recomputing the whole table chain in one kernel `decide` exhausted 16 GB: the shared
    table was re-evaluated at every lookup.
  - A single whole-table local check peaked at 9.6 GB for n = 4.
  - The check is now one `decide +kernel` per chunk of 32 nodes or 16 circuits,
    reassembled by `all_of_chunks`: 197 s, peak 10.4 GB
    (`lean/logs/edi06scert_build.txt`).
  - Axioms are `propext` and `Quot.sound` only (`lean/logs/axioms06scert.txt`).
- **Scope.**
  - Truth-table semantics with `opN`, as in C6.a.
  - The bridge to `Expr.eval` is open (P6S.5).
  - It certifies these two persisted states only.

## 3. Hypotheses vs implementation

| Mechanism | Theorem | Hypothesis | Holds in EDI06S? |
|---|---|---|---|
| Built-in rules | `rule_*` | The rule datapath fires only on the stated patterns | X: every node's function equals its class function (`member_function_equals_class`) in every sound run. K: C6S on two persisted states. |
| Structural hashing | `strash_congr` | Children are class ids, and classes are exact | Follows from FR. X as above. |
| Candidate uniqueness | `unique_candidate` | Representatives are signature-distinct over the active points | X `duplicate_function_representatives = 0` in every complete configuration. K `_reduced`. |
| Support-reduced check | `support_sufficient` | The support register over-approximates the variables of the cone | X `support_register_correct` = every node (structural support against the reference). Check verdicts are 100% correct (`check_audit`). |
| Complete observation | `complete_sufficient` + pigeonhole | All `2^n` lanes active **and the points pairwise distinct** | **Violated in the first S2_p32 n = 4 run** (duplicate seeded point; `count_complete_needs_distinct`). Fixed by the H_init precondition, with freshness of refinement points by `cex_fresh`. X `active_points_distinct` in every final state. |
| Merge / new class | `addNew_preserves`, `addMember_preserves` | Merges only after rule, strash, check or complete observation; new classes only after refutation | By construction of the ingestion path. X audit; K C6S. |
| Refinement | `refine_separates`, `refine_keeps` | The counterexample separates the pair | X `cex_separates` = `check_refuted` in every run. |
| `c_best` extraction | — | The cone size is measured by backward marking | X `best_member_minimal_cone` = every class. Not formalized. |

## 4. Open obligations
1. **P6S.1, pigeonhole.** A list of `2^n` pairwise-distinct assignments on `n` variables
   covers every assignment. This is needed to turn `all(pact)` plus distinctness into the
   hypothesis of `complete_sufficient`. It needs finite cardinality reasoning; the project
   uses core Lean without Mathlib.
2. **P6S.2, datapath refinement.** A slot-indexed model of the ingestion stages (CAM,
   signature lanes, cone-local scratch, support ranks) refines the abstract
   `NTab`/`addNew`/`addMember` model.
3. **P6S.3, cone-local check.** Translating child pointers into scratch rows by
   associative match preserves evaluation.
4. **P6S.4, extraction.** `c_best` is the minimum-cone member. Note that tree-optimal and
   circuit-optimal members differ in some classes (measured), so no single "best" exists.
5. **P6S.5, table bridge.** `opN` tables built from `leafTbl` equal the `tt` of the
   corresponding `Expr` (this would lift C6S to `Equiv`).

## 5. Build
```bash
cd research/cie_edi/lean
lake build                                       # default library incl. E06S_Struct
lake env lean EDI/Audit06S.lean                  # axioms (propext, Quot.sound only)
python3 -I scripts/gen_edi06s_certificates.py \
  ../edi06s/results/edi06s_n4_retain.npz ../edi06s/results/workload_n4.json \
  ../edi06s/results/edi06s_n6_retain.npz ../edi06s/results/workload_n6.json
lake build EDI06SCert                            # C6S (n = 4, n = 6) and the corrupted-node controls
lake env lean EDI/Audit06SCert.lean              # axioms of C6S
```
