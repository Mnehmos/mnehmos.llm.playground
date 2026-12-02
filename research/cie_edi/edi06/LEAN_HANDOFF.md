# EDI06 → Claude / Lean 4 mathematical handoff

This document follows the EDI05 handoff (`../edi05/LEAN_HANDOFF.md`). Formal results concern
models. Where they touch the implementation, they do so through kernel certificates about
**persisted states** or through experiments, and are labelled that way. They do not prove
the NumPy machine correct.

## 1. New theorems (default build, `lean/EDI/E06_*.lean`)

| File | Theorem | Statement | Status |
|---|---|---|---|
| `E06_Layered` | `downward_closed_exact` (P6.1) | A witness-sound store that is closed relative to itself, holds the leaves, and is downward closed in the optimum stores every entry at exactly its optimum. | Proved |
| `E06_Layered` | `allIn_of_cheap` | Trees cheaper than the closure bound have all their intermediates stored. | Proved |
| `E06_Layered` | `lowClosed_tree`, `layered_optimal` (P6.1′), `layered_complete` | Closure below a level `T`, plus costs ≤ `T`, gives optimality of every stored cost and completeness below `T`. The certificate never mentions absent functions. | Proved |
| `E06_Sketch` | `sketch_complete`, `sketch_distinct_sound` | Sketch disagreement soundly authorizes "different". Equal values always sketch-match. | Proved |
| `E06_Sketch` | `sketch_collision` | Sketch agreement does not authorize "equal". | Refutation (counterexample) |
| `E06_Sketch` | `certified_match_exact` | Sketch match plus a full certificate is equivalent to full equality. | Proved |
| `E06_Sketch` | `collision_lane`, `expand_separates`, `expand_keeps` | A collision exposes an unmasked separating lane. Adding it separates the pair permanently. | Proved |
| `E06_Sketch` | `full_space_needs_all_lanes` | A mask sufficient for the whole function space selects every lane. Universal exact compression is impossible. | Proved |
| `E06_Reorg` | `reorg_cases`, `reorg_preserves`, `reorg_cost`, `reorg_valid` (E6.a–d) | Reorganization semantics: the untrusted candidate is committed only if valid, certified and strictly cheaper. The interface is preserved, and cost and validity are monotone. | Proved |
| `E06_Reorg` | `step_preserves`, `steps_preserve` (E6.e) | Any finite sequence of `editL` edits and reorganizations preserves the original 4-lane table. | Proved |
| `E06_SparseCert` | `sparseCheck_sound`, `sparseCheck_optimal`, `sparseCheck_complete` | A finite entry-list check implies the P6.1′ hypotheses. Hence stored costs are exact and the store is complete below `T`, with no address-indexed table. | Proved |

## 2. Kernel certificates (`lake build EDI06Cert`, `lean/EDI/E06_Certificates.lean`)
- **C6.a, n = 4:**
  - `edi06_n4_checked` covers the persisted 256-entry store out of 65,536 functions.
  - `edi06_n4_leaves` fixes the leaves.
  - `edi06_n4_optimal` and `edi06_n4_complete` follow: every stored cost is the exact
    minimum, and every function cheaper than the completed level is stored.
- **C6.a, n = 5:** `edi06_n5_checked`, `edi06_n5_leaves`, `edi06_n5_optimal`. The store
  holds 256 entries out of 2³² functions.
- **C6.b:** `edi06_modules_checked` and `edi06_modules_correct`. Every module in the
  persisted program memory:
  - was faulted and left untouched; or
  - is valid, computes its original program's 4-lane table, and has a live cone no larger
    than the original's.

## 3. Hypotheses vs implementation

| Mechanism | Theorem | Hypothesis | Holds in EDI06? |
|---|---|---|---|
| Layered admission | P6.1 / P6.1′ | Closure below the completed level; costs ≤ that level; witness soundness; unique keys | Kernel-checked for the persisted n = 4 and n = 5 stores (C6.a). Checked experimentally for every run (`store_audit`, downward closure against the whole-space reference). |
| Sorted sweep coverage | — | Slots are sorted by cost, so the row and column ranges reaching `lvl` are contiguous | Follows from layered admission (append-only, in level order). **Not formalized (P6.2 open).** The evidence is experimental: the stores equal the reference at n = 1–3, and the n = 4 and n = 5 stores are exact. |
| Sketch matching | `certified_match_exact` | The certificate compares all lanes | Holds by construction (`_assoc`). The sketch ablation gives identical stores and traces. |
| Mask expansion | `collision_lane`, `expand_separates` | A collision means sketch-equal but certificate-different | Holds by construction. The final masks separate every stored pair. |
| Witness DAG | — | `reach` rows are unions of the children's rows | Experimental: `dag_register_correct` against the reference on every stored slot. **P6.3 open:** a refinement from the gate sweep to `Tree` sharing. |
| Reorganization | E6.a–e | Commit only if valid, certified and cheaper | The circuit checks all three. C6.b certifies the persisted outcome. The negative control shows the certificate is load-bearing. |

## 4. Gaps and new obligations
1. **P6.2, sweep coverage.** If slots are sorted by cost, the level-`L` sweep (level start,
   `jstart`, row end, level end) visits every pair `(i ≤ j)` with `c_i + c_j + 1 = L`.
   This needs a slot-indexed model of the sweep registers.
2. **P6.3, DAG register refinement.** `dag[s]` equals the number of distinct internal
   subterms in the witness tree of `s`. It is at most `cost[s]`.
3. **P6.4, sketch size.** The final mask is not minimal. At n = 4 it uses 13 lanes against
   a ⌈log₂ 256⌉ = 8 lower bound. A minimal separating mask is a hitting-set problem (O13,
   NP-hard). The machine uses a greedy first-separating-lane rule.
4. **Tree vs circuit optimality.** `dag ≤ cost` bounds circuit size from above for the
   chosen witnesses. It is **not** the minimum circuit. Exact circuit minimization was not
   attempted.

## 5. Build
```bash
cd research/cie_edi/lean
lake build                      # default library incl. E06_Layered/Sketch/Reorg/SparseCert
python3 -I scripts/gen_edi06_certificates.py ../edi06/results/edi06_n4_store.npz \
    ../edi06/results/edi06_n5_store.npz ../edi06/results/edi06_state.npz
lake build EDI06Cert            # kernel-checks C6.a (n = 4, n = 5) and C6.b
lake env lean EDI/Audit06.lean  # axioms of the C6 theorems
```
