# EDI05 → Claude / Lean 4 mathematical handoff

This document lists the verified theorems that bear on each EDI05 mechanism, whether their
hypotheses hold in the implementation, where the model and the code diverge, and what is
still to be proved. Formal verification of a model is **not** taken to establish the
correctness of the NumPy implementation. Where the two are connected, the connection is
either a kernel certificate about the *persisted state* or an experimental check, and it
is labelled as such.

## 1. Theorems applied, and whether their hypotheses hold

| EDI05 mechanism | Theorem(s) | Hypotheses | Status in EDI05 |
|---|---|---|---|
| NAND cell (persistent weights −1,−1,2) | `neuron_realizes_nand` | Strict threshold | Holds. Weights are read from state, and the gate library equals the original (E0). |
| Gate library | `xor_four_nand`, `mux_nand`, `lessAux_correct` | MSB-first equal widths | Holds by construction. Outputs and activation counts equal the originals (E0). |
| Associative store transaction | O4 `bank_rejected`, `bank_frame`, `bank_step_cases`, `bank_uniq_preserved` | Unique valid keys; `first` = `firstFree` | The uniqueness invariant held throughout (`check_store`). `first` is still only empirical at gate level. |
| Construction certificate | O6 `bellman_exact` | κ = 1 ≥ 1; closure under all stored pairs; witness pointers; costs < B | Closure follows from a no-write round over the occupied prefix, because occupancy is constant during such a round. The witness invariant is checked independently. **Kernel certificate C5.a** covers the persisted n = 3 store. |
| Overflow blocking | O6 `overflow_absent`, `wraparound_unsound` | The carry blocks the write | Experimentally, all blocked runs give exactly the truncated optimum. The wrap negative controls corrupt it. |
| No-change halting | O8 `nowrite_closure`, `edi03_nochange_round_optimal` | The round covers all stored pairs | The pair sweep covers the occupied prefix. The O8 model is address-indexed, which is a gap (§2). |
| Stable references | O7 `stable_reference` | Strictly cost-decreasing children | Slots never move. A replacement keeps its slot. Children always have strictly lower cost (`check_store`). |
| Editing | **E5.a `editL_transaction`**, **E5.b `editL_two_step`**, **E5.c `editL_cost_mono`** | Valid module (E5.e) | **Kernel certificate C5.b**: every module in the persisted program memory is in exactly the state that `editL` prescribes. |
| Certificate scope | O11 `local_certificate_global` | Full 4-lane table | Holds. `eq` covers all 4 lanes. |
| Forward references | **E5.e `forward_reference_refused`**, O12 `forward_reference_reads_zero` | — | The load circuit rejects them (adversarial set). |
| Proxy counterexample | **E5.d `address_proxy_counterexample_fixed`** | — | Holds in Lean and in the machine (adversarial module). |
| Noninterference | O17 `noninterference`, `trace_equiv_implies_independent` | The transition ignores the host decision channel | `tick` has no host-decision argument. Trace controls are in HOST_CHANNELS.md. |
| Sparse capacity | **P5.4 `sparse_exact_iff`, `sparse_sound`** (new) | Closed relative to the store; witness-sound | **Negative result**, explained exactly by P5.4. See §3. |

## 2. Gaps between the models and the implementation

1. **Slot-indexed store vs address-indexed model.**
   - O7/O8 model the dense EDI03 memory (address = truth table). EDI05 stores
     `(key, cost, child slots)` in an associative bank.
   - Certificate C5.a bridges this only for the persisted state, through the trusted
     re-indexing in `scripts/gen_edi05_certificates.py`.
   - **New obligation P5.1:** a refinement theorem showing that, under unique keys, a
     slot-indexed store with a slot-pointer witness invariant induces an address-indexed
     table satisfying `Closed`/`WitnessSound` whenever a full pair round writes nothing.
2. **Pair-sweep scheduling.**
   - The `(i, j)` registers skip to the next row when slot `j+1` is invalid. The proof
     that a no-change round visits every pair of valid slots relies on valid slots forming
     a prefix. That follows from `first` (lowest free slot) and the absence of deletion.
   - **New obligation P5.2:** formalize the prefix invariant and the sweep coverage.
3. **Gate-level `first`, popcount and live-cone reachability.**
   - These are tested (E0, and 488 modules against `reference.py`), not proved.
   - **New obligation P5.3:** a gate-level refinement of the backward reachability sweep
     to `live`/`liveSize`.
4. **Tie-breaking.** `editL` uses the O8 left-to-right argmin. The machine uses the pairwise
   tournament. O8 `tournament_eq_argmin` connects them for `pick`. That connection carries
   over, because the EDI05 tournament keeps the left entry on ties.
5. **Lookup embedding.** A 2-input module function is embedded into the n-input store by
   repeating lanes. Treating x₂ as unused is justified by O15 substitution, but not proved
   for this exact wiring.

## 3. New findings for Lean

- **Sparse stores do not inherit Bellman exactness (counterexample, experimental).**
  - With capacity 128 < 256 and first-come admission, the closed store is sound: pointers
    are valid and reconstructions denote their keys. But one stored cost exceeds the
    optimum by 1, because no optimal witness pair is fully stored.
  - At capacity 64, every stored cost happened to be exact.
  - **P5.4 (now proved: `lean/EDI/E05_Sparse.lean`).** `sparse_exact_iff` covers a store
    that is closed relative to itself (`ClosedRel`: pairs of stored entries whose result
    is stored) and witness-sound, with κ ≥ 1. For such a store, a stored cost equals the
    true optimum iff some optimal tree has *all* its intermediate semantics stored.
    `sparse_sound`: even when inexact, every stored cost is attained by a real tree. So
    sparsity can make costs pessimistic, never falsely optimistic.
  - **Corollary for EDI06:** an admission/eviction policy must keep the optimal witnesses
    of stored entries downward closed. First-come admission does not.
- **Tree optimum vs live DAG cost.** The editor's live cost (a DAG measure) and the store's
  tree optimum are compared per module in `results/main.json` (`dag_live_below_tree_opt`,
  `dag_live_above_tree_opt`). Modules whose live cost exceeds the tree optimum are
  candidates for constructive reorganization (O14). That is not done in EDI05.

## 4. Build

```bash
cd research/cie_edi/lean
lake build                     # includes EDI/E05_LiveEdit.lean
python3 -I scripts/gen_edi05_certificates.py ../edi05/results/edi05_state.npz
lake build EDI05Cert           # kernel-checks C5.a (256×256 store) and C5.b (all 488 modules); 10 min 21 s here
lake env lean EDI/Audit.lean   # axioms of every default-build theorem, incl. E5 and P5.4
lake env lean EDI/Audit05.lean # axioms of the C5 theorems (logs/axioms05.txt): standard only
```
