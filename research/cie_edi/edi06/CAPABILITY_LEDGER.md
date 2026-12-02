# EDI06 capability ledger

The origin and evidence labels are those of `../edi05/CAPABILITY_LEDGER.md`.
- **Origin:** programmed, trained (EDI06 has none), or discovered.
- **Evidence:** T = Lean theorem, K = kernel certificate on persisted state,
  X = experiment against an independent reference, R = regression.

All EDI05 capabilities are retained in the same machine. The EDI02 and EDI03 regressions
are re-run (R). The 488 EDI05 modules are carried over and re-certified (K C6.b).

## New or changed capabilities

| Capability | Mechanism | Origin | Evidence |
|---|---|---|---|
| Exact sparse semantic store | Cost-layered admission (`lvl` register); slots appended in cost order | programmed policy; discovered content | T P6.1, P6.1′; K C6.a (n = 4: 256/65,536 functions; n = 5: 256/2³²); X exact and downward closed at n = 4 (cap 128, 256) and n = 5 |
| Construction without exhaustive pair rounds | Level-restricted sorted sweep: level start, `jstart`, row end, level end | programmed | X n = 3 store equals the closure in 32,925 transitions (EDI05: 193,221) |
| Compressed matching with certified conclusions | Sketch over masked lanes; full-lane certificate per sketch match | programmed | T `certified_match_exact`, `sketch_collision`; X identical stores and traces with and without the sketch |
| Adaptive representational expansion | On a collision, the first separating unmasked lane joins the mask | programmed rule; discovered lanes | T `collision_lane`, `expand_separates`; X masks separate every stored pair |
| No universal compression | The mask reaches every lane whenever the whole function space is stored (n = 2, 3) | — | T `full_space_needs_all_lanes`; X |
| Shared intermediate structures | `reach` and `dag` registers maintained at write time | programmed mechanism; discovered sharing | X `dag_register_correct` on every slot; `dag ≤ cost` |
| Reuse instead of reconstruction | Reorganization recompiles a module from the stored witness circuit, under a certificate | programmed mechanism; discovered reuse opportunities | T E6.a–e; K C6.b; X decisions equal the reference; negative control |
| Persistence across checkpoints | EDI05 program memory migrated through H_init; EDI06 state saved and restored | — | X identical hash; post-restore modules correct |

## Remaining external dependencies
1. **Task supply (H_env):** unchanged.
2. **Admission order is programmed.** Layered admission is a fixed policy, chosen because
   P6.1 proves it exact. The machine does not discover that policy.
3. **Lane choice:** the greedy first separating lane, which is not minimal (P6.4).
4. **Rule extraction:** EDI01's `transfer.py` is still not internalized (EDI07).
5. **Judgment:** the scheduler is a fixed priority rule (EDI08).
6. **Independent verification** stays external: `reference.py`, `reference06.py`, Lean.

## Negative results and limitations
- **Sketch compression is weak at these sizes.**
  - Masks end at 13/16 lanes (n = 4) and 27/32 (n = 5). The lower bound is 8.
  - The match-energy saving is therefore small. At n = 2 and n = 3 the mask must cover
    every lane, and the certificate adds cost (see `results/sketch.json`).
- **Tree cost vs shared circuits.**
  - At low cost (≤ 4) the stored witnesses share nothing.
  - Sharing (`cost − dag > 0`) appears only at higher cost, at n = 3.
  - `dag` is an upper bound for the chosen witnesses, not the minimum circuit.
- **Reorganization depends on embedding.** It applies only when the stored witness uses
  the module's available leaves (x₀, x₁, 0, 1) and fits in K = 8 gates.
- **Capacity reclamation is not implemented.** Layered admission makes the most recent
  (highest-cost) entries the natural candidates for eviction, but EDI06 never evicts.
- **NumPy simulation**, as in EDI05.
