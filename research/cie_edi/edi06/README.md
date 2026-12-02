# EDI06 — sparse compositional geometry (stacked on EDI05)

EDI06 is the **EDI05 machine, extended**, not a new prototype. The subclass `EDI06(EDI05)`
keeps:
- the same persistent cell (weights −1, −1, 2) and gate library;
- the same state fields, the same `tick(env)` and the same host channels.

The 488 EDI05 modules are migrated from the EDI05 checkpoint and re-certified. EDI06
changes four datapaths. Each change answers an EDI05 finding and is tied to a theorem.

| Change | Mechanism (gate level) | Motivation | Theorem |
|---|---|---|---|
| Cost-layered admission | The `lvl` register admits only candidates of cost `lvl`, so slots are appended in cost order. A level-restricted sorted sweep visits only the rows and column ranges that can reach `lvl`. | EDI05 first-come admission is sound but inexact in sparse stores (P5.4). | P6.1 `downward_closed_exact`; P6.1′ `layered_optimal`, `layered_complete` |
| Sketch-and-certify matching | Compare on the lanes of the `mask` register. Certify each sketch match on all lanes. On a collision, add the first separating lane. | Test whether a semantic store can avoid comparing full truth tables. | `certified_match_exact`, `sketch_collision`, `collision_lane`, `full_space_needs_all_lanes` |
| Shared witness circuits | `reach[w] = reach[a] ∨ reach[b] ∨ {w}`; `dag[w]` = number of internal slots in the row | Distinguish tree cost from shared-circuit cost | — (P6.3 open; checked experimentally) |
| Reorganization by reuse | Recompile a finished module from the store's witness circuit. Commit only if valid, 4-lane-certified and strictly cheaper. | EDI05: DAG live cost exceeded the tree optimum in 60 modules. | E6.a–e `reorg_*`, `steps_preserve` |

Architecture, state and decisions are documented in `edi06.py`, `HOST_CHANNELS.md` (which
adds one H_init migration and no host decisions), `CAPABILITY_LEDGER.md` and
`LEAN_HANDOFF.md`.

## Reproduce
```bash
cd research/cie_edi/edi06
python3 -I run.py regress    # EDI02 stream, EDI03 tables, EDI01 layers through EDI06      (~5 s)
python3 -I run.py controls   # noninterference, causal env, restore, certificate controls  (~10 s)
python3 -I run.py persist    # persisted n = 4 / n = 5 sparse stores (for Lean C6.a)       (~1.5 min)
python3 -I run.py main       # n = 3: migrate EDI05 modules, construct, reorganize, H3/H1b, persistence (~9 min)
python3 -I run.py sparse     # n = 4 (cap 256, 128), n = 5 layered; n = 4 first-come control (~13 min)
python3 -I run.py sketch     # sketch on/off at n = 3, 4, 5                                (~12 min)
python3 -I report.py         # results/summary.json + SHA256SUMS; must print ALL PASS
sha256sum -c SHA256SUMS
cd ../lean
python3 -I scripts/gen_edi06_certificates.py ../edi06/results/edi06_n4_store.npz \
    ../edi06/results/edi06_n5_store.npz ../edi06/results/edi06_state.npz
lake build EDI06Cert && lake env lean EDI/Audit06.lean   # C6.a, C6.b (~2.5 min)
```
`main` reads `../edi05/results/edi05_state.npz`. All randomness is seeded: H3 8008, H1b 8118,
post-restore 9009, controls 1234 and 4321.

## Results (`results/*.json`; `report.py`: 23/23 checks pass)

**Regression through the EDI06 datapaths**
- EDI02 stream: 1800 transactions, 0 mismatches. The final counts equal the recorded EDI02
  runs (n = 2, 3, 4).
- EDI03:
  - the n = 1 and n = 2 tables equal the recorded tables;
  - EDI01's n = 2 layers [4, 3, 3, 3, 1] are reproduced;
  - n = 2 construction takes 147 transitions and 1.69 M activations. EDI05 took 474 and
    5.0 M; EDI03 took 32 and 2.2 M.

**Construction, n = 3 (`main`)**
- 256 functions in 32,925 transitions. EDI05 took 193,221.
- Construct plus memory activations: 4.51 G, against 42.06 G for EDI05.
- The store equals the independent closure **and** the persisted EDI05 store (key → cost).
  There are 0 invariant violations.
- Every `dag` register equals the reference witness-DAG size, and `dag ≤ cost` always.
- Shared intermediates (`cost − dag = 1`) appear in 12 entries. The other 239 internal
  entries share nothing.

**Modules (668 = 488 migrated + 180 new; reorganization only after editing)**

| Family | Valid | Function preserved | Matches reference | Reorg commits (ref.) | Live: original → after edit → final |
|---|---|---|---|---|---|
| edi04 | 240 | 240 | 240 | 20 (20) | 1431 → 126 → 100 |
| H1 | 120 | 120 | 120 | 10 (10) | 253 → 91 → 74 |
| H2 | 120 | 120 | 120 | 29 (29) | 707 → 171 → 75 |
| adv | 5 (+3 faults, untouched) | 5 | 5 | 1 (1) | 16 → 10 → 9 |
| H3 (repeated reconstruction, new) | 120 | 120 | 120 | 23 (23) | 687 → 157 → 60 |
| H1b (new) | 60 | 60 | 60 | 17 (17) | 344 → 117 → 56 |

- After reorganization, **no** module's live cost exceeds the tree optimum of its
  function. In EDI05, 60 modules did.
- One adversarial module (XOR) stays *below* its tree optimum. Its shared DAG has 4 gates;
  the tree needs 5.
- There were 665 reorganization transactions: 485 migrated and 180 new.
- **Persistence:**
  - the state hash is identical before saving and after loading;
  - the store, the DAG and the earlier modules are unchanged;
  - 40 modules (H3post) loaded after restore are all correct, with 7 reorganizations
    committed, all equal to the reference.

**Sparse stores (`sparse`, `persist`)**

| n | Capacity | Admission | Exact / stored | Downward closed | Transitions | Mask lanes / W |
|---|---|---|---|---|---|---|
| 4 | 256 | layered | 256 / 256 | yes | 843 | 13 / 16 |
| 4 | 128 | layered | 128 / 128 | yes | 291 | 13 / 16 |
| 5 | 256 | layered | 256 / 256 | yes | 541 | 27 / 32 |
| 4 | 256 | first-come (control) | 252 / 256 (4 at +2) | no | 129,922 | 16 / 16 |

- In the control, the store holds functions of optimum 6 and 7 while missing cheaper ones:
  - optimum 2: 26 stored, of 30;
  - optimum 3: 52 stored, of 97.
- The control's `dag` fields are not applicable, because DAG rows are maintained only under
  layered admission.

**Sketch ablation (`sketch`)**
- Stores, DAG rows and transition counts are identical with and without the sketch.
- Match energy with the sketch, relative to the full match:

  | n | Ratio | Lanes used |
  |---|---|---|
  | 3 | 1.061 | 8 / 8 |
  | 4 | 0.961 | 13 / 16 |
  | 5 | 0.932 | 27 / 32 |

**Controls (`controls`, n = 2)**
- Observation noninterference holds (193 ticks, 2,079,189 bits observed).
- The environment is causal (first divergence at tick 147).
- Restoring mid-construction (tick 60) continues identically.
- The corrupted witness pointer is refused while the certificate is active. With the
  certificate cut, the machine commits a module computing the wrong function.

**Lean**
- Default build: 29 jobs, 258 theorems, all with standard axioms.
- `EDI06Cert` (2 min 34 s) kernel-checks:
  - C6.a for the persisted n = 4 and n = 5 sparse stores;
  - C6.b for all 668 persisted modules.

## Resource accounting (main run)
| Quantity | Value |
|---|---|
| Activations | 13,202,318,601 total. reorg 7.07 G, construct 3.64 G, memory 0.87 G, schedule 0.76 G, dag 0.29 G, edit (all) 0.33 G, load 0.16 G, certify 0.054 G |
| Transitions | construct 32,925 / edit 323 / load 180 / reorg 665 |
| Persistent state bits | 195,678. `reach` 65,536; `prog` and `prog0` 49,152 each |
| Stored coefficients | 3. Trained parameters: 0 |
| Sketch counters | 8 collisions, 33,503 certifications |

## Inspection notes, negative results, limitations
- **Reorganization dominates the cost (54%).**
  - Each transaction recompiles from a 256 × 256 slot-to-wire gather.
  - Most transactions roll back: only 100 of 665 commit.
  - A cheaper scheduler would attempt reorganization only when `dag < cur`. Both are
    already in state; this was not done here.
- **The sketch removes exhaustive *allocation*, not exhaustive *representation*.**
  - Keys remain complete 2ⁿ-lane truth tables.
  - Masks stay close to W, because the greedy rule is not minimal and the lower bound is
    log₂ (capacity).
  - When the whole space is stored, the mask must be complete (theorem).
  - This is the limitation the supplemental directive targets next. Moving to structural,
    dependency and proof identities is EDI06S.
- **Sharing among optimal witnesses is rare at n ≤ 5 and low cost.**
  - `dag` is an upper bound on circuit size for the chosen witnesses. It is not a circuit
    optimum.
- **Programmed, not discovered:**
  - the layered policy, the lane rule and the reorganization compiler are programmed;
  - stored content, sharing and reuse opportunities are discovered;
  - no parameters are trained.
- **Lean scope:**
  - C6.a and C6.b are facts about the persisted states;
  - E6 and P6.1 are facts about models;
  - P6.2 (sweep coverage) and P6.3 (DAG register refinement) are open (`LEAN_HANDOFF.md`).
