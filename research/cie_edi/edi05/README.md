# EDI05 — one persistent neural computer (architectural consolidation)

EDI05 consolidates the bounded EDI01–04 prototypes into **one** machine. It has:
- one persistent state, which is saved and restored as `results/edi05_state.npz`;
- one transition, `EDI05.tick(env=None)`.

Every decision is computed by the same persistent NAND threshold cell, with weights
(−1, −1, 2) read from state. The decisions include construction, memory admission, load
validation, scheduling, edit verification, edit selection, commit or rollback, and
knowledge lookup. It is a NumPy simulation of a NAND network, not a physical recurrent
graph. Activation counts are scalar cell evaluations, not time.

It is **not** the SUBLEQ CPU, and it does not replace any original checkpoint. The originals
are replayed byte for byte (`regress_originals.py`).

## Architecture and geometry

| Part | State | Geometry / circuit | Inherits | Correction |
|---|---|---|---|---|
| Cell | `weights` (3 int16) | `N(a,b) = [2 − a − b > 0]` | EDI01–04 | — |
| Semantic vectors | — | A value is its complete lane vector of 2ⁿ bits (MSB-first; `x0` is the MSB lane) | EDI01 | — |
| Associative store | `v, key, cost, leaf, pay` (256 slots) | match → better / new → first free → write; `full` latch | EDI02 | stable slot references in `pay` (2×8-bit child slots) |
| Construction | `ci, cj, changed, closed` | Pair registers sweep the occupied prefix. Candidate = NAND(key_i, key_j). Cost = c_i + c_j + 1 by ripple adder. The **carry blocks** the write. | EDI03 (internalizing EDI02's host candidate stream) | A3, A5 |
| Program memory | `prog, out, orig, loaded, fault` (640 modules × 8 gates) | Load circuit checks `a,b < 4+i` and `out < 4+K`. An invalid module sets `fault` and is never edited. | EDI04 | A2 |
| Editor | `committed, done, cur` | Gate-level live-cone reachability + popcount. Argmin over strictly cheaper, 4-lane-equivalent wires. Commit or rollback. | EDI04 | **A1** (live-cone cost, not the address proxy) |
| Scheduler | — | Gate-computed priority env > construct > edit. Module choice is a tournament over the *largest current live cost*. | new | adaptive (fixed policy, not learned) |
| Knowledge reuse | `hit, opt` | A finished module's function is embedded and matched against the store, which gives the tree optimum. | new | integrates memory with editing |

Host channels and their causal influence are listed in `HOST_CHANNELS.md`. Capabilities and
their origin are in `CAPABILITY_LEDGER.md`. The Lean handoff is `LEAN_HANDOFF.md`.

## Reproduce

```bash
cd research/cie_edi/edi05
python3 -I regress_originals.py ../handoff/checkpoints results/original_replay.json   # originals, byte identical
python3 -I run.py gates      # gate library vs original (outputs + activation counts)
python3 -I run.py edi02      # EDI02 transaction stream replayed through the bank
python3 -I run.py edi03      # n = 1, 2 construction tables vs EDI03 / EDI01
python3 -I run.py controls   # causal / noninterference / restore controls
python3 -I run.py main       # n = 3 construction + 488 modules + persistence  (~21 min)
python3 -I run.py overflow   # blocked vs wrap-around cost widths             (~25 min)
python3 -I run.py capacity   # sparse stores, capacity 128 and 64              (~4 min)
python3 -I report.py         # results/summary.json + SHA256SUMS; prints every check
sha256sum -c SHA256SUMS
```

`../handoff/checkpoints` must contain the four original checkpoint zips from
`CIE-EDI-Lean4-handoff.zip`. Python 3 and NumPy are the only dependencies. All randomness is
seeded (H1 5005, H2 6006, post-restore 7007).

Lean certificates about the persisted state:
```bash
cd ../lean
python3 -I scripts/gen_edi05_certificates.py ../edi05/results/edi05_state.npz
lake build EDI05Cert                       # kernel decision of C5.a and C5.b (~10 min)
lake env lean EDI/Audit05.lean             # axioms of the C5 theorems
```

## Results (from `results/*.json`; all values were produced by the commands above)

**Regression**
- All four original checkpoints replay byte identically (`original_replay.json`).
- The gate library equals the original in outputs and activation counts (`gates.json`).
- EDI02: 1800 transactions, 0 mismatches. Final counts 61/45/0, 164/100/203 and
  219/91/220 equal the recorded runs.
- EDI03:
  - The n = 1 and n = 2 tables equal the recorded tables, with 0 invariant violations.
  - EDI01's n = 2 layers [4, 3, 3, 3, 1] are reproduced.

**Construction (n = 3, capacity 256)**
- 256 functions in 3 rounds (writes 415 / 6 / 0) and 193,221 construct transitions.
- The store equals the independent closure (`reference.closure`), with 0 invariant violations.
- Maximum cost is 14. The histogram is [5, 6, 12, 25, 31, 54, 38, 35, 19, 17, 7, 4, 1, 1, 1].
- The cost ≤ 4 layers [5, 6, 12, 25, 31] equal EDI01 and EDI02.

**Editing (488 modules)**

| Family | Modules | Faults | Matches reference | Function preserved | Live cost before → after | EDI05 strictly cheaper than EDI04 policy | EDI05 costlier |
|---|---|---|---|---|---|---|---|
| edi04 (original 240) | 240 | 0 | 240 | 240 | 1431 → 126 | 1 | 0 |
| H1 (seed 5005) | 120 | 0 | 120 | 120 | 253 → 91 | 2 | 0 |
| H2 (seed 6006) | 120 | 0 | 120 | 120 | 707 → 171 | 1 | 0 |
| adversarial | 8 | 3 | 5 | 5 | 16 → 10 | 1 | 0 |

- The EDI04 recorded outputs equal the reimplemented EDI04 policy in 240/240 modules.
- The EDI04 address-proxy policy *raised* live cost in 1 H2 module and 1 adversarial
  module. EDI05 never did (E5.c).
- Of the adversarial modules:
  - the 3 faults are exactly the 3 invalid modules, which stay untouched;
  - the proxy counterexample stays at cost 6, whereas EDI04 would pick wire 5;
  - XOR has a DAG live cost of 4, below its tree optimum of 5;
  - deep double negation goes from 11 to 5.
- There were 892 edit transactions.
- Every `cur` register and every store lookup (`opt`) is correct.
- DAG live cost is above the tree optimum in 20 / 10 / 29 / 1 modules
  (edi04 / H1 / H2 / adv). These are reorganization targets (EDI06).

**Persistence**
- The state hash is identical before saving and after loading (`cf31056d…`).
- A fresh machine loaded from the checkpoint processed 40 more modules (seed 7007), and
  all 40 were correct.
- The store and the earlier modules were unchanged.

**Overflow (`overflow.json`)**
- Runs where the carry blocks the write give exactly the truncated optimum with 0
  violations:
  - n = 2 with 2-bit costs: 13 functions; 6, 8 and 9 are absent;
  - n = 2 with 3-bit costs: 16 functions;
  - n = 3 with 3-bit costs: 206 functions, 50 absent.
- Wrap-around negative controls produce wrong costs and invariant violations:
  - n = 2: 8 and 10 wrong costs;
  - n = 3 with 3-bit costs: all 256 functions are stored, and 246 of them have a wrong cost
    (246 violations).

**Sparse capacity (`capacity.json`)**
- Capacity 64: 64/64 exact.
- Capacity 128: 127/128 exact.
  - Function 127 is stored at cost 7, against an optimum of 6.
  - None of its 6 optimal witness pairs is fully stored. The missing intermediates are
    136, 160 and 192, each with an optimum of 4.
  - This is exactly what P5.4 `sparse_exact_iff` predicts. Soundness holds
    (`sparse_sound`; 0 violations).

**Controls (`controls.json`)**
- Copying the full state after every tick (489 ticks, 590,712 bits) leaves the trace
  unchanged.
- The environment stream is causal.
- The host-decision positive control is detected.
- Restoring at tick 200 continues with an identical trace.
- The load pattern with 2 slots is [0, 0, 1].

## Resource accounting (main run)

| Quantity | Value |
|---|---|
| Cell activations, total | 43,839,109,993 |
| construct / memory / schedule | 19,702,165,707 / 22,359,534,120 / 1,265,004,729 |
| edit (read / commit / live / eval / select / verify) | 205,709,472 / 38,872,468 / 23,184,000 / 7,761,120 / 2,023,056 / 770,688 |
| load / lookup / other | 185,998,272 / 32,454,745 / 15,631,616 |
| Transitions (construct / edit / load) | 193,221 / 892 / 488 |
| Persistent state bits | 65,733 (program memory is 40,960 of these) |
| Stored coefficients | 3 (the cell weights) |
| Trained parameters | 0 |
| Wall time | 1245.9 s (NumPy simulation) |

## Inspection notes and limitations
- Memory dominates (51%). Every construction candidate is compared against all 256 slots.
- At n = 2, construction costs 474 transitions and about 5.0M activations. EDI03 needed
  32 transitions and 2.2M activations, because its dense address bank evaluates all `j` in
  parallel. This is the price of a sparse associative store (see `CAPABILITY_LEDGER.md`).
- First-come admission into a sparse store is sound but can be inexact (P5.4). The EDI06
  admission policy must keep optimal witnesses downward closed.
- Remaining external dependencies:
  - the task stream (H_env);
  - the programmed construction and admission policy;
  - rule extraction (EDI01's `transfer.py`), which is not internalized;
  - the fixed scheduling rule, which is not learned.
- Independent verification (`reference.py`, `check_store`, Lean) is external by design.
- The Lean theorems concern models. C5.a and C5.b are kernel facts about the *persisted
  state* only. They do not prove the NumPy implementation correct.
