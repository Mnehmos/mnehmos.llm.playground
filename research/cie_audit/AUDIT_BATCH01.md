# CIE audit — evidence batch 01 (owner upload `CIE_Claude_Priority_Evidence_Under10MB.zip`, 29 November 2026)

Status: in progress. Results sections are filled in only after the corresponding runs complete.

## A. Integrity of the upload (verified)

- Package `SHA256SUMS`: 322/322 OK.
- `PROVENANCE.json`: 320/320 listed original members match their recorded hashes.
- `specialist/CDC-S08_partial_audit.zip` matches the hash recorded in PR #47 (`07ac4e26…`).
- The five S15 parents match PR #41's `PARENT_LOCK.json`, checked against the copy in **Git**, not the copy in the
  package.
- All 14 S15 source and table files are byte-identical to PR #41's Git blobs.
- Track C packages: internal manifests 65/65 and 36/36 OK. The archive hashes match only the owner's index, since no
  earlier independent record of them exists.

### Not provided (still unverifiable here)

| item | status |
|---|---|
| A11 compact checkpoints, source and handoff | missing |
| A12, A13 | missing |
| B11 delta, witnesses, source | missing |
| B12 complete archive, native witness, source | missing |
| C11 evidence delta, source and results, B11 handoff | missing |
| C12 evidence delta, source and results, handoff | missing |
| C05–C10 archives | missing |
| S02, S03, S09 continuation | missing |
| A05, A06, A09, B05–B10 reports and archives | missing |
| Gap Closure 01 Experiments B and C, and their checkpoint volumes | missing (the package includes Experiment A only) |
| S15's 64 full endpoints and 288 slice states | missing (S15 can be re-executed but `audit.py` cannot re-score the stored endpoints) |
| H01/H02, Parallel Studies 01–05 | missing |

## B. Gap Closure 01, Experiment A

### B.1 Re-aggregation (done)

All 8 rows of the archived `summary.json` re-aggregate exactly from the 28 per-task records of each arm.

### B.2 Replay with the original `cumulative.py`, S07 `experiment.py`, parent bank and frozen ranker (done)

Run in a separate copy.
- **Outcome-level identical:** `summary.json` is byte-identical, and every accepted program, head, bank, addition and
  count matches.
- **What differs:** wall-clock `seconds`; the near-zero float residual `initial_res`; and, in 56 of 224 decision
  files, the last-ranked candidate of a failed first attempt (a tie-break after the residual is exhausted).
- **Tier:** replayed (outcomes exact; search traces numeric).

**Audit findings from the records.**
- The **entire** saving comes from `transfer`, `mixture` and `reuse` tasks, in quanta of 120 or 360 oracle calls.
  `novel`, `dense`, `cubic` and `hidden` tasks cost the same, or more (n = 20 OMP novel: growing 1,968 vs fixed 1,848).
- The stream generator (`s07/experiment.py::generate`) builds each `transfer` task from the coordinate introduced by
  the immediately preceding `novel` task, and `mixture` tasks draw from the growing pool. The saving therefore
  depends on the task **family**'s reuse structure. (Corrected by B.3: it does not depend on adjacency or order. The
  earlier wording "magnitude set by the curriculum" was too strong.)
- There is one stream per n.
- The costs are oracle calls, not compute.
- At n = 64 the neural ranker's arms equal OMP's exactly, so the ranker adds nothing there.

### B.3 Registered exploratory follow-up (registered here before execution; `gap01_followup.py`)

**Question:** does the growing-bank saving survive (GF1) other streams from the same generator, and (GF2) task orders
that break the novel → transfer adjacency?

**Fixed:**
- the original S07 code, parent bank and pursuit, unchanged;
- the OMP selector;
- supported-task total calls as the outcome;
- qualification and false acceptances recorded.

**GF1:** seeds 620001 + n + 1000k, k = 1..5, n ∈ {20, 64}.

**GF2:** the original stream at each n, under 5 random permutations of task order (seed 9000 + k).

**Predictions:**
- GF1 savings are positive in every stream but vary in size.
- GF2 savings shrink relative to the designed order; they stay ≥ 0, because a growing bank never removes coordinates.

**Interpretation rule:** a saving that disappears under reordering is curriculum-dependent reuse, not a general
property of accumulation. Exploratory: 5 streams and 5 orders, with no significance claim.

### B.4 Results of B.3 (`gap01_followup.json`)

| condition | savings, range | mean | qualification | false accepts |
|---|---|---|---|---|
| GF1, 5 new streams, n = 20 | 15.1–21.4% | 17.8% | 22/22 in every arm | 0 |
| GF1, 5 new streams, n = 64 | 17.2–29.2% | 23.8% | 22/22 | 0 |
| GF2, 5 random orders, n = 20 | 15.6–17.6% | 16.0% | 22/22 | 0 |
| GF2, 5 random orders, n = 64 | 26.9–30.1% | 28.5% | 22/22 | 0 |
| original designed stream | 13.7% (n = 20, OMP); 26.9% (n = 64) | — | 22/22 | 0 |

**Predictions.**
- GF1 (positive in every stream, varying in size): **confirmed**.
- GF2 (savings shrink under reordering): **not supported**. Savings are as large or larger.

**Reading.**
- The growing-bank saving in Gap Closure A is robust to stream seed and task order **within this generator's family**.
  Tasks draw on a shared pool of coordinates, so the bank pays off wherever the reusing tasks fall.
- It is level-2 evidence (knowledge-assisted acquisition at a fixed search mechanism). It is now **replayed and
  replicated across 10 additional streams and orders**.
- It remains untested on task families that do not share acquired coordinates, where the expected saving is zero.
- Costs are oracle calls, not compute.
- The neural ranker adds nothing over OMP at n = 64.

## C. G05 S15 re-execution (done)

Ran `pilot.py`, `pair.py` and `local.py` from the five exact parents in a separate copy, after deleting all original
output tables from that copy. Original tables are compared afterwards.

- **Identical:** all 8 regenerated sampling panels and both panel metadata files.
- **Score tables:** numeric tier.
  - `local_*` (float64 audit) agree to ≤ 7e-14.
  - The float32 training branches differ by at most one of 64 examples per branch (exact 0.0156); per-branch
    Spearman differs by up to 0.071; timings differ.
- **Every conclusion reproduces:**
  - maximum step-20 exact 0.53125;
  - within-panel ρ 1.0 in all four parents;
  - per-parent cross-panel ρ 0.595 / −0.810 / 0.381 / −0.429 (mean −0.065).
- **Tier:** P02's S15 claims are upgraded from R to **re-executed (numeric tier)**.

## D. Track C decoder (in progress)

Protocol: doc 62 §62.V, fixed before the package was available.
1. Re-run unmodified at the pin `f5ab660`, which is present in this repository.
2. Independent checks.

**Design facts recorded from the registration and code before any result:**
- The "restored ternary" decoder is a 507-row truth table over canonical (M, A, S).
- The factored decoder is a 169-row (M, A) table plus a 39-row (U, S) table.
- Both use `restore_region(x) = clip(1 + 4(x − max x), 0, 1)`, a **parameter-free** winner-take-all map, so weight
  noise cannot perturb it.

### D.1 Unmodified re-run at the pin (`f5ab660`, local clone; PyTorch 2.15 here vs 2.8 in Track C)

`decoder_experiment.py`, `factored.py` and `confirmation.py` were run with the saved results moved aside.

- **9 of 11 result files are byte-identical**, including:
  - `confirmation.json` (the 20-seed confirmation);
  - `noise_factored.json` and `noise_restored_ramp.json`;
  - both instruction panels and both qualifications;
  - `summary.json`.
- The other two (`noise_hats.json`, `noise_coincidence_ramp.json`) differ in 6 float32 margin percentiles, each by
  ≤ 6e-8. Every accuracy is identical.

### D.2 Independent checks (`trackc_verify.py` → `trackc_verify.json`; seeds 620000–620019 chosen here; upstream noise code)

| check | restored ternary | factored | original hats |
|---|---|---|---|
| clean accuracy (9,126 prompts) | 1.000 | 1.000 | 1.000 |
| **1% tensor-relative additive, 20 fresh seeds: mean / min** | **1.000 / 1.000** | **1.000 / 1.000** | 0.330 / 0.148 |
| **5% multiplicative, 20 fresh seeds: mean / min** | **1.000 / 1.000** | **1.000 / 1.000** | 0.241 / 0.212 |
| head parameters, dense | 21,983 | **8,125** | **33,920** |
| head parameters, **nonzero** | 2,548 | **845** | **973** |

**§62.V acceptance (all required).**
- Accuracy ≥ 0.95 in all 20 fresh seeds at both conditions: **met**.
- Clean exactness: **met** (D.1 reproduces the 9,126-logit bitwise qualification).
- Dense parameter counts match the claim: **met**.
- Instruction checks: **met** (D.1 reproduces both 124-case panels byte for byte).

**Status: VERIFIED** (re-run and independent seeds). An independent *re-implementation* from the written description
(§62.V step 4) was not done. The code was read and its construction matches the registration text.

**Supplementary (beyond the registered criteria):**
1. **Parameter comparison.** "8,125 vs 33,920" compares *dense* allocations; the original's 33,920 is a mostly-zero
   256-wide MLP. In **nonzero** weights the factored decoder is 13% smaller than the original (845 vs 973), and the
   restored ternary decoder is 2.6× larger (2,548).
2. **What the decoders are.** Both are **tabulations over canonical states**:
   - restored ternary: one detector per (M, A, S), 507 rows;
   - factored: one per (M, A) pair, then per (U, S), 169 + 39 rows.

   This buys noise tolerance with exhaustive enumeration, which the registration itself states. Width grows as the
   product of operand alphabet sizes, not compositionally.
3. **Restoration ablation** (same weights and seeds, restoration removed). 1% additive stays 1.000. At 5%
   multiplicative, ternary mean/min is 0.949 / 0.848 and factored 0.975 / 0.886. The parameter-free winner-take-all
   map `clip(1 + 4(x − max x), 0, 1)`, which weight noise cannot reach, is **necessary for the worst seeds**, not for
   the mean.
4. **Margin.** Mean over 5 seeds:

   | noise | restored ternary | factored |
   |---|---|---|
   | 3% additive | 0.996 | 0.995 |
   | 10% additive | 0.592 | 0.655 |
   | 10% multiplicative | 0.787 | 0.970 |
   | 20% multiplicative | 0.229 | 0.358 |

   The guarantee ends at roughly twice the target noise.
5. **Noise injected after the restoration map** (Gaussian, absolute, on the restored one-hot inputs):

   | noise | restored ternary | factored |
   |---|---|---|
   | 0.05 | 1.000 | 1.000 |
   | 0.10 | 0.998 | 1.000 |
   | 0.20 | 0.816 | 0.884 |
   | 0.30 | 0.512 | 0.461 |

   The threshold margin (active sum 3 against threshold 2.5) tolerates moderate post-restoration noise, so the
   result does not rest entirely on the noise-free map.

**Implication for the NRI manuscript.**
- Its finding 7, "robustness remains unresolved", should be revised: robust decoding at the registered target **is
  achieved** by an independent construction, verified here.
- The **mechanism** is tabulation over canonical states plus a parameter-free restoration nonlinearity, not robust
  compact arithmetic. The tolerance ends at about 2× the target noise.
- Compact, compositional robust arithmetic remains open.
