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
  the immediately preceding `novel` task. The saving's **magnitude is set by the curriculum**.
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

Results pending.
