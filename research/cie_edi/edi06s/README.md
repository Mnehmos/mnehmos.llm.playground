# EDI06S — structural, dependency, observational and proof geometry (stacked on EDI06)

EDI06S is the **EDI06 machine, extended**, not a new prototype. The subclass
`EDI06S(EDI06)` keeps the persistent cell (−1, −1, 2), the gate library, every EDI05 and
EDI06 state field, `tick(env)` and the host channels. It adds one subsystem: a
**structural node table**. Identity is held by structure and by proof; observation is
used only where an unresolved distinction requires it.

The supplemental directive observed that EDI06's sparse memory still keys every entry by
a complete 2ⁿ-lane truth table. EDI06S removes that dependence.

| Directive item | Mechanism (gate level) | Theorem / certificate |
|---|---|---|
| 1. Stable executable identity without complete truth tables | Node = slot. Definition = canonical child pair. Class id `n_rep`, never renamed. | `fr_exact`; K C6S |
| 2. Structural hashing, shared intermediates | CAM on the child pair | `strash_congr` |
| 3. Proof-certified equivalence classes | Merge only by rule, strash, support-reduced check or complete observation | `addNew_preserves`, `addMember_preserves`, `support_sufficient`, `complete_sufficient` |
| 4. Retain equivalent representations when reuse justifies it | `retain`: merged nodes kept as class members | measured by replay |
| 5. Tree-, circuit- and lifecycle-optimal retention | `n_tree` (tree cost), cone size by backward marking, `c_best` extraction, replay cost | measured |
| 6. Selective observation driven by unresolved distinctions | Points come only from counterexamples of failed checks | `refine_separates`, `refine_keeps`, `cex_fresh` |
| 7. Certificates replace observation only when sufficient | No merge on bare signature agreement; complete observation requires distinct points | `sig_insufficient`, `count_complete_needs_distinct`; controls `sig_trust`, `support_cut` |
| 8. Full cost of obtaining, retaining and verifying certificates | Per-region activations, lane-evaluation counters, storage bits, replay | `results/summary.json` |
| 9. Preserve EDI05–06 machine, knowledge, regressions | `EDI06S(EDI06)`, with all EDI06 experiments re-run through EDI06S | `regress.json`, `main06.json` |
| 10. Lean, correspondence audits, adversarial controls | `lean/EDI/E06S_Struct.lean`, C6S; `audit()` against `reference06s.py`; four negative controls | `LEAN_HANDOFF.md` |

The comparative research (ABC/FRAIG, equality saturation and egg, BDDs, DreamCoder,
Stitch, NeuroLISP, OOPS, NARS) and the design decisions it forced are in
`COMPARATIVE_RESEARCH.md`. Host channels are in `HOST_CHANNELS.md`, capabilities in
`CAPABILITY_LEDGER.md`, and the Lean handoff in `LEAN_HANDOFF.md`.

## Reproduce
```bash
cd research/cie_edi/edi06s
python3 -I run.py regress        # EDI06 regress + controls through EDI06S            (~15 s)
python3 -I run.py main06         # full EDI06 main through EDI06S, bitwise field check  (~8 min)
python3 -I run.py controls       # noninterference, causal, restore, sig_trust, support_cut (~1 min)
for n in 4 6 8 10; do python3 -I run.py geometry $n; done     # 7 configs each (~15–40 min each)
python3 -I run.py persist        # n = 4 / 6 S2+retain node tables for Lean C6S         (~5 min)
python3 -I report06s.py          # results/summary.json + SHA256SUMS; must print ALL PASS (18 checks)
sha256sum -c SHA256SUMS
cd ../lean && python3 -I scripts/gen_edi06s_certificates.py \
  ../edi06s/results/edi06s_n4_retain.npz ../edi06s/results/workload_n4.json \
  ../edi06s/results/edi06s_n6_retain.npz ../edi06s/results/workload_n6.json
lake build EDI06SCert && lake env lean EDI/Audit06SCert.lean    # ~3.5 min, peak ~10 GB RAM
```
- **Workload.** `reference06s.workload(n, 6000+n)` gives 208 circuits of at most 64 NAND
  gates:
  - F1: 24 bases × 5 rewrites. The rewrites are commutativity, double negation, De Morgan
    and identity (rule-reachable), plus associativity, absorption, distribution and XOR
    form (semantic).
  - F2: 40 random circuits.
  - F3: 48 near-collisions `f ⊕ minterm`.
- **Replay.** The F1 circuits, shuffled (seed 6100+n), are re-run after a save and restore.
- **Seeded points.** S2_p32 and `sig_trust` seed points with seed 7700+n, de-duplicated.

## Results (`results/summary.json`; `report06s.py`: 18/18 checks pass)

Configurations:
- **S0** full observation;
- **S1** proof only (rules and strash);
- **S2** selective;
- **S2+retain**;
- **S2_p32**: S2 plus up to 32 seeded points (at most 2ⁿ⁻¹);
- **S2−rules**;
- **X_sig_trust**: negative control.

Columns:
- **act** is phase-A activations.
- **perr / uns** are pair errors / unsound pairs against the independent truth tables,
  over 21,528 circuit pairs.
- **checks (eq)** is the number of exhaustive checks, with the number that proved
  equality in brackets.
- **pts** is the number of observation points added.
- **lanes** is model-independent semantic work (signature + refinement + check lane
  evaluations).
- **bits** is node-table storage.
- **replay** is the activations and checks when the 120 F1 circuits are re-ingested
  after a restore.

| n | config | act | perr / uns | checks (eq) | pts | lanes | bits | replay act / checks |
|---|---|---|---|---|---|---|---|---|
| 4 | S0 | 5.07 G | 0 / 0 | 0 | 16 (static) | 11,216 | 18,648 | 2.62 G / 0 |
| 4 | S1 | 5.35 G | 362 / 0 | 0 | 0 | 0 | 52,164 | 2.45 G / 0 |
| 4 | S2 | 6.21 G | 0 / 0 | 293 (277) | 16 | 20,532 | 18,648 | 2.62 G / 0 |
| 4 | S2+retain | 6.34 G | 0 / 0 | 76 (60) | 16 | 7,876 | 29,820 | 2.43 G / 0 |
| 4 | S2_p32 | 6.93 G | 0 / 0 | 430 (421) | 7 + 9 | 30,081 | 18,648 | 2.62 G / 0 |
| 4 | S2−rules | 5.90 G | 0 / 0 | 840 (824) | 16 | 40,710 | 18,648 | 1.97 G / 0 |
| 4 | X_sig_trust | 4.71 G | **849 / 849** | 0 | 7 | 6,125 | 6,048 | — |
| 6 | S0 | 6.80 G | 0 / 0 | 0 | 64 (static) | 51,648 | 55,610 | 2.72 G / 0 |
| 6 | S1 | 6.13 G | 210 / 0 | 0 | 0 | 0 | 101,706 | 2.31 G / 0 |
| 6 | S2 | 12.04 G | 0 / 0 | 451 (400) | 51 | 87,697 | 55,610 | 3.35 G / 209 |
| 6 | S2+retain | 12.44 G | 0 / 0 | 208 (157) | 51 | 70,925 | 76,648 | **2.30 G / 0** |
| 6 | S2_p32 | 11.34 G | 0 / 0 | 422 (400) | 24 + 22 | 87,907 | 55,610 | 3.33 G / 209 |
| 6 | S2−rules | 12.36 G | 0 / 0 | 1215 (1164) | 51 | 148,894 | 55,610 | 3.59 G / 554 |
| 6 | X_sig_trust | 4.82 G | **1118 / 1118** | 0 | 8 | 6,968 | 11,658 | — |
| 8 | S0 | 13.98 G | 0 / 0 | 0 | 256 (static) | 245,504 | 189,912 | 4.03 G / 0 |
| 8 | S1 | 8.78 G | 167 / 0 | 0 | 0 | 0 | 289,624 | 2.51 G / 0 |
| 8 | S2 | 26.32 G | 0 / 0 | 496 (390) | 106 | 363,732 | 189,912 | 3.85 G / 216 |
| 8 | S2+retain | 26.74 G | 0 / 0 | 244 (138) | 106 | 337,426 | 235,176 | **2.51 G / 0** |
| 8 | S2_p32 | 23.61 G | 0 / 0 | 441 (390) | 31 + 51 | 363,045 | 189,912 | 3.71 G / 216 |
| 8 | S2−rules | 27.54 G | 0 / 0 | 1336 (1230) | 106 | 650,641 | 189,912 | 4.77 G / 584 |
| 8 | X_sig_trust | 5.92 G | **517 / 517** | 0 | 8 | 10,288 | 43,952 | — |
| 10 | S0 | 41.04 G | 0 / 0 | 0 | 1024 (static) | 1,010,688 | 822,402 | 6.11 G / 0 |
| 10 | S1 | 10.16 G | 234 / 0 | 0 | 0 | 0 | 371,250 | 2.51 G / 0 |
| 10 | S2 | 45.87 G | 0 / 0 | 417 (250) | 167 | 1,393,015 | 247,170 | 3.61 G / 133 |
| 10 | S2+retain | 47.12 G | 0 / 0 | 314 (147) | 167 | 1,378,375 | 295,680 | **2.50 G / 0** |
| 10 | S2_p32 | **39.62 G** | 0 / 0 | 335 (250) | 32 + 85 | 1,445,363 | 247,170 | 3.44 G / 133 |
| 10 | S2−rules | 47.26 G | 0 / 0 | 1220 (1053) | 167 | 2,252,057 | 247,170 | 5.27 G / 539 |
| 10 | X_sig_trust | 6.28 G | **771 / 771** | 0 | 8 | 11,376 | 48,180 | — |

**Audit.** These hold in every complete configuration (S0, S2, S2+retain, S2_p32, S2−rules),
at every n, in both phase A and replay:
- 0 pair errors;
- every node's function equals its class function;
- representatives are pairwise distinct;
- representative signatures are correct;
- tree and support registers are correct;
- every check verdict, counterexample and support is correct;
- the best member is minimal-cone in every class;
- active points are distinct;
- persistence is identical.

**Kernel certificate C6S** (Lean, `lake build EDI06SCert`) covers the persisted S2+retain
node tables:
- n = 4: 355 nodes, 222 representatives, 65 classes with alternatives;
- n = 6: 572 nodes, 415 representatives, 88 classes with alternatives.

It establishes local NAND semantics of every node, class consistency, functional
reduction, and the function of every one of the 208 circuits in each workload. A copy
with one class pointer redirected is rejected.

### Findings
1. **Identity without a complete truth table (item 1).**
   - Selective observation stores 30% of S0's node bits at n = 10 (247,170 against 822,402).
   - It keeps class ids exact: 85/85 classes, 0 errors.
   - The function of a stable id is *derivable* from structure. C6S re-derives it in the
     kernel from child pointers alone.
2. **Structure and proof are sound but not complete (S1).**
   - Rules plus structural hashing never merge wrongly (0 unsound pairs at every n).
   - They leave 167–362 pair errors (missed merges only), with 1.6–1.9 classes per true class.
   - Observation, or proof by check, is needed for the remainder.
3. **Built-in rules pay off.** S2 against S2−rules:
   - 2.7–2.9× fewer checks at n ≥ 6;
   - 1.6–1.8× fewer lane evaluations at n ≥ 8.
4. **Retention pays on reuse (item 4, lifecycle).**
   - Replay drops to 0 checks at n = 6, 8 and 10, against 133–216 for S2.
   - Replay activations fall by 31–35% (for example 3.61 G → 2.50 G at n = 10).
   - The cost is 20–38% more node bits and 2–3% more phase-A activations.
   - Retention is lifecycle-optimal when the workload recurs, and not otherwise.
5. **Tree-, circuit- and stable-identity optimality differ (item 5).**
   - With retention, the tree-optimal member differs from the circuit-optimal
     (minimum-cone) member in 2–7 classes per run.
   - The stable-id member is not circuit-optimal in 5–9 classes.
   - `c_best` extraction is therefore a separate register from identity (A14).
6. **Selective observation costs more activations than full observation in this cost
   model, except S2_p32 at n = 10** (39.6 G against 41.0 G).
   - Lane work is 1.4–1.7× S0's at n = 6–10.
   - Global resimulation of every representative per counterexample dominates, and so do
     exhaustive checks of true equivalences: 250–400 equal checks per run.
   - This is the direct motivation for EDI07 (reusing proofs instead of re-checking).
7. **Negative controls are load-bearing.**
   - `sig_trust` merges unsoundly at every n (517–1118 pairs) and in 7/8 targeted
     near-collisions.
   - `support_cut` flips a targeted check verdict to wrongly *equal*.

### Soundness defect found and fixed during this checkpoint
- **What the audit caught.** The first S2_p32 run at n = 4 merged 2 circuit pairs
  unsoundly (`output_class_function_correct` 203/208).
- **Cause.**
  - The 8 seeded points contained a duplicate.
  - After 8 refinements all 16 lanes were active but covered only 15 assignments.
  - The count test `all(pact)` then declared complete observation, giving 115 invalid
    complete-observation merges.
- **Lean.**
  - `count_complete_needs_distinct` (refutation): counting is not coverage.
  - `cex_fresh`: refinement never duplicates a point.
- **Fix.**
  - The constructor refuses duplicate seeds.
  - The driver de-duplicates them.
  - The audit checks distinctness.
- **Re-runs.** n = 4, 6 and 8 were re-run; n = 10 had no duplicate and reproduced exactly.
  The superseded results are in `results/superseded/`.
- **Remaining gap.** Pigeonhole (distinct points plus 2ⁿ lanes ⇒ coverage) is not
  formalized (P6S.1).

## Resource accounting
- Activations are those of the EDI05 simulator cost model (one-hot `read` = rows × width),
  split by region in every row of `results/geometry_n*.json`.
- The lane counters (`eval_lanes_sig`, `eval_lanes_refine`, `eval_lanes_check`,
  `compare_lanes`) are independent of that model.
- Wall-clock seconds per configuration are recorded, and `logs/` holds the run logs.
- Lean C6S: 197 s wall, peak 10.4 GB RAM (`lean/logs/edi06scert_build.txt`).

## Limitations
- NumPy simulation of a gate machine. The host interface is shown noninterfering at the
  Python level only.
- No SAT and no word-parallel simulation. Checks are exhaustive over the joint structural
  support (2^|S| lanes × the cone).
- No deferred rebuilding, no saturation, no eviction. Rule-set and policy choice are
  programmed (EDI07 / EDI08).
- C6S is in truth-table semantics (`opN`). The bridge to `Expr.eval` is open (P6S.5).
