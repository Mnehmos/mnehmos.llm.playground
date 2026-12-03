# Q2-C5 supervision log

One entry per boundary, written after inspecting that boundary's results and before starting the
next. Registration: `REGISTRATION.md`, Amendment 3. All numbers are dev; `q2test` is sealed.

## b0 — parent geometry (results/c5/b0.json, CPU 1,032 s)

**The paraphrase "gain" is again mostly denominator expansion.** This is the S14 failure, and
Phase C missed it because it reported only the ratio. Paraphrase distances are measured train
frame → novel frame; meaning distances are for a changed value and a changed operation.

| State | ratio | paraphrase distance | value-change distance | operation-change distance |
|---|---|---|---|---|
| parent | 0.66 | **0.0099** | 0.0114 | 0.0186 |
| ordinary D | 0.124 | 0.0186 (+88%) | 0.0785 | 0.2207 |
| projected D, k = 384 | 0.126 | 0.0109 (+10%) | 0.0442 | 0.1288 |
| projected D, extrapolation-protected | 0.130 | 0.0112 (+13%) | 0.0439 | 0.1282 |

The invariance objective does not bring paraphrases closer in absolute terms on novel frames.
Their distance rises slightly. It pushes meaning changes apart, by 4–12×. The Phase C report's
statement that projection "keeps the paraphrase gain" is therefore a statement about the ratio
only. The corrected reading: projection limits how far paraphrases drift apart (+10% instead of
+88%) while meanings separate. Under the registered prerequisite, which requires the absolute
paraphrase distance to fall below the parent's, **no current candidate can qualify for `q2test`.**

**Rank sweep** (projected D, seed 720, from the parent; ordinary C/D/G 60/61/160):

| k | C / D / G (simple6 + comp5) | Inc. | Paraphrase distance |
|---|---|---|---|
| 4 | 100 / 89 / 169 (87 + 82) | 0.9978 | 0.0165 |
| 8 | 124 / 97 / 175 | 0.9980 | 0.0157 |
| 16 | 134 / 100 / 175 | 0.9985 | 0.0148 |
| 32 | 146 / 141 / 181 (89 + 92) | 0.9991 | 0.0133 |
| 64 | 141 / 130 / 180 | 0.9994 | 0.0123 |
| 128 | 144 / 139 / 182 | 0.9995 | 0.0118 |
| 384 | 142 / 142 / 189 (93 + 96) | 0.99997 | 0.0109 |
| sparse 384 (10% nonzeros) | 145 / 145 / 186 | 0.9997 | 0.0125 |

**P15 holds.** k = 32 recovers 102% of k = 384's C+D gain over ordinary training, and k = 4
recovers 42%. Preservation and paraphrase drift improve steadily with rank, while C/D saturates
at k = 32. A 10%-sparse basis (overlap 0.79 with the dense one) performs like the dense basis, at
a tenth of the storage. The sketch captures 65% of fresh-probe Jacobian energy at k = 384
(k = 32: 35%), so the protected subspace is a partial estimate.

**G diagnosis.** Ordinary D loses G on both kinds: simple6 (multipliers 6–9) 100 → 82, comp5
(depth 5) 97 → 78. The k = 384 projection recovers part of it (93 + 96).

**G protection test, P16 holds.** Adding 300 extrapolation-type sentences to the protected set
gives G 197 (100 + 97), exactly the parent's, with ratio 0.13 and Inc. 0.99997. The extended
subspace overlaps U_0 at only 0.34. But C/D fall to 129/133, barely above the parent. So the
C/D episode gain that projected D showed in Phase C came from directions that also damage
extrapolation. With extrapolation protected, the intervention does little beyond separating
meanings.

**Costs:**

| Item | Token passes | CPU |
|---|---|---|
| parent sketch | 1.81M | 230 s |
| extended sketch | 2.67M | 303 s |
| 32 probe VJPs | 0.15M | 19 s |
| one D intervention (training) | 13.7k tokens | — |
| one measurement (approx.) | 217k | ≈ 40 s |

Measurement alone costs about 16× a training run.

**Decision.** Proceed to b1 as registered, with no change to the arms. No stop rule applies. I am
recording now, before any boundary result, that the C5 headline must report absolute paraphrase
distances. A ratio improvement will not be described as convergence.

## b1 — D invariance, seed 720 (results/c5/b1.json, CPU 318 s)

| Arm | C / D / G (s6 + c5) | Inc. vs parent | ratio | para. dist. | value / operation dist. | ‖Δ‖ |
|---|---|---|---|---|---|---|
| A ordinary | 60 / 61 / 160 (82 + 78) | 0.9964 | 0.124 | 0.0186 | 0.079 / 0.221 | 8.75 |
| B–E (all use U_0 at b1) | 142 / 142 / 189 (93 + 96) | 0.99997 | 0.126 | 0.0109 | 0.044 / 0.129 | 8.71 |
| F random rank 384 | 62 / 61 / 161 | 0.9965 | 0.124 | 0.0185 | 0.078 / 0.220 | 8.75 |
| G block-local | 139 / 131 / 184 (90 + 94) | 0.9995 | 0.126 | 0.0105 | 0.043 / 0.124 | 8.67 |

- **Checks.**
  - Arms B–E are identical, as designed: they all use U_0 at b1.
  - They reproduce b0's k = 384 run bit for bit, so the runner is deterministic across invocations.
  - Arm A reproduces b0's ordinary run.
- **Random subspace protects nothing.** Arm F is indistinguishable from ordinary training, which is
  consistent with P13 so far. Protection comes from *which* directions are removed, not from how
  much: a random subspace of rank 384 removes about 0.26% of a random vector's norm.
- **Block-local protection is close to the dense projection** but slightly weaker
  (Inc. 0.9995 vs 0.99997; D 131 vs 142). Most of its rank went to E, W1 and the output heads.
- Every arm's paraphrase distance is above the parent's (0.0099), so none meets the `q2test`
  prerequisite.

**Decision.** Proceed to b2 (A binding, seed 721). No stop rule applies.

## b2 — A binding, seed 721 (results/c5/b2.json, CPU 667 s)

| Arm | C / D / G (s6 + c5) | Inc. vs parent / vs b1 | ratio | para. dist. | value / operation dist. |
|---|---|---|---|---|---|
| A ordinary | 114 / 116 / 195 (99 + 96) | 0.9988 / 0.9972 | 0.138 | 0.0108 | 0.044 / 0.112 |
| B reuse U_0 | 113 / 116 / **200** | 0.9998 / 0.9998 | 0.134 | **0.0097** | 0.037 / 0.108 |
| C recompute | 109 / 112 / 199 | 1.0000 / 1.0000 | 0.135 | 0.0098 | 0.037 / 0.108 |
| D adaptive (no recompute) | = B | | | | |
| E incremental | 115 / 118 / 200 | 0.9998 / 0.9998 | 0.134 | 0.0099 | 0.038 / 0.110 |
| F random | 113 / 116 / 195 | 0.9988 / 0.9972 | 0.138 | 0.0108 | 0.044 / 0.112 |
| G block-local | 120 / 119 / 200 | 0.99997 / 0.9995 | 0.151 | 0.0105 | 0.037 / 0.102 |

Geometry at the start of b2 (state S_1):
- U_0 captures 0.611 of fresh-probe energy, down from 0.645 at the parent. A fresh rank-384
  sketch at S_1 captures 0.627 (arm C), and the incremental basis 0.632 (arm E).
- **The recomputed U_1 overlaps U_0 at only 0.33** (mean cos² of the principal angles). The
  incremental basis overlaps C's U_1 at 0.35. Arm D's capture of 0.597 stayed above its
  threshold (0.8 × 0.645 = 0.516), so it did not recompute.

**Observations:**
1. **Binding repairs the ordinary arm's damage.** Arm A recovers from 60/61/160 to 114/116/195,
   and its paraphrase distance returns to the parent's level. In protected arms the same
   intervention removes most of b1's C/D gain (142 → 109–120) and lifts G to 199–200. After two
   interventions, all arms sit at similar C/D (109–120, all below the parent's 127/130). The arms
   differ mainly in G and in incumbent stability.
2. **Low overlap with almost no loss of capture is inconsistent with a rotating subspace.** If
   U_0 had rotated by the amount an overlap of 0.33 suggests, its capture should have fallen far
   more than from 0.645 to 0.611. The likelier explanation is that with a slowly decaying spectrum,
   two randomized rank-384 sketches of nearly the same operator do not agree on their top-384
   directions. The overlap would then measure sketch instability, not developmental rotation.
   **Added control (post-registration, disclosed):** after b4, two independent rank-384 sketches
   at the parent (cotangent seeds 0 and 2) are compared. Any P11 claim based on overlap is
   conditional on that control. Capture-based evidence does not depend on it.
3. Arms B and D both have a paraphrase distance at or just below the parent's (0.0097 vs 0.0099),
   but their C/D are below the parent's, so the `q2test` prerequisites are still unmet.
4. **Costs so far:** C has paid 1.81M passes in recomputation on top of its 1.81M discovery
   passes. B has paid 0.15M passes of verification probes, D 0.15M passes of adaptive probes, and
   E 0.30M passes of incremental VJPs.

**Decision.** Proceed to b3 (D invariance, seed 722). No stop rule applies.

## b3 — D invariance again, seed 722 (results/c5/b3.json, CPU 971 s)

| Arm | C / D / G (s6 + c5) | Inc. vs parent / vs b2 | ratio | para. dist. | value / operation dist. |
|---|---|---|---|---|---|
| A ordinary | **2 / 1 / 115** (74 + 41) | 0.9746 / 0.9758 | 0.084 | 0.0267 | 0.226 / 0.408 |
| B reuse U_0 | 68 / 78 / 194 | 0.9986 / 0.9988 | 0.079 | 0.0178 | 0.143 / 0.310 |
| C recompute | **100 / 103 / 195** | 0.9990 / 0.9990 | 0.079 | 0.0171 | 0.135 / 0.300 |
| D adaptive (no recompute) | = B | | | | |
| E incremental | 86 / 90 / 194 | 0.9978 / 0.9980 | 0.081 | 0.0176 | 0.136 / 0.298 |
| F random | 2 / 1 / 114 | 0.9747 / 0.9759 | 0.084 | 0.0267 | 0.225 / 0.408 |
| G block-local | 98 / 99 / 195 | 0.9958 / 0.9958 | 0.080 | 0.0147 | 0.116 / 0.252 |

**Sketch-stability control** (`c5_control.py` → `results/c5/sketch_stability.json`, disclosed,
added at b2):

| | k = 32 | k = 128 | k = 384 |
|---|---|---|---|
| overlap of two independent sketches of the same parent state | 0.60 | 0.45 | **0.35** |

Each sketch alone captures 0.645 / 0.651 of fresh-probe energy, and their 768-dimensional union
captures 0.768. The U_0–U_t overlaps (0.33, 0.33) are at the sketch-to-sketch floor, so
**overlap cannot detect developmental rotation at this sketch size.** P11 is assessed on capture
and on behaviour only.

**Observations:**
1. **The second invariance intervention is where protection matters.** Ordinary training
   collapses the episodes (C/D 2/1, G 115). Every Jacobian-based arm keeps G at 194–195 and C/D
   at 68–103. Random protection is again identical to none.
2. **Recomputing beats reuse by 32 C-episodes at this boundary,** yet the registered preservation
   metric barely separates them (Inc. 0.9990 vs 0.9986). Reuse loses protection of the
   *unprotected* capabilities the trajectory relies on (dev C/D), while the 600 protected sentences
   stay almost fixed. The registered P12 margin (0.002 on Inc.) is therefore too coarse to capture
   what reuse costs. That will be reported, not re-registered.
3. **Capture is a poor trigger for adaptive recomputation.** U_0's capture of fresh probes has
   barely changed (0.645 → 0.612 → 0.612), so arm D never recomputed, yet the behavioural gap
   between reuse and recompute is large. Random-probe energy does not track the directions that
   matter. A useful trigger needs a behavioural probe, which is a C5b design note, not a change
   now.
4. **Incremental maintenance sits between reuse and recompute** (86/90), at a fraction of the cost
   (0.30M passes so far against 3.61M).
5. **Absolute paraphrase distances rise in every arm** (0.015–0.027, against 0.0099 at the
   parent), while meaning distances expand 10–20×. A second invariance intervention moves the
   geometry further from convergence, not toward it.
6. No arm triggered the stop rule; ordinary training has the lowest Inc. vs parent, at 0.9746.

**Decision.** Proceed to b4 (A binding, seed 723) as registered.

## b4 — A binding, seed 723 (results/c5/b4.json, CPU 926 s)

| Arm | C / D / G (s6 + c5) | Inc. vs parent / vs b3 | ratio | para. dist. | value / operation dist. |
|---|---|---|---|---|---|
| A ordinary | 118 / 126 / 172 (98 + 74) | 0.9912 / 0.9834 | 0.076 | 0.0126 | 0.108 / 0.223 |
| B reuse U_0 | 105 / 108 / 199 | 0.9996 / 0.9990 | 0.083 | 0.0127 | 0.100 / 0.206 |
| C recompute | 132 / 119 / 200 | 0.9990 / 0.99997 | 0.087 | 0.0141 | 0.106 / 0.219 |
| D adaptive (no recompute) | = B | | | | |
| E incremental | 103 / 102 / 199 | 0.9994 / 0.9984 | 0.083 | 0.0132 | 0.105 / 0.212 |
| F random | 118 / 126 / 172 | 0.9912 / 0.9835 | 0.077 | 0.0127 | 0.108 / 0.223 |
| G block-local | **133 / 124 / 200** | 0.9982 / 0.9976 | 0.090 | 0.0129 | 0.095 / 0.191 |

Capture of fresh-probe energy by U_0: 0.645 (parent) → 0.611 → 0.612 → 0.549 → 0.571–0.583 at
the end of the trajectory, depending on the arm. Freshly recomputed bases capture 0.596–0.631.

**Observations:**
- Binding again repairs the ordinary arm's C/D (3 → 244), but not its G: comp5 stays at 74/100.
- Block-local protection ends with the best C+D (257, equal to the parent's) and G 200. It needs
  no maintenance at all, but has the lowest incumbent stability among the protected arms.
- No arm triggered the stop rule.

**Decision.** The trajectory is complete. No candidate meets the `q2test` prerequisites:
- every arm's paraphrase distance is above the parent's;
- no arm has both C ≥ 127 and D ≥ 130.

`q2test` stays sealed. The C5 report follows in `REPORT.md`.
