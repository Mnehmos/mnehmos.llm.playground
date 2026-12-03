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
