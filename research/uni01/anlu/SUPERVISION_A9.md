# UNI01-ANLU Amendment 9 (revised): supervision log

Every boundary is 25 updates. All values are dev, unscaffolded, and scored against the true
dictionary. Boundary-level numbers are in `results/a9/<arm>_s<seed>/b<t>.json`, and the screen
table comes from `a9tab.py`.

**Screen procedure.** The phase-1 recipe is fixed by registration, so no decision waits between
screen boundaries. Each arm is inspected as its boundaries land, and halts itself on a
preservation alarm (G < 190, incumbent < 0.95, parent digest changed, or NaN). No alarm has fired.

## Screen, seed 0, tier A (B, I1, I2, I6), b0–b16

**b0.** Every arm reproduces `anlu_o_b068` exactly, except I2, whose rank-8 truncation of R lowers
G4a from 0.62 to 0.59 and Q6c substitution from 0.82 to 0.68. That start cost was registered.

**Shared at b0, the Stage O deficiencies on the new instruments:**
- SemCor sense selection 0.34 against a most-frequent-sense (MFS) baseline of 0.73;
- counterfactual transfer 0.25;
- unseen definitions MRR 0.016 (chance 0.003);
- composition headedness 0.47;
- sense-conditioned hierarchy on minor senses 0.47.

### b2–b6: an expansion shock, common to every arm

Moving from T1 to T2 interferes with what T1 established:

| Measure | b0 | b2 | b6 |
|---|---|---|---|
| G2a on T1 | 0.96 | 0.56–0.65 | 0.66–0.69 |
| G3a_dom on T1 | 0.71 | 0.60 | 0.55–0.58 |

- **I6's distillation does not prevent the shock:** G2a_T1 0.68 against 0.66 at b6.
- **C/D rise in every arm,** from 58/52 to 72–85 / 60–70. The new ontology training is not what
  costs procedure here.

### b8–b16

| b16, seed 0 | B | I1 | I2 | I6 |
|---|---|---|---|---|
| Q2 accuracy (MFS 0.73) | 0.40 | 0.67 | 0.39 | 0.38 |
| Q2 minor-sense accuracy | 0.32 | **0.26** | 0.35 | 0.34 |
| Q2 predicted = MFS | 0.42 | **0.75** | 0.39 | 0.39 |
| Q6a minor-sense accuracy | 0.22 | 0.22 | 0.20 | 0.22 |
| token → own word (cosine) | 0.63 | **0.80** | 0.64 | 0.63 |
| G4a / G4b | 0.69 / 0.79 | 0.69 / 0.80 | 0.67 / 0.72 | 0.71 / 0.81 |
| Q8 token, minor senses (isolated word) | 0.57 (0.52) | 0.51 (0.52) | 0.58 (0.54) | 0.54 (0.50) |
| G2a_T1 / G3a_dom_T1 / G4a_T1 | 0.76 / 0.58 / 0.76 | 0.76 / 0.56 / 0.74 | 0.79 / 0.58 / 0.70 | 0.80 / 0.60 / 0.76 |
| Q1 MRR | 0.032 | **0.054** | 0.042 | 0.036 |
| G1a | 0.95 | **0.99** | 0.95 | 0.95 |
| C / D / G | 84 / 69 / 195 | 77 / 59 / 200 | 80 / 63 / 200 | 83 / 70 / 200 |

**Deficiency diagnosed at b16: I1 has not learned sense discrimination, even on its training
sentences.**
- Measured on SemCor *train* items, I1's minor-sense accuracy is 0.28 (B: 0.33). Its sense loss is
  still 1.43.
- Its overall accuracy rose only by moving toward the most frequent sense.
- Its tokens moved *toward* their word's identity (cosine 0.65 → 0.80).
- The concepts of one word's senses are close: mean definition cosine 0.56.

This is a failure to learn, not to generalize. Three candidate causes:
1. the token representation is dominated by the word's own features, and ±3 tokens of context
   contribute little (tier B: I1+I3);
2. the identity objective still pulls the token to the isolated word, which is one of its
   positives (tier B: I1+I5 moves identity to its own head);
3. capacity (tier B: I1+I4).

**Unexpected gains in I1:** identity (0.99) and unseen definitions (MRR 0.054 against 0.032).
Gold SemCor contexts give words richer use-based representations, even though they are not
sense-specific.
