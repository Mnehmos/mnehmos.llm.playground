# UNI01-ANLU Amendment 9 (revised): report

Registration: `REGISTRATION_A9.md`, §0–7, plus amendments A9.1 (§8), A9.2 (§9) and A9.3 (§10), each
registered before the runs it governed. Boundary-by-boundary record: `SUPERVISION_A9.md`. All
numbers are dev. The v2 test splits and the Stage O test splits stayed sealed. `q1_b100` stayed
canonical, with its digest asserted at every boundary. `anlu_o_b068` is the shared start; no state
was promoted.

## 1. What was asked

The aim was reusable conceptual representations rather than word–definition associations. Lexical
identity, conceptual identity, contextual interpretation, functional typing and conceptual
relationships were to be kept separate. Polysemy and contextual sense discrimination were to start
at once. Six interventions were to be registered and qualified independently, against correct,
shuffled, frozen and conventional controls at matched expenditure. Competence was to be measured
without the supplied labels, with causal participation established rather than geometry alone.

## 2. What was built

| Component | File | Contents |
|---|---|---|
| Dictionary v2 | `lexicon2.py`, `data/dictionary2.json` | T2 vocabulary; SemCor sense-tagged contexts; antonyms, parts, attributes; held-out definitions for 505 concepts; compositions; counterfactual transfer items. Test digests are in `SEALED.json`. |
| Factorized learner | `onto2.py` | Function-preserving insertion of the K-extension (I3), side capacity (I4), separate lexical head (I5), concept-level relation module (I2), distillation (I6), conventional head (C-conv), within-word sense contrast and balanced sampling (I7, A9.2). Every path is gradient-checked (`tests/gradcheck_a9.py`, worst relative error 1e-5). |
| Qualification instruments | `a9qual.py` | Q1 unseen definitions, Q2 contextual sense selection with a context-ablation causal test, Q3 properties including inherited ones, Q5 reversed relations, Q6a counterfactual sense transfer, Q6c definition counterfactuals (genus ablation and substitution), Q7 compositions, Q8 sense-conditioned hierarchy from a token in context. A9.1 added a coarse/fine split; A9.3 added a cross-POS / same-POS split. |
| Runners | `run_a9.py`, `run_a9p2.py` | Screen; cumulative lineage with O′ gates, scaffold and objective withdrawal, stall rule, head refit, and Claim 2 analysis. |

## 3. Screen (phase 1 and A9.2): no intervention qualifies

Each arm ran 16 boundaries of 25 updates, 2 seeds, from `anlu_o_b068`. Qualification needed the
registered target at b16, as the mean of both seeds with both seeds in the same direction, plus the
no-harm constraints.

| Arm | Registered target | Mean result | Decision |
|---|---|---|---|
| I1 SemCor contexts | Q2 minor +0.10, Q6a minor +0.05 | Q2 minor −0.075; choices collapse to the MFS (predicted = MFS 0.75) | not qualified |
| I2 concept relation module | G4a +0.05, Q8 token minor +0.05 | G4a −0.023, Q8 +0.035; T1 hierarchy −0.054 (harm) | not qualified |
| I6 distillation | T1 retention +0.03 | +0.008 | not qualified |
| I1+I3 K = 6 | Q2 or Q6a minor +0.03 | +0.000 / −0.038; C+D harm | not qualified |
| I1+I4 H2 = 64 | any of five | all within ±0.01 | not qualified |
| I1+I5 factor | Q2 minor +0.03 | +0.004 | not qualified |
| I7 within-word contrast | Q2 coarse +0.05, minor +0.03 | −0.006 / +0.021; T1 definitions −0.057 (harm) | not qualified |
| I1+I7 | same | +0.051 (+0.089, +0.013) / +0.017; T1 definitions −0.077 (harm) | not qualified |
| I1+I7+bal | Q2 coarse +0.05, accuracy ≥ −0.05 | +0.063 (seeds −0.025, +0.152); accuracy −0.259 | not qualified |

**Why sense discrimination failed.** Three causes were diagnosed, each from data at the time:
1. **The objective did not ask for sense choice** (§9.1). The sense InfoNCE contrasted each token
   with about 250 candidates, of which about 3 were its own word's other senses. It taught *which
   word*, and tokens drifted toward word identity (cosine 0.65 → 0.80 under I1). The within-word
   contrast fixed the objective, but gained only about 0.02.
2. **SemCor's frequency imbalance teaches the prior.** With balanced sampling the prior goes, and
   overall accuracy goes with it.
3. **The available evidence is weak.** A learner-free kNN on context overlap adds +0.017 over the
   MFS. No checkpoint's context evidence, combined with the prior, adds more than +0.013
   (`tests/diag_prior_context.py`). Fine distinctions (71 % of minor items) stay at or below chance
   in every arm. The median word has 37 SemCor training sentences.

## 4. Phase 2: lineage L = B and its controls

All four arms started from `anlu_o_b068` with the same updates and the same replay (64 canonical
sentences per update). C-conv ran masked-word prediction on the same text, with 1,063 sentences per
update. That matches L's multi-token encodings at b1.

| Arm | Stopped | Updates | Objective items |
|---|---|---|---|
| L | b41, by the registered stall rule | 1,025 | 623,200 |
| C-shuffle | b11, stall | 275 | 167,200 |
| C-frozen | b16, stall | 400 | 243,200 |
| C-conv | b41, at L's length | 1,025 | 1,089,575 |

Every arm also used 65,600 replay sentences over those updates. G stayed between 191 and 200
throughout, and the incumbent was unchanged.

**Matched-boundary comparison** (native heads; † = head refit with the trunk frozen):

| | L b11 | C-shuffle b11 | L b16 | C-frozen b16 | C-frozen b16 † | C-conv b16 † | L b32 † | C-conv b32 † | L b41 | C-conv b41 |
|---|---|---|---|---|---|---|---|---|---|---|
| G2a definitions | 0.58 | **0.01** | 0.65 | 0.39 | 0.39 | 0.38 | **0.86** | 0.25 | **0.89** | 0.03 |
| Q1 MRR (unseen definitions) | 0.028 | 0.006 | 0.032 | 0.020 | 0.017 | 0.019 | 0.031 | 0.019 | 0.039 | 0.009 |
| G3a_dom synonymy | 0.27 | 0.24 | 0.31 | 0.26 | 0.28 | 0.24 | 0.42 | 0.23 | 0.48 | 0.17 |
| G4a / G4b hierarchy | 0.68 / 0.79 | 0.57 / 0.61 | 0.69 / 0.79 | 0.68 / 0.77 | 0.67 / 0.77 | 0.66 / 0.75 | 0.70 / 0.82 | 0.65 / 0.73 | 0.71 / 0.82 | 0.61 / 0.63 |
| Q6c substitution follows | 0.83 | 0.56 | 0.88 | 0.80 | 0.79 | 0.79 | 0.87 | 0.73 | 0.85 | 0.75 |
| Q7 head AUC | 0.63 | 0.50 | 0.65 | 0.60 | 0.60 | 0.58 | 0.68 | 0.57 | 0.67 | 0.55 |
| G2a / G3a_dom on T1 | 0.73 / 0.57 | 0.01 / 0.50 | 0.76 / 0.58 | 0.72 / 0.65 | — | — | — | — | 0.91 / 0.65 | 0.05 / 0.34 |

### Findings

1. **Definition knowledge in L is semantic, internal to the trunk, and causal.**
   - **Shuffled definitions teach none of it.** C-shuffle reaches G2a 0.01, Q6c 0.56 and Q7 0.50.
   - **A frozen trunk cannot acquire it.** C-frozen stays at G2a 0.39, and refitting its heads gives
     0.39.
   - **Conventional training on the same text, at matched updates and more items, erodes it.** After
     refitting C-conv's heads, G2a falls from 0.51 at b0 to 0.38 at b16 and 0.25 at b32.
   - **L's trunk keeps improving.** Its refit reaches 0.86 at b32.
   - **What carries the definition is where substitution points.** Substituting a definition's genus
     moves L's representation to follow it at 0.85–0.88 (C-shuffle 0.56).
2. **Generalization to unseen definitions is real but small.** Q1 MRR is 0.039 against chance
   0.003 and C-shuffle 0.006. Top-10 never exceeded 0.09; the gate is 0.15.
3. **Hierarchy barely moved:** G4a 0.62 → 0.71 against a gate of 0.85. The original Stage O
   deficiency (O4) persists.
4. **No contextual sense competence was established.**
   - **The A9.1 coarse gate measures part of speech.** 74 % of Q2's coarse items and 89 % of Q6a's
     are cross-POS, and C-shuffle matched or beat L on them.
   - **On same-POS items (A9.3), L never exceeds C-shuffle:** Q2 0.26 against 0.32 at b11, n = 31.
5. **Claim 2 (ANLU's geometric signature of novel versus incoherent composition) is not supported.**
   - Novel against incoherent separates at AUC 0.45–0.64 in every arm, controls included. The
     largest separations are norm effects.
   - Known against novel separates by norm, a one-word versus two-word artifact.
6. **The scaffold was never withdrawn.** G1c unscaffolded peaked at 0.89, against the 0.90 needed.
   No relation objective reached its S3 withdrawal gate.

## 5. Predictions

| | Prediction | Outcome |
|---|---|---|
| A9-P1 | I1 qualifies | **refuted** |
| A9-P2 | I2 qualifies on Q8 | **refuted** (+0.035 against +0.05; T1 harm) |
| A9-P3 | I3 qualifies | **refuted** |
| A9-P4 | I4 does not qualify; may protect C/D | **held**; the corollary did not (C+D ×0.94) |
| A9-P5 | I5 qualifies | **refuted** |
| A9-P6 | I6 qualifies on retention | **refuted** (+0.008) |
| A9-P7 | Q1 is the last gate; C-shuffle fails Q1, G4 and Q6c; C-conv fails Q1, Q6c and Q8; C-frozen fails sense | **mostly held.** Q1 never passed. C-shuffle and C-conv failed as predicted. C-frozen's sense failure is uninterpretable because of the POS confound. Not held: C-conv did not learn synonymy-like geometry (refit G3a_dom 0.24 at b16, 0.23 at b32) |
| A9-P8 | G ≥ 190 throughout; C/D do not recover | **held** (G 191–200; C/D 82/71 at b41 against 58/52 at b0, up but far from 127/130) |
| A9-P9 | I7 qualifies | **refuted** |
| A9-P10 | balancing raises coarse, costs accuracy, qualifies only within 0.05 | **held** (not qualified) |
| A9-P11 | fine minor accuracy below 0.35 everywhere | **held** |

## 6. Interpretation

**What the dictionary-first route has shown with this learner.**
- **It produces definition-grounded structure.** That structure lives in the trunk, needs the
  correct definitions, cannot be acquired by heads alone, and is eroded rather than built by
  conventional masked-word training on the same text.
- **That is the comprehension-versus-association contrast the controls were designed to detect.**
  On definition content, it comes out on the side of comprehension.
- **Two qualifications:**
  - the generalizing part, unseen definitions, is small;
  - the relational part, hierarchy, is weak.

**Contextual sense.**
- **No intervention produced sense discrimination beyond the frequency prior.** That covers receptive
  field, capacity, factorization, relation parameterization, distillation, a corrected objective,
  and balanced sampling, across 10 arms × 2 seeds.
- **The instruments themselves were part of the problem:**
  - the original gates mixed coarse distinctions with fine ones that annotators dispute;
  - the coarse gate mostly measured part of speech.
- **The present evidence points to data rather than architecture:** about 37 sentences per word, and
  a learner-free reference that also cannot beat the prior.

**Grounded conversational generation is not addressed by anything here.** Concept retrieval,
hierarchy and sense benchmarks were not allowed to stand in for it. The learner has no generative
pathway yet, and none was claimed.

## 7. What a next amendment would need

These are proposals only; nothing is registered.
1. **Sense data at a scale where a learner-free reference beats the MFS by a margin.**
   - **Option:** gloss-and-example corpora per sense (WordNet examples plus SemCor plus OMSTI-style
     sources), only where available offline.
   - **Gate:** on same-POS items, measured relative to a shuffle control (A9.3 §10.3).
2. **Hierarchy as the remaining O4 deficiency.** Use a hierarchy objective that the head refit shows
   to be trunk-carried, and gate it on held-out direct is-a with C-shuffle as reference.
3. **A generative pathway.** It should read from the trunk representations that L has shown to be
   definition-grounded, so that grounded generation can be tested against the same controls.
4. **The original ANLU papers.** They are still not in the repository. The owner is asked to add
   them to `research/anlu/papers/`; this report relies on the repository's summaries of them.
