# UNI01-Q2 — Compositional developmental geometry: registration

Committed before any Q2 measurement. Parent: the canonical state at Q1 closure, `q1_b100`
(digest `85439fbb…`). Q2 continues the same lineage; no new canonical network is created.

## Foundation

Tenenbaum and McCoy, *Linking Rapid Learning to Compositional Structure in Neural Networks:
Evidence from Additive Analogies in Meta-Learned Parameter Spaces*,
[arXiv:2611.17314](https://arxiv.org/abs/2611.17314) (Nov. 2026). This builds on their CogSci 2025
paper *Additive Analogies Reveal Compositional Structure in Neural Network Weights*.

Their reported result, as summarized by the PI: parameter vectors adapted from a common
meta-learned initialization can be recombined additively, θ_{2,6} ≈ θ_{2,5} + θ_{1,6} − θ_{1,5},
into networks that execute functions never directly trained. Analogies *across* independently
meta-learned initializations fail. The researcher has confirmed that the paper exists and what its
abstract says, but has not read the full text or reproduced it.

Three geometries are distinguished in the program:
- **representational**, h = R_θ(x): Q1's probes and paraphrase geometry;
- **computational**, y = F_θ(x): Q1's factorization R → B → C;
- **developmental**, θ_{t+1} = θ_t + Δθ: **Q2**. How movement in parameter space acquires or
  modifies capability, and whether such movements compose.

The authors' cross-initialization failure is consistent with the program's single-lineage rule:
if useful developmental directions are local to an initialization, they are only reusable within
one persistent lineage.

## Phase A — the existing developmental geometry (measurement; nothing is promoted)

From one full snapshot of `q1_b100`, four temporary adaptations are made. Each is 25 Adam
updates at lr 3e-3 on the same training stream, with no dropout curriculum. Only the objective
differs (`terms` in `Reader.step`):

| Adaptation | Objective terms | Targeted metric |
|---|---|---|
| A referential binding | role + type | token-role accuracy on dev C+D |
| B intent recognition | intent | sentence-intent accuracy on dev C+D |
| C numerical grounding | value + value-identity | word-value accuracy, all dev panels |
| D construction invariance | paraphrase triples, training frames only (S14 loss) | S09 novel-frame ratio |

Displacements v_i = θ_i − θ_0 (parameters only; the parent's Adam moments are kept, see below).
Each adaptation is repeated at stream seeds 720, 721 and 722.

## Phase B — composability and interference (measurement)

For every pair (i, j) at seed 720, and for all four together:
1. **Functional interaction residual** on role, value and intent logits over every dev sentence:
   R_ij = F(θ0+vi+vj) − F(θ0+vi) − F(θ0+vj) + F(θ0). It is reported as
   ‖R_ij‖ / (‖F(θ0+vi) − F(θ0)‖ + ‖F(θ0+vj) − F(θ0)‖).
   A small residual means approximate functional additivity over these inputs, not semantic
   correctness.
2. **Gain retention:** for each component, (m_i(θ0+vi+vj) − m_i(θ0)) / (m_i(θ0+vi) − m_i(θ0)).
3. **Preservation:** fraction of incumbent decisions unchanged (panel A, Q0 devA/devB), plus dev
   C, D and G episodes.
4. **Controls:**
   - *joint training*: 25 updates on the union of the two objectives (ordinary gradient training on
     the summed objective);
   - *random direction*: θ0 + vi + r, with r Gaussian, matched to ‖vj‖ per tensor;
   - *trivial additivity*: the same compositions with 1-update adaptations, where first-order
     additivity is expected.
5. **Parameter interference:** cos(vi, vj). **Direction consistency:** cos(v_i at seed 720,
   v_i at seed 721 or 722). **Effective dimensionality:** participation ratio of the singular
   values of the 12 displacement vectors.
6. **Cost:** token-passes of arithmetic composition (0 training beyond the components) versus joint
   training.
7. **Optimizer state:** composed states keep the parent's Adam moments. Compatibility is measured
   by the loss reduction of one subsequent ordinary update from θ0 + vi + vj, compared with the
   same update from each component.

## Predictions (registered)

- P1. With 25 updates, the interaction residual is < 0.2 for pairs whose objectives train mostly
  different output heads (B intent with C value) and larger for pairs that both reshape the shared
  W1/E (A binding with D invariance).
- P2. For low-interaction pairs, the sum retains ≥ 80% of each component's targeted gain.
- P3. 1-update adaptations compose with residual < 0.05 (the trivial first-order control). If
  25-update compositions are about as additive as that, additivity is not evidence of special
  geometry.
- P4. Across seeds, direction consistency exceeds 0.5. Directions are local but reproducible
  within the lineage.

## Phase C — engineering the geometry (registered after inspecting A/B)

Candidate arms (control, replay, arithmetic, projected, meta-learned, hybrid ADS) will be
registered with their own predictions after Phase A/B is inspected. Only a qualified improvement
becomes canonical. Qualification uses the **new sealed suite `q2test`** (`q1/suite.py`), written
before any Q2 measurement from training vocabulary only. Its frames and vocabulary map are
disjoint from Q1's dev and test suites, and it has been audited mechanically, never by running
the reader. The Q1 test suite is spent and is not used.

## Amendment 1 (during Phase A, before any Phase B result was interpreted)

The first Phase A/B pass (kept as `results/phase_ab_uncorrected.json`) was confounded by the
**inherited optimizer state**. Twenty-five updates with *zero* gradient from `q1_b100` move θ by
‖d‖ = 4.73, because Adam keeps applying the parent's moments: m/√v decays slowly. The raw
displacements were dominated by this common drift:
- cos(v, d) = 0.88 (binding), 0.999 (intent), 0.998 (numerical), 0.36 (invariance);
- the objective-specific parts are small for intent and numerical grounding (‖u‖ = 0.20, 0.27).

So pairwise parameter cosines of 0.87–0.998 and cross-seed consistencies of 0.90–0.999 measured
the shared momentum, not the objectives.

Correction: θ_null = 25 zero-gradient updates (same seed). Objective directions are
u_i = θ_i − θ_null. Compositions are θ_null + u_i + u_j, so the drift is counted once; residuals,
retention and controls are taken relative to θ_null. The drift is itself a result: in a persistent
learner, Ω makes the parameter displacement of "an adaptation" depend on history, not only on
the objective. P1–P4 are evaluated on the corrected directions.
