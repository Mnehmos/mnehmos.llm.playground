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

## Amendment 2: Phase C1–C4 (after the review of Phase A/B; before any Phase C run)

Parent `q1_b100`. Objectives: **A binding** (role + type) and **D invariance** (paraphrase
triples). These are the only objectives with non-negligible directions in Phase A. The
optimizer is implemented outside `Reader.step` (gradients from `step(lr=0)` with Ω restored), so
that each regime controls (m, v, t_m, t_v) exactly. Seeds: 720 throughout, plus 721 and 722 where
stated. `methodology` refers to `METHODOLOGY.md`.

**C1 — isolate parameter adaptation from optimizer history.** For A and for D, 25 updates under
each regime:
- R1 zero gradient with inherited Ω;
- R2 inherited Adam (the Phase A run);
- R3 reset m;
- R4 reset v (with its own bias counter);
- R5 fresh Adam (both reset);
- R6 SGD without momentum, with lr chosen so that its first-step norm equals R5's first step;
- R7 first-order direct edit: one step −c·∇L at the parent, ‖δ‖ = ‖Δ_R5‖.

Per regime, measure: ‖Δ‖; the targeted metric; incumbent decisions unchanged; dev C/D/G
episodes. For A+D under R5 and R6, measure the interaction residual, the joint-versus-sum
distance, and episodes for both the sum and the joint run. R5 and R6 are repeated at seeds 721
and 722 for direction consistency.

**C2 — incumbent-sensitive directions.** Protected outputs P are the role, value and intent logits
on 600 incumbent sentences (panel A, Q0 devA/devB, training stream). The range of J_Pᵀ is sketched
with k random-cotangent VJPs, k ∈ {32, 128, 384}, and orthonormalized to Q_k. Report the sketch's
singular spectrum, and the fraction of ‖u‖² inside span(Q_k) for u_A, u_D (R5), the R1 drift, and
random vectors.

**C3 — projection.** δ_safe = (I − Q_k Q_kᵀ) u, the sketch approximation of (I − J_P⁺ J_P) u on
the top-k sensitive subspace. Report target retention, incumbent changes and episodes per k.
This is first-order preservation only; every finite step is verified.

**C4 — direct edit, post-hoc projection, projected-gradient training and ordinary training,
compared.** Projected-gradient training is fresh Adam whose every update is projected with Q_384,
seeds 720–722. The cost of the sketch is counted in token passes.

**Predictions:**
- P5. For D, the inherited-Adam objective direction (R2 − R1) aligns with fresh Adam (R5),
  cos > 0.8. For A, the alignment is lower.
- P6. Under R5 and R6, A+D joint-versus-sum relative distance ≤ 0.15. Near-linearity is a property
  of the landscape, not of Adam, so composition offers no advantage over joint training.
- P7. A+D arithmetic gives fewer C/D/G episodes than joint training in every regime.
- P8. ‖Q_384 Q_384ᵀ u_D‖² / ‖u_D‖² exceeds the same fraction for random vectors (≈ 384/145,880)
  by more than 10×. Learned harmful directions concentrate in the sensitive subspace.
- P9. Post-hoc projection of u_D at k = 384 reduces incumbent decision changes by ≥ 50% and keeps
  ≥ 50% of the paraphrase-ratio gain.
- P10. Projected-gradient training keeps more target gain than post-hoc projection at equal or
  better preservation.

C5 (reuse of directions as the network develops) and C6 (meta-learning developmental
accessibility, with all expenditure counted) will be registered after C1–C4 are inspected.

## Amendment 3 — C5: persistent developmental geometry (registered 2026-12-03, before execution)

**Correction to the Phase C report.** The Phase C report called projected invariance "an
improvement without trading away execution". That is wrong. Dev panel G regressed (197 → 181–188),
and unchanged decisions on the 600 protected sentences do not establish preservation outside
that set. Phase C showed that a small component of an update (under 5% of its norm) can carry
most of its functional interference, so parameter-space magnitude is a poor measure of
computational importance. Nothing more.

**Question.** Can incumbent-sensitive directions be discovered once, stored compactly and reused
across later developmental interventions at a net economic advantage? How fast does U_t, the
estimated sensitive subspace at state S_t, become obsolete?

**Trajectory.** Every arm starts from `q1_b100` and runs four interventions of 25 updates each.
Each intervention starts with fresh Adam, which is the C4 operator. All states are temporary;
none becomes canonical.

| Boundary | Intervention | Stream seed |
|---|---|---|
| b1 | D invariance (pair) | 720 |
| b2 | A binding (role + type) | 721 |
| b3 | D invariance | 722 |
| b4 | A binding | 723 |

The protected outputs P are fixed throughout: the role, value and intent logits on the C2
protected set (600 training-stream sentences, generator seed 4243). U_t is re-estimated on that
same set at the current state.

**Arms** (rank 384 unless stated):

| Arm | Protection |
|---|---|
| C5-A | ordinary training (no projection) |
| C5-B | reuse U_0, sketched at the parent, at every boundary |
| C5-C | recompute U_t at the start of every boundary (384 VJPs each) |
| C5-D | adaptive: at each boundary, 32 probe VJPs at S_t. Recompute if their energy captured by the current U falls below 0.8 × the capture measured at the U's discovery |
| C5-E | incremental: at each boundary, 64 new VJPs at S_t merged with the old basis by a frequent-directions update (equal weight to old and new sketch energy), truncated to 384 |
| C5-F | random orthonormal subspace of rank 384 |
| C5-G | block-local: per-parameter-tensor bases from the parent sketch, with the 384 total rank split across tensors in proportion to their sketch energy. This is a parameter-locality proxy only; EDI dependency-level protection is not implemented here |

**Geometry measures (b0, from the parent):**
- **Rank sweep.** Projected D training (seed 720) with k ∈ {4, 8, 16, 32, 64, 128, 384}, nested
  from the parent sketch.
- **Sparse basis.** The rank-384 basis with each column keeping its 10% largest-magnitude entries,
  then re-orthonormalized.
- **G diagnosis.** G episodes broken down by kind (simple6: multipliers 6–9; comp5: call depth 5)
  for the parent, ordinary D and projected D.
- **G protection test.** Protected set augmented with 300 extrapolation-type sentences: training
  frames, multipliers 6–9 and depth-5 composition, with training-pool names (offset 2000) and
  generator seed 77,000, disjoint from dev panel G's held names. Sketched at k = 384, then projected
  D training.
- **Not run in C5:** activation-level protection and dependency-level (EDI) protection. Both are
  noted for C5b.

**Per-boundary measures, per arm:**
- C/D/G episodes, with G split by kind;
- role accuracy;
- novel-frame paraphrase ratio **with its numerator and denominator in absolute terms**
  (paraphrase distance train→novel; value and operation change distances);
- incumbent decisions unchanged against the parent and against the previous boundary.

For arms B and C, also measured at each boundary:
- the captured fraction of 32 fresh probe VJPs, for U_0 and for the current U;
- principal-angle overlaps (mean cos²) between U_0, U_{t−1} and U_t, from C's recomputations.

**Expenditure, per arm and in total:**
- training tokens;
- sketch and probe token passes;
- evaluation token passes;
- CPU seconds by category.

Lifecycle cost = discovery + training + projection + verification + repair. Rejected and diverged
runs are counted.

**Supervision.** The runner executes one boundary at a time. I inspect each boundary's results and
record them in `C5_SUPERVISION.md` before starting the next. The only registered intervention is
to stop an arm whose incumbent-unchanged fraction (against the parent) falls below 0.90, or whose
parameters become non-finite. No other mid-run changes.

**Predictions:**
- P11. Protection decays. U_0's captured probe energy falls with developmental age, and the
  U_0–U_t overlap at b4 is lower than at b1.
- P12. Reuse is nearly sufficient. Arm B's incumbent-unchanged stays within 0.002 of arm C's at
  every boundary, at a quarter of C's discovery cost.
- P13. A random subspace (F) protects no better than ordinary training (A): within 0.002 on
  incumbent-unchanged.
- P14. Incremental maintenance (E) matches C's preservation within 0.001, at ≤ 1/3 of C's sketch
  passes.
- P15. Rank. In the b0 sweep, k = 32 already gives ≥ 90% of k = 384's C/D episode recovery over
  ordinary training, and k = 4 gives < 50%.
- P16. G. The G regression comes from unprotected extrapolation. Protecting extrapolation-type
  sentences gives G ≥ 195 with novel ratio ≤ 0.2.
- P17. Economics. No arm is net economical within four interventions: lifecycle cost per
  intervention exceeds ordinary training's by ≥ 10×. Arm B's is lower than arm C's.

**Development prerequisites for opening `q2test`.** A candidate must meet all of these on dev at
three seeds:
- novel ratio ≤ 0.3, with the absolute paraphrase distance also lower than the parent's;
- incumbent unchanged ≥ 0.999;
- C, D and G episodes each ≥ the parent's (127 / 130 / 197).

Only then are qualification criteria registered and the suite opened. C6 waits for C5.

## Amendment 4 — C5b: economical structural preservation (registered 2026-12-03; supporting study, runs after Q3 boundaries, never ahead of them)

**Question.** Is it cheaper to organize computation so that interference does not arise in the
first place than to discover interference afterwards and project it out?

**Trajectory.** The same as C5 (D, A, D, A from `q1_b100`; 25 fresh-Adam updates each), with
stream seeds 720–723 and two more replicates (1720–1723, 2720–2723). Arms:

| Arm | Mechanism | Kind |
|---|---|---|
| G1 | dense global rank 384, recomputed every boundary (the C5 arm C reference) | discover |
| G2 | rank-32 protection, recomputed every boundary (32 VJPs) | discover, cheap |
| G3 | sparse block-local: C5's block-local bases kept at their 10% largest entries | discover, reuse |
| G4 | explicitly separated pathway: each intervention trains only a fresh low-rank residual adapter (rank 8 on W1 and on the output heads), with the incumbent parameters frozen. Adapters from earlier interventions are kept frozen | organize |
| G5 | protected residual subspace: incumbent parameters may move only within the complement of the parent's block-local subspace; the new capability is learned in the residual. **This is a provisional operationalization.** The Phase VII protected-residual-subspace documents are not in this repository, and G5 will be re-registered if they define it differently | organize |
| G6 | behaviour-triggered maintenance: block-local reuse, re-sketched when a 60-sentence dev behavioural probe (disjoint from every reported panel) drops by ≥ 2% | discover, adaptive |

**Measures.** The same as C5, plus:
- for each protected-set preservation figure, at least one *unprotected* capability panel;
- parameters trained per intervention.

**Predictions:**
- C5b-P1. G4 (separated pathways) ends with incumbent-unchanged ≥ every discover-arm, and C+D
  within 20 episodes of G1, with zero protection passes.
- C5b-P2. G2 is within 20 C+D episodes of G1, at ≤ 1/10 of its passes.
- C5b-P3. G6 recomputes at least once during the trajectory and ends within 20 C+D episodes of G1.
