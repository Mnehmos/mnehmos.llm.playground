# UNI01-Q2 — Compositional developmental geometry: Phase A/B report

[Registration](REGISTRATION.md), with Amendment 1. Parent: `q1_b100`, which is unchanged
(digest verified after the run). Everything here is measurement on temporary states. Nothing was
promoted, and the sealed `q2test` suite has not been touched. Data: `results/phase_ab.json`,
`results/phase_b_joint_vs_sum.json`, and the confounded first pass
`results/phase_ab_uncorrected.json`.

## 1. First finding: developmental displacement in a persistent learner includes inherited momentum

Twenty-five Adam updates with **zero gradient** from `q1_b100` move the parameters by ‖d‖ = 4.73,
because the parent's moments keep being applied. Measured against the parent, this drift was
almost all of the "intent" and "numerical" adaptations (cos 0.999 and 0.998), and 88% of the
binding one. It produced spurious pairwise cosines of 0.87–0.998 and spurious cross-seed
consistency of 0.90–0.999.

The drift is not inert. On its own it moves dev C 127 → 133 and D 130 → 136.
- Developmental state Ω has its own momentum.
- The same objective started from the same θ with different Ω yields a different displacement.
- Any parameter-arithmetic method in a persistent learner has to separate the objective's
  direction from the history's. All results below use u_i = θ_i − θ_null.

The meta-learning setting in Tenenbaum and McCoy does not have this issue, because each adaptation
starts from one shared initialization with no accumulated optimizer history.

## 2. Phase A: the four directions

| Adaptation (25 updates) | ‖u‖ | Effect on its targeted metric (vs θ_null) | Dev C / D / G episodes |
|---|---|---|---|
| null (momentum only) | — | — | 133 / 136 / 198 |
| A binding (role + type) | 2.61 | role accuracy C+D 0.9948 → 0.9956 | 141 / 141 / 199 |
| B intent | 0.20 | intent C+D 0.9635 → 0.9635 (none) | 132 / 135 / 198 |
| C numerical (value) | 0.27 | word-value accuracy 0.9872 → 0.9889 | 132 / 136 / 198 |
| D invariance (paraphrase triples) | 12.09 | novel-frame ratio 0.70 → 0.08 | 74 / 77 / 111 |

- **Intent and value training on the training distribution barely move the network.** Their
  losses there are already near zero. This is the same obstruction S07 met: in-distribution
  objectives cannot reach errors that occur only off distribution.
- **D is the only large direction**, and as in S14 it damages episode competence.
- **The four unit directions are almost orthogonal:** effective dimensionality 3.97 of 4.

## 3. Phase B: do they compose?

| Pair | Interaction residual (25 updates) | 1-update control | cos(u_i, u_j) | Joint training vs arithmetic sum: cos / relative distance |
|---|---|---|---|---|
| A+B | 0.0028 | 0.00001 | 0.02 | 1.000 / 0.009 |
| A+C | 0.0019 | 0.00009 | −0.26 | 0.998 / 0.060 |
| A+D | **0.0283** | 0.00065 | 0.02 | 0.991 / 0.135 |
| B+C | 0.0007 | 0.00001 | 0.00 | 1.000 / 0.002 |
| B+D | 0.0080 | 0.00004 | 0.00 | 0.993 / 0.115 |
| C+D | 0.0015 | 0.00002 | 0.00 | 1.000 / 0.012 |

The residual is ‖F(θ+u_i+u_j) − F(θ+u_i) − F(θ+u_j) + F(θ)‖, normalized by the two components'
functional changes, over all role, value and intent logits on dev.

**Predictions:**
- **P1 holds.** Every interaction residual is below 0.03, and the largest is A+D, the two
  objectives that both reshape W1 and E.
- **P3 holds, and it qualifies P1.** 1-update compositions are additive to about 10⁻⁵.
  25-update compositions are 30–100× less additive but still nearly additive in absolute terms.
- **P2 is uninformative.** Retention ratios are unstable where the component gain is tiny (B, C).
  For A+C, retention is 0.88 and 1.17. For A+D, the binding gain is erased, because D's damage
  dominates.
- **P4 partly holds.** Cross-seed consistency of u is 0.61–0.93 for A, 0.47–0.71 for B,
  0.36–0.94 for C and about 0.88 for D. Strong objectives have reproducible directions; weak ones
  are mostly noise.

**Controls:**
- **Ordinary gradient additivity explains most of it.** Training on the summed objective lands
  almost exactly on the arithmetic sum (cos ≥ 0.99). At this scale the learner is in a near-linear
  regime in which *any* method composes. So these data are **not** evidence of special
  compositional geometry of the kind the paper reports.
- **Random direction.** A random vector of the same per-tensor norm as u_j preserves component i
  fully (retention 1.0) and changes nothing else. A random step of norm 12 leaves every incumbent
  decision unchanged, whereas u_D, of the same norm, changes 1.3% of them and halves C/D episodes.
  The network is flat in random directions, and sensitivity is concentrated along learned ones.
- **Where it matters, arithmetic is worse than joint training.** For A+D, arithmetic gives C/D/G
  66/76/105 and joint training 111/112/146, although the parameter states differ by only 13%.
  Episode competence is far more sensitive than logits.

**Cost.** Arithmetic composition needs the two component runs (12,888 tokens for A+B). Joint
training needs one run (6,444). Composition is only economical when components are *reused* many
times, which is the developmental-memory argument and is not yet tested here.

## 4. What this means for the program

- The review's hypothesis, a reusable vocabulary of developmental directions, needs *large,
  specific* directions. In this learner only two objectives produce them (binding, invariance),
  and they interfere.
- The paper obtains composable large directions from **meta-learned** initializations. Our state
  was not optimized for that, and its in-distribution objectives are saturated. The paper's
  comparison of random against meta-learned initialization (F 0.06 → 1.00, as reported) suggests
  this difference is decisive.
- **Persistent learners carry Ω.** Composition must be defined relative to the momentum-only
  trajectory, and Ω itself is a developmental direction: it improved dev C/D by 6 episodes for
  free.

## 5. Proposed Phase C (to be registered with predictions before running)

1. **Meta-learned arm.** First-order MAML or Reptile over task families defined from *training*
   frames: re-mapped value words and alternative step orders. Measure whether the post-meta state
   yields larger, reproducible, composable directions than the current state at matched
   expenditure, with the meta-training cost counted.
2. **Projected arm.** u_D projected away from the incumbent-sensitive subspace (top singular
   directions of the incumbent-decision Jacobian). Test whether invariance can be kept without the
   episode loss S14 and Phase A showed.
3. **Ω-aware arithmetic.** Composition with explicit handling of inherited momentum: reset,
   carried or recombined moments.
4. Controls: conventional training, replay, and plain arithmetic, all from the same parent.
   Qualification on `q2test` only.
