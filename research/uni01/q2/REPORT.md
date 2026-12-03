# UNI01-Q2 — Compositional developmental geometry: Phase A/B and Phase C1–C4 report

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

---

# Phase C (C1–C4): optimizer-aware, preservation-constrained controls

Registered as Amendment 2 before running. Script `phase_c.py`, data `results/phase_c.json`
(CPU 1,328 s). Parent `q1_b100` is unchanged (digest asserted). All numbers are **dev**. Nothing
was promoted, and `q2test` is still sealed. Parent on dev: C/D/G 127/130/197, novel-frame
paraphrase ratio 0.66.

## C1. The optimizer regime decides the displacement

25 updates from the parent per regime. "Inc." is the fraction of incumbent decisions unchanged.

| Objective | Regime | ‖Δ‖ | Targeted metric | Inc. | C / D / G |
|---|---|---|---|---|---|
| A binding | inherited Adam | 5.48 | role C+D 0.9956 | 1.000 | 141 / 141 / 199 |
| | reset m | 4.03 | 0.9938 | 1.000 | 134 / 134 / 199 |
| | reset v | 44,004 | 0.756 | 0.416 | **0 / 0 / 0** |
| | fresh Adam | 5.67 | 0.9892 | 1.000 | 103 / 106 / 200 |
| | SGD (matched lr 39.1) | 31,260 | 0.747 | 0.584 | **0 / 0 / 0** |
| | direct edit (‖δ‖ = fresh) | 5.67 | 0.9733 | 0.999 | 75 / 68 / 179 |
| D invariance | inherited Adam | 12.96 | ratio 0.082 | 0.987 | 74 / 77 / 111 |
| | reset m | 15.34 | 0.067 | 0.977 | 75 / 63 / 56 |
| | reset v | 58,881 | 0.443 | 0.191 | **0 / 0 / 0** |
| | fresh Adam | 8.75 | 0.124 | 0.996 | 60 / 61 / 160 |
| | SGD (matched lr 2.90) | 4.73 | 0.170 | 0.9995 | 67 / 61 / 188 |
| | direct edit | 8.75 | 0.400 | 0.991 | 123 / 123 / 163 |

Direction agreement with fresh Adam (cos):

| | (inherited − drift) | reset m | SGD | direct edit | inherited vs drift |
|---|---|---|---|---|---|
| A | 0.23 | 0.27 | 0.01 | 0.21 | 0.88 |
| D | 0.79 | 0.69 | 0.75 | 0.54 | 0.36 |

Cross-seed consistency (720/721/722) is 0.64–0.67 for A under fresh Adam and 0.84–0.85 for D.
For A under SGD it is about 0, because that run diverged.

**Findings:**
- **Resetting v alone is destructive.** The inherited first moment is divided by a fresh,
  near-zero second moment, which gives steps four orders of magnitude too large. This is a
  property of Adam, not of the objective. Ω's two moments must be reset or kept together.
- **SGD at the registered matched step size diverges for A.** Matching fresh Adam's first-step
  norm needs lr 39 for A, because its gradients are small and anisotropic. For D the same rule
  gives lr 2.9 and a stable run. The SGD arm therefore tests ordinary gradient additivity for D
  only.
- **A's "binding gain" in Phase A was drift-borne.** Under fresh Adam, A *lowers* C/D (127 → 103)
  while its targeted metric barely moves. Its inherited-Adam result (141) is almost all the
  momentum drift: cos(inherited, drift) = 0.88.
- **D is an objective-driven direction.** All non-divergent regimes agree with it at 0.69–0.79,
  and all of them reach a ratio of 0.07–0.17. The single-step direct edit reaches only 0.40 but
  damages episodes far less.

## C1 composition: A+D under three regimes

| Regime | Interaction residual | Joint vs sum cos / rel. distance | Sum C / D / G | Joint C / D / G |
|---|---|---|---|---|
| inherited Adam | 0.028 | 0.991 / 0.135 | 66 / 76 / 105 | 111 / 112 / 146 |
| fresh Adam | 0.056 | 0.876 / **0.483** | 76 / 77 / 171 | 128 / 110 / 185 |
| SGD | — (A diverged) | 0.079 / 1.0 | 0 / 0 / 0 | 82 / 75 / 193 |

## C2. The incumbent-sensitive subspace

The range of J_Pᵀ (role, value and intent logits on 600 incumbent sentences) was sketched with k
random-cotangent VJPs. The sketch cost 1,805,568 token passes (211 s CPU). For scale, one
adaptation run costs 6–14k tokens. The spectrum decays slowly: σ₁…σ₁₀ = 10.5k, 9.6k, 8.8k, 8.0k,
6.8k, 4.6k, 3.5k, 2.5k, 1.6k, 1.0k (unnormalized). The protected outputs are not low-rank in θ.

Fraction of ‖u‖² inside span(Q_k):

| Vector | k = 32 | k = 128 | k = 384 |
|---|---|---|---|
| random (mean of 3) | 0.0002 | 0.0009 | 0.0027 |
| zero-gradient drift | 0.002 | 0.018 | 0.041 |
| u_A (fresh) | 0.004 | 0.026 | 0.068 |
| u_D (fresh) | 0.012 | 0.035 | 0.088 |
| first-order edit A | 0.047 | 0.106 | 0.170 |
| first-order edit D | 0.019 | 0.096 | 0.209 |

## C3. Post-hoc projection δ_safe = (I − Q_k Q_kᵀ) u, applied from the parent

| | k | ‖δ_safe‖/‖u‖ | Targeted metric | Inc. | C / D / G |
|---|---|---|---|---|---|
| D unprojected (fresh) | — | 1 | ratio 0.124 | 0.9964 | 60 / 61 / 160 |
| D | 32 | 0.994 | 0.112 | 0.9992 | **148 / 140 / 181** |
| D | 128 | 0.982 | 0.115 | 0.9995 | 144 / 138 / 182 |
| D | 384 | 0.955 | 0.128 | 1.0000 | 142 / 137 / 188 |
| A unprojected (fresh) | — | 1 | role 0.9892 | 1.000 | 103 / 106 / 200 |
| A | 32 / 128 / 384 | 0.998 / 0.987 / 0.965 | 0.988–0.991 | 1.000 | 103–110 / 103–108 / 200 |

Removing less than 5% of u_D's norm — the part lying in the sensitive subspace — removes
essentially all of its damage. The paraphrase gain is kept (0.66 → 0.11–0.13), and dev C/D
episodes rise *above* the parent (127/130 → 142–148 / 137–140). G falls 197 → 181–188, so the
projection is not cost-free on every panel.

## C4. Projected-gradient training against ordinary training (fresh Adam, Q_384)

| Objective, seed | Projected training: ratio / Inc. / C-D-G | Ordinary fresh Adam: ratio / Inc. / C-D-G |
|---|---|---|
| D 720 | 0.126 / 1.0000 / 142-142-189 | 0.124 / 0.9964 / 60-61-160 |
| D 721 | 0.108 / 1.0000 / 126-127-199 | 0.114 / 0.9950 / 88-75-176 |
| D 722 | 0.120 / 1.0000 / 134-136-199 | 0.122 / 0.9982 / 91-75-187 |
| A 720 | role 0.9880 / 1.0 / 101-102-200 | role 0.9892 / 1.0 / 103-106-200 |
| A 721 | 0.9898 / 1.0 / 108-106-200 | 0.9832 / 1.0 / 87-89-200 |
| A 722 | 0.9900 / 1.0 / 112-109-200 | 0.9924 / 1.0 / 119-120-200 |

## Predictions

| | Prediction | Outcome |
|---|---|---|
| P5 | D: cos(inherited − drift, fresh) > 0.8, A lower | **Narrowly not met** for D (0.788). A is lower (0.23), as predicted. |
| P6 | A+D joint-vs-sum rel. distance ≤ 0.15 under fresh Adam and SGD | **Falsified.** Fresh Adam gives 0.48 (SGD is invalid because A diverged). The near-additivity in Phase B depended on inherited Ω, so it was not a landscape property. |
| P7 | Arithmetic < joint in episodes in every regime | **Holds** in both valid regimes (66/76/105 vs 111/112/146; 76/77/171 vs 128/110/185). |
| P8 | u_D's share in Q_384 > 10× random | **Holds:** 0.088 vs 0.0027 (33×). u_A is 25×; first-order edits are 60–75×. |
| P9 | k = 384 projection: ≥ 50% fewer incumbent changes, ≥ 50% of ratio gain kept | **Holds strongly:** incumbent changes 0.36% → 0.00%, ratio gain kept 99%. Episodes recover. |
| P10 | Projected training keeps more gain than post-hoc, at equal or better preservation | **Not supported.** It is equivalent to post-hoc (ratio 0.108–0.126 vs 0.128; same preservation), and better than ordinary training on every seed. |

## What C1–C4 change

1. **Phase B's composability was partly an optimizer artifact.** With the parent's moments
   removed, joint and arithmetic diverge by 48%. Composition claims for persistent learners must
   specify Ω. The methodology table now has a fourth row backed by a control, not just a caveat.
2. **The S14/Phase-A damage from invariance training is localized.** It lives in a few-percent
   component of the update that overlaps the incumbent Jacobian's range. Removing that component
   first-order keeps the invariance gain and restores — on dev, exceeds — episode competence.
   This is the first intervention in UNI01 that improves paraphrase geometry *without* trading
   away execution, and it does so with a preservation operator rather than more data.
3. **Developmental accessibility estimate, on dev:** with ε ≈ 0 (at most 0.003% of incumbent decisions changed) and a
   budget of 25 updates plus one sketch, D_B for paraphrase convergence is about 0.54 ratio units.
   The price is the sketch: 1.8M token passes, about 130× the adaptation itself. Under the
   accounting rule this is expenditure and must be amortized by reuse (C5) before the method can be
   called economical.
4. **Binding (A) is not developmentally accessible by this route.** No regime, projected or not,
   improves C/D episodes over the parent once drift is excluded.
5. **Caveats.** Everything is on dev constructions, which earlier Q1 work selected against.
   Preservation is first-order and was verified only on the protected panels; G fell. One parent,
   three seeds.

## Proposed next steps (not run; each to be registered first)

- **Q2 qualification on `q2test`.** Candidate: projected-gradient D (fresh Adam, Q_384, 25
  updates, seed 720) from `q1_b100`. Proposed criteria, to be registered before the suite is
  opened:
  - novel-frame paraphrase ratio ≤ 0.3, with absolute paraphrase and meaning distances reported;
  - incumbent decisions unchanged ≥ 0.999;
  - C, D and G episodes each no lower than the parent's on `q2test`;
  - 3 seeds, plus the ordinary-training control and the parent measured once.
  Promotion would follow only if every criterion holds, as a child of `q1_b100` in the same
  lineage.
- **C5, reuse.** Does a Q_k sketched at the parent still protect after further development, or
  must it be refreshed? Measure the protection decay against developmental age, and the cost per
  refresh.
- **C6, meta-learned accessibility.** Only after C5. All meta-training and sketch passes count as
  expenditure.
- **Q3 execution** (registered, not executed). Needs its own sealed suite built before any
  curriculum is run.

---

# C5 — persistent developmental geometry (Amendment 3)

Supervision log, with one entry per boundary: `C5_SUPERVISION.md`. Data: `results/c5/b0–b4.json`
and `results/c5/sketch_stability.json`. Runner: `c5.py`, one boundary per invocation. All numbers
are **dev**. `q2test` is sealed, and `q1_b100` is canonical and unchanged (digest asserted at every
boundary).

## Correction to Phase C

Phase C reported that projection "keeps the paraphrase gain". Measured in absolute terms, it does
not. On novel frames the paraphrase distance *rises*, from 0.0099 at the parent to 0.0109 projected
and 0.0186 ordinary. Meaning-change distances grow 4–12×, and that is what lowers the ratio. This
repeats the S14 failure the methodology table already warns about. The ratio was reported without
its parts, and the instrument was mine. The G regression also contradicts the claim of "no
competence loss".

## The trajectory

Every arm starts from `q1_b100` and runs four interventions of 25 fresh-Adam updates each:
D (seed 720), A (721), D (722), A (723). Each cell is C+D episodes / G episodes; the parent is
257 / 197.

| Arm | b1 (D) | b2 (A) | b3 (D) | b4 (A) | Inc. vs parent at b4 | Protection passes (total) |
|---|---|---|---|---|---|---|
| A ordinary | 121 / 160 | 230 / 195 | **3 / 115** | 244 / 172 | 0.9912 | 0 |
| B reuse U_0 | 284 / 189 | 229 / 200 | 146 / 194 | 213 / 199 | 0.9996 | 1.81M |
| C recompute every boundary | 284 / 189 | 221 / 199 | **203 / 195** | 251 / 200 | 0.9990 | 7.22M |
| D adaptive (never triggered) | = B | = B | = B | = B | 0.9996 | 2.26M |
| E incremental (frequent directions) | 284 / 189 | 233 / 200 | 176 / 194 | 205 / 199 | 0.9994 | 2.71M |
| F random rank 384 | 123 / 161 | 229 / 195 | 3 / 114 | 244 / 172 | 0.9912 | 0 |
| G block-local (reuse) | 270 / 184 | 239 / 200 | 197 / 195 | **257 / 200** | 0.9982 | 1.81M |

Protection passes are counted in token passes: discovery + maintenance + adaptive probes. Each arm
also used 40k training tokens and about 0.87M evaluation passes. Arms B, C and E paid an extra
0.45M passes of diagnostic probes, counted under verification.

## Predictions

| | Prediction | Outcome |
|---|---|---|
| P11 | Protection decays with developmental age | **Partly supported.** U_0's capture falls slowly (0.645 → 0.55–0.58). Behaviourally, reuse falls behind recompute by 57 C+D episodes at b3 and 38 at b4. The overlap part is **untestable**: two independent sketches of the *same* state overlap at only 0.35, the same as U_0 vs U_t (0.31–0.33). |
| P12 | Reuse within 0.002 of recompute on Inc., at a quarter of the discovery cost | **Holds as registered:** largest gap 0.0006, cost 1.81M vs 7.22M. **But the registered metric was too coarse.** Reuse loses up to 57 episodes on unprotected dev capabilities. |
| P13 | Random subspace ≈ ordinary training | **Holds** at every boundary (largest Inc. gap 0.0002; episodes within 2). |
| P14 | Incremental within 0.001 of recompute on Inc., at ≤ 1/3 of its passes | **Not met.** At b3, Inc. was 0.9978 vs 0.9990. Its passes were 1/6 of recompute's maintenance. |
| P15 | Rank: k = 32 gives ≥ 90% of k = 384's C/D recovery; k = 4 gives < 50% | **Holds** (102%; 42%). |
| P16 | Protecting extrapolation-type sentences restores G ≥ 195 with ratio ≤ 0.2 | **Holds.** G 197, ratio 0.13. But the C/D gain over the parent disappears (129/133). |
| P17 | No arm is net economical within four interventions; B cheaper than C | **Holds.** Per intervention, protection costs 45× (B, G) to 180× (C) one ordinary training run. With evaluation included, about 3× to 9× the ordinary lifecycle. |

## What C5 establishes

1. **Protection matters most when interventions compound.** A single invariance intervention
   damages competence moderately. A second one, after binding, collapses unprotected learners
   (C+D 257 → 3). Jacobian-based protection keeps 146–203 episodes, and a random subspace of the
   same rank keeps none.
2. **The incumbent-sensitive subspace is not well estimated by a randomized rank-384 sketch.**
   The spectrum decays slowly. A sketch captures 65% of the probe energy and disagrees with an
   independent sketch on two-thirds of its directions. "Stored geometry" is therefore an
   approximation that differs from run to run. The behaviourally relevant part of it is what
   decays (P11), not its overall energy capture.
3. **Recomputing is the most protective and the most expensive. Block-local reuse is the most
   economical.** With no maintenance, the block-local arm ends at the parent's C+D with G 200, at a
   lower incumbent stability (0.9982). Per-tensor locality looks like a better inductive bias than
   a dense subspace whose top directions are unstable. This is the first concrete pointer toward
   the dependency-local protection the review asks for. It is a parameter-locality proxy and is
   untested as a dependency method.
4. **Capture of random probes is the wrong maintenance signal.** Arm D never recomputed, although
   reuse fell far behind recompute.
5. **The protected set defines what is preserved, and nothing else.** Preservation was tracked on
   600 training-stream sentences. Dev C/D and G moved independently of it. G is preserved only
   when extrapolation-type sentences are protected (P16).
6. **Economics.** No arm pays for itself within four interventions. The levers C5 identified:
   - lower rank: k = 32 suffices for C/D at about a twelfth of the sketch cost;
   - sparse storage: 10% of the entries, equal performance;
   - block-local reuse: no maintenance.
   None of these has been tested over a full trajectory.

## Qualification status

No candidate meets the registered `q2test` prerequisites. Every arm's absolute paraphrase distance
is above the parent's (0.0126–0.0141 at b4, against 0.0099), and none reaches both C ≥ 127 and
D ≥ 130. `q2test` stays sealed.

## Proposed next (not run; each to be registered first)

- **C5b, protection maintenance with a behavioural trigger.** Re-sketch when a small, sealed-off
  behavioural probe degrades, not when random-probe capture does. Test it against the block-local,
  rank-32 and sparse variants over the same four-intervention trajectory and three stream seeds.
- **What to protect.** Protected sets defined by computational kind (extrapolation, composition
  depth, recently acquired capabilities) instead of by examples. This is the EDI and dependency
  link, and it is where Q3's identifiability work and C5's preservation work meet.
- **The invariance objective itself.** It separates meanings rather than bringing paraphrases
  together. A loss on the absolute paraphrase distance, with the meaning distance held fixed, is a
  prerequisite for any `q2test` candidate.
- **C6** stays deferred, and the `q2test` opening with it.
