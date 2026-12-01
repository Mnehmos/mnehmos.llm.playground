# 68 — CIE Universal-03, Stage 1 results: preventive supervision, dense monitoring, validated diagnostics, optimizer state and functional matching

**Registration.** Doc 67, committed before any outcome was computed (commit `989a77c`). Part A, the corrections to
Universal-02, is in doc 66 §66.7.

**Code.** `sci/u3.py`, `sci/u3_match.py`, `sci/u3_report.py`.

**Data.** `runs/u3/` holds the manifest, 180 diagnostic test networks, 422 development runs, 18 matching records,
predictors and analyses. The compact package is `runs/u3/U3_stage1_compact.zip`, under 10 MB, with its SHA256 in
`runs/u3/PACKAGE_SHA256.txt`.

**Sweeps.** All completed with exit 0. One analysis was re-run single-threaded after thread oversubscription made it
slow; its output is unchanged in kind.

**Terms, in plain language.**

| term | meaning |
|---|---|
| **retention** | how much of the old skill survives (accuracy relative to the start) |
| **acquisition** | accuracy on the new skill |
| **familiar** / **unseen** | inputs written in renderings the network trained on / never saw |
| **preventive supervision** | a supervisor tests each proposed weight change on stored examples and allows it only if the old skill is unharmed |
| **gate** | the supervisor's pass/fail test: buffer agreement ≥ 0.995 with the original outputs and KL ≤ 0.02 |
| **KL** | a measure of how far the output probabilities moved |
| **chain** | feeding the network's own answer back in, 8 times; it tests repeated computation |
| **weight distance** | how far the parameters moved, relative to their size |

## 68.1 Central result (Stage 1, 500 updates)

> **In this screen, no arm achieved joint preservation and acquisition: 0 of 422 runs, under both the original and the
> stronger criterion.**
>
> - **Unrestricted training** destroys the old skill within **1 update** in every programmed and hybrid learner, and
>   within **1–6** in trained learners. Released hybrids last 29–140 updates.
> - **Preventive supervision preserves the old skill** (median familiar retention 0.97–1.00) **but almost stops the
>   learner from changing.**
>   - The gate rejected **every** proposal in P_C, P_C_R1 and all 4 H learners, from the first update. It accepted
>     only 2 and 4 in P_L and P_L_R1.
>   - In trained learners it began rejecting at update 1–7. Five of the six accepted 0–9 steps; one accepted 139.
>   - Acquisition therefore comes almost only through the new interface, which is effectively fixed protection.
> - **The bottleneck is how proposals are generated, not how they are judged.** An ordinary AdamW step on all
>   parameters, scaled down to a quarter or even 1/64, already breaks the old function of these learners. A gate
>   cannot let through what the optimizer never proposes.
> - **Static expansion, the Universal-02 success, did not qualify at 500 updates.** H new familiar accuracy was 0.68,
>   against 0.95 at 1,000 updates in Universal-02. The screening budget was too short for acquisition by any method.
>   That is a limitation of this stage, recorded as such.

## 68.2 Experiment F: validated diagnostics (180 test networks)

Ground truth comes from independent validation panels and chains. Damaged means a drop of more than 0.02 in old
accuracy, familiar or unseen, or a drop of more than 0.05 in chain exactness.

| diagnostic | TPR | FPR | AUC | false alarms on 72 harmless reorganisations | cost (prompts) |
|---|---|---|---|---|---|
| raw agreement with t = 0 | 0.99 | 0.01 | 0.995 | 0 | 256 |
| KL to t = 0 | 0.99 | 0.00 | **1.000** | 0 | 256 |
| logit probe (refit recoverability) | 0.99 | 0.01 | 0.994 | 0 | 256 |
| operand recombination | 0.99 | 0.01 | 0.999 | 0 | 256 + stored t = 0 copy |
| chain agreement | 0.99 | 0.02 | 0.995 | 0 | 256 + stored t = 0 copy |
| dependency L1 (ablation) | 0.97 | 0.00 | **1.000** | 0 | 576 |
| label probe (drop) | 0.95 | 0.01 | 0.979 | 1 | 256 |
| activation reconstruction | 0.75 | 0.00 | 0.995 | 0 | 256 |
| **h drift** | 0.98 | **0.24** | 0.836 | **18** (every rotation) | 256 |

- **Registered decision rule: passed.** "Raw agreement < 0.99 or KL > 0.02" gives TPR 0.99 and FPR 0.012, so the gate
  was used as registered.
- **Prediction F1 holds.** h drift false-alarms on 18 of 18 residual rotations. Raw coordinate movement is not
  computational damage.
- **Prediction F2 holds.** Every functional diagnostic raised zero false alarms on the 72 harmless reorganisations:
  rotation, MLP permutation with rescaling, and trained null-space expansion.
- **Prediction F3 holds.** The label probe has the lowest AUC among the output-level diagnostics. Measured as a *drop
  from its own t = 0 value*, though, it is serviceable (AUC 0.98). Universal-02's failure came from using its absolute
  value.
- **Prediction F4 is not supported.** Chain and recombination never caught damage that raw buffer agreement missed.
- **The one damage every diagnostic missed** (T_mass_only_311 under noise 0.03) lost accuracy **only on unseen
  renderings** (0.97 vs 1.00). The buffer contains only familiar prompts, so no buffer diagnostic can observe it. This is
  a limit on observation, not on the diagnostic.
- **Activation reconstruction misses damage in the released hybrids** (24 misses). Their representations stay
  linearly recoverable while the function breaks. Recoverable information is not preserved computation.
- **Exact versus numerical.** The residual rotation is exact in real arithmetic but changes logits by up to 0.0034 in
  float32, with every prediction still identical. Noise of only 0.3% of tensor RMS damages 12 of 18 learners, the
  programmed ones most.

## 68.3 Experiments B, D and G: development (median over learners; sealed-3 panel)

| arm | T: ret_f / new_f / W | P | H | HT |
|---|---|---|---|---|
| `unres` | 0.41 / 0.71 / 0.24 | 0.12 / 0.22 / 0.007 | 0.30 / 0.55 / 0.005 | 0.81 / 0.95 / 0.005 |
| `head` (fixed protection) | 1.00 / 0.30 / 0 | 1.00 / 0.41 / 0 | 1.00 / 0.47 / 0 | 1.00 / 0.42 / 0 |
| `expand` | 1.00 / 0.42 / 0 | 1.00 / 0.63 / 0 | 1.00 / 0.68 / 0 | 1.00 / 0.62 / 0 |
| `replay` | 0.80 / 0.71 / 0.25 | 0.23 / 0.17 | 0.56 / 0.71 | 0.95 / 0.95 |
| `gpm` | 0.94 / 0.56 / **0.42** | 0.29 / 0.26 | 0.32 / 0.21 | 0.97 / 0.53 |
| `reactive` | 0.99 / 0.32 / 0.008 | 1.00 / 0.40 | 1.00 / 0.49 | 1.00 / 0.51 |
| `predictive` | 0.96 / 0.22 | 0.97 / 0.32 | 0.60 / 0.25 | 0.99 / 0.50 |
| **`prevent`** | 0.99 / 0.25 / 0.010 | 1.00 / 0.38 / 0 | 1.00 / 0.47 / 0 | 0.97 / 0.52 / 0.001 |
| `trust_kl` | 0.99 / 0.22 | 0.99 / 0.31 | 1.00 / 0.49 | 0.99 / 0.44 |
| `researcher` | 0.89 / 0.68 / 0.18 | 1.00 / 0.40 | 1.00 / 0.47 | 0.95 / 0.95 |
| `temp_release` | 1.00 / 0.26 | 1.00 / 0.40 | 1.00 / 0.52 | 0.99 / 0.56 |
| `refit5` | 0.72 / 0.71 | 0.23 / 0.22 | 0.36 / 0.55 | 0.85 / 0.95 |
| `transport5` | 0.68 / 0.71 | 0.24 / 0.22 | 0.61 / 0.55 | **1.00** / 0.95 (ret_u 0.52) |
| `lr_matched` | 1.00 / 0.36 | 1.00 / 0.42 | 1.00 / 0.47 | 0.90 / 0.75 |
| `mag_matched` | 0.97 / 0.25 | 0.58 / 0.31 | 1.00 / 0.47 | 0.95 / 0.53 |
| `prevent_trained` | 0.56 / 0.42 | 0.59 / 0.41 | 1.00 / 0.47 | 0.99 / 0.56 |
| `prevent_hybrid` | 0.69 / 0.30 | 0.59 / 0.41 | 1.00 / 0.47 | 0.99 / 0.55 |

**Joint successes are 0 of 18 in every arm**, under both the original criterion and the stronger one (which adds new
unseen ≥ 0.90).

**Per-run supervision costs** (medians):

| arm | buffer previews | other cost | wall time |
|---|---|---|---|
| `prevent` | 2,000 | | 63 s |
| `trust_kl` | 3,453 | | 47 s |
| `predictive` | 0 | 500 Hessian-vector products | 50 s |
| `prevent_hybrid` | 45 | | 21 s |
| `reactive` | 0 | 22 rollbacks | 22 s |
| `unres` | 0 | | 20 s |

**Registered predictions: verdicts.**

**1. Dense monitoring.** Registered as: monitor familiar old accuracy below 0.95 within 10 updates in ≥ 75% of T, P and
H; and the buffer-derived signal at or before that point in ≥ 90%.

**Verdict: SUPPORTED.**
- Within 10 updates: T 6/6, P 4/4, H 4/4. In P and H the fall happens at update **1**.
- Released hybrids degrade later (29–140 updates). There the signal leads exam failure by 10–120 updates.
- Signal at or before failure: 17 of 18. The remaining learner, T_neither_304, is below threshold at t = 0.
- *Deviation:* the registered signal was buffer raw agreement, which was not logged per update. The logged
  buffer-derived **recombination agreement** is used instead; it was validated in F with AUC 0.999.

**2. Preventive supervision preserves while acquiring less than `unres`.** Registered as: ret_f ≥ 0.98 in ≥ 75% of
every type.

**Verdict: PARTIALLY SUPPORTED.**
- Preservation: T 5/6, P 4/4, H 4/4, **HT 0/4** (median 0.97).
- Acquisition is lower than `unres` in T, H and HT, but higher in P, where `unres` destroys acquisition too.
- **HT shows the gate's blind spots.** Familiar retention holds at 0.97, but unseen retention falls to 0.76 and chain
  exactness drops by 0.14. The gate observes only familiar buffer prompts in one pass.

**3. Intelligent intervention is not merely a smaller learning rate.**

**Verdict: NOT SUPPORTED (0 of 4 types).**
- `lr_matched` scores at least as well as `prevent` in every type: T 0.62 vs 0.60, P 0.70 vs 0.68, H equal, HT 0.69 vs
  0.66.
- For P and H the comparison is degenerate. `prevent` accepted nothing, so the matched lr is 0 and all three arms equal
  fixed protection.
- **In this screen, preventive gating of AdamW proposals did no better than a constant lr reduction of the same average
  size.**

**4. Redirect matters.**

**Verdict: NOT SUPPORTED (2 of 4 types).**
- Redirect raised acquisition over `trust_kl` in T, P and HT.
- But HT retention was 0.02 lower, and H acquisition was lower.

**5. Preview beats prediction.**

**Verdict: SUPPORTED (3 of 4).** `predictive` retained less than `prevent` in T, P and H (H 0.60 vs 1.00). The
second-order prediction admitted damaging steps that a preview rejects. HT is the exception.

**6. Reaction is too late.**

**Verdict: NOT SUPPORTED.** `reactive` retained as well as `prevent` in every type, and acquired as much or more (T
0.32 vs 0.25). Damage that happens within 5 updates is undone by a rollback, at the price of about 22 rollbacks and
halved learning rates.

**7. Learned judgment.**

**Verdict: MIXED.**
- `prevent_trained` retained much less than `prevent` in T (0.56) and P (0.59): false acceptances. It retained equally
  in H, and more in HT (0.99). That is 2 of 4 types, short of the registered 3.
- The trained predictor's held-out quality was weak: Spearman −0.11 to 0.60, and safe-precision 0.02–0.30 in HT
  (`runs/u3/pred/fit_info.json`).
- `prevent_hybrid` used about 45 previews instead of 2,000. It matched `prevent` in H and exceeded it in HT, but lost
  retention in T (0.69) and P (0.59).

**8. Stronger-criterion counts.** 0 in every arm.

**9. Optimizer state (E).**
- **Universal-02's H effect did not replicate at 500 updates.** H new_f was 0.55 with historical and 0.52 with fresh
  moments, against 0.66 vs 0.90 at 1,000 updates in Universal-02. The difference, if real, emerges after 500 updates.
- **`opt_adaptive` chose fresh for 4 of 4 H learners**, and historical for all HT and for 4 of 6 T learners. That holds
  as registered, but did not change outcomes.
- **Rescaling the second moment ×100**, which shrinks early steps, raised T retention from 0.41 to 0.59 and HT from
  0.81 to 0.88, at some cost to acquisition.
- **Resetting the second moment and step count hurt T acquisition** (0.36 vs 0.71).
- **Displacement-matched controls (T).** Fresh direction with historical norms acquired 0.59, and historical direction
  with fresh norms acquired 0.74. Neither magnitude nor direction alone explains a hist/fresh gap, because there is
  barely one at this budget (0.71 vs 0.71).

**10. Substantial movement with preserved computation** (weight distance ≥ 0.05, retention ≥ 0.99, chain within 0.05).

**Verdict: NOT ACHIEVED in any run.**
- The nearest are trained learners under GPM: weight distance 0.28–0.60 with familiar retention 0.82–0.98. The best
  case is T_mass_only_304 at 0.47 / 0.979 with chain drop 0.07.
- Experiment F shows that movement and computation *can* separate. A residual rotation moves every weight while
  preserving every prediction. No development arm found such moves while learning.

## 68.4 Experiment C: functional matching (corrected R2b; 18 learners, 3,892 matched actions)

Values are median Spearman ρ between each predictor and the actual composite outcome (new + old accuracy change).

| type | measure | p1 first-order | p2 second-order | p3 preview | q1 trained | h1 hybrid |
|---|---|---|---|---|---|---|
| T | abs / rel | −0.05 / −0.19 | 0.39 / 0.44 | **0.98 / 0.97** | 0.74 / 0.71 | 0.64 / 0.66 |
| T | out / hid / dep | −0.34 / −0.18 / −0.40 | −0.02 / 0.07 / 0.32 | **0.55 / 0.80 / 0.93** | 0.25 / 0.16 / 0.79 | 0.22 / 0.14 / 0.37 |
| P | abs / rel | −0.27 / −0.24 | 0.85 / 0.82 | **0.98 / 0.95** | 0.79 / 0.67 | 0.78 / 0.68 |
| H | abs / rel | −0.02 / −0.20 | 0.58 / 0.73 | **0.99 / 0.99** | 0.82 / 0.85 | 0.79 / 0.63 |
| HT | out / hid | −0.50 / −0.52 | −0.14 / −0.50 | 0.60 / **0.18** | 0.38 / 0.05 | 0.38 / 0.49 |

**Prediction C1: functional matching improves prediction. Verdict: NOT SUPPORTED.**
- Matching by output or hidden displacement **lowers** every predictor's ρ (T p3: 0.98 under absolute matching, against
  0.55 under output matching).
- Matching equalises the actions' size in function space. That removes the outcome variance that magnitude would
  otherwise explain, and leaves the harder problem of ranking *direction*.
- **Hidden-displacement matching is infeasible** for 252 of the actions. The MLP, readout and new-interface groups
  cannot move h.

**Prediction C2: preview is best. Verdict: SUPPORTED, with one exception.**
- p3 is the best predictor in 19 of 20 cells. The exception is HT under hidden matching, where h1 does better.
- p2 > p1 everywhere.
- **First-order Taylor is anti-correlated with the outcome everywhere** (ρ −0.02 to −0.52). The matched magnitudes lie
  outside its linear range.
- q1 and h1 never exceed p3, except in that one cell.

**Prediction C3: beneficial actions exist and preview finds them. Verdict: NOT SUPPORTED.**
- At these registered magnitudes, beneficial actions are rare: a median of 0–11 per cell, and **0** in several P and H
  cells.
- The best action is often **nonintervention**, which p3 correctly chooses (regret about 0). So p3's "top choice
  beneficial" rate is far below 90%, even though its regret is near zero.

**Prediction C4: the analytical certificate is exact. Verdict: SUPPORTED.** New-interface (V) actions changed old
accuracy by exactly 0 in all cases.

**Cost** (median per learner):

| item | median |
|---|---|
| prompt-forwards (most of it is matching) | 1.10 M |
| Hessian-vector products | 217 |
| matching evaluations | 2,106 |

**Matching itself is the dominant cost.** A preview costs one calibration forward pass per candidate.

## 68.5 What Stage 1 establishes

1. **Damage is immediate, and dense monitoring sees it.** In programmed and hybrid learners a single ordinary update
   destroys the old skill. Per-update observation detects it at the same step; 50-update observation (Universal-02)
   could not.
2. **Validated functional diagnostics work, and raw representational drift does not.** Output agreement, KL,
   recombination, chains and dependency profiles separate damage from harmless reorganisation with AUC 0.99–1.00 and no
   false alarms on reorganisations. Coordinate drift false-alarms on every rotation.
3. **Observation coverage limits preservation.** Damage confined to unseen renderings, or to repeated computation, is
   invisible to a familiar-only, single-pass buffer. The preventive gate let that damage through in released hybrids.
4. **Gating ordinary optimizer proposals cannot produce productive plasticity in these learners.** It preserves by
   refusing almost every change. Its outcome matched a constant learning-rate reduction, and for P and H it was
   identical to fixed protection.
5. **Preview predicts consequences better than any cheaper predictor**, and first-order prediction is unreliable at
   useful magnitudes (as in R2).
6. **Weight movement and computational preservation are separable in principle** (exact rotations), but no development
   arm here achieved substantial movement with full preservation.

**Not established:**
- Anything at budgets above 500 updates.
- Constraint-aware proposal generators.
- Developmental judgment (H), expansion economics (I), recurrent or procedural substrates, and population claims.

## 68.6 Deviations and notes

- **Dense-monitoring signal.** Recombination agreement was used instead of raw buffer agreement for prediction 1
  (registered signal not logged per update; the substitute is validated in F).
- **Degenerate controls.** For learners where `prevent` accepted nothing, `lr_matched` and `mag_matched` reduce to
  fixed protection.
- **Predictor training data** came only from `prevent` runs, which accept few steps. The trained predictor therefore
  learned mostly from proposals that were rejected.
- **The screening budget** (500 updates) was below what expansion needed in Universal-02. Joint-success counts at this
  budget are not comparable with Universal-02's 1,000-update counts.
- **Repository size.** Per-run dense logs total 54 MB and are committed. The compact package excludes dense logs.

## 68.7 Recommended Stage 2 (to be registered before execution)

1. **Constraint-aware proposal generation.** Construct updates that change old outputs by at most a bound before any
   gate: projected or constrained steps on the buffer Jacobian, null-space steps with a functional (not energy)
   subspace criterion, and per-type functionally calibrated learning rates. This addresses §68.1's bottleneck.
2. **Observation that includes unfamiliar renderings and chains in the gate.** This addresses §68.5(3).
3. **A budget of ≥ 1,000 updates** for arms that pass screening, with replication over new seeds.
4. **Experiments H and I**: a judgment benchmark where methods genuinely trade off, and expansion versus reorganisation
   economics.
5. **Phase IX**, only if authorised.

## 68.8 Plain-language synthesis (KISS; 180 words)

We asked whether a supervisor can let a neural network learn a new skill without breaking an old one. We used 18
real networks, trained, programmed and mixed, and watched them update by update. Ordinary training broke the old
skill almost instantly: after a single update in programmed and mixed networks. We first checked which warning signals
are trustworthy. Signals based on the network's actual answers worked well and never mistook harmless internal
rearrangements for damage. Signals based on raw internal movement did make that mistake. A "preventive" supervisor
then tested every proposed change on stored examples before allowing it. It protected the old skill, but only by
rejecting nearly every change. The network barely learned, and a simply slower learning rate did as well. The
supervisor also missed damage on input types it had never stored. Previewing a change predicted its effect far better
than mathematical shortcuts. The lesson: guarding the door is not enough. Future supervisors must help construct
changes that respect what the network already knows, and must watch a wider range of inputs.

## 68.9 Social summary (about 280 characters)

We watched 18 networks learn update by update. Ordinary training broke old skills after one step. A supervisor that
tests every change first protected old skills, but by rejecting nearly every change, no better than slowing learning
down. Next: supervisors that build safe changes, not just block bad ones.
