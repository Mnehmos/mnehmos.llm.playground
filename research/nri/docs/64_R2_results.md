# 64 — R2 results: developmental consequence prediction across trained, programmed, hybrid and released networks

**Registration.** Doc 63, committed before any outcome was evaluated, including the §63.9 correction made before
execution.

**Code and data.**
- `sci/r2.py`: build, validate, run and analyse.
- `sci/r2_sensitivity.py`: post hoc analysis, **not registered**.
- `runs/r2/`: `validation.json`, 24 `actions/*.json`, `analysis.json`, `sensitivity.json`, and the H/HT checkpoints
  with optimiser state.

**Environment.** PyTorch 2.15, 1 thread, deterministic, 3 workers. The sweep took 344 s.

**Interpretation rules (doc 63 §63.7).**
- With 4 networks per P/H/HT type, every type comparison is descriptive.
- A difference is called "clear" only if every network of one type exceeds the median of the other.
- No population claim is made.
- No network type is claimed to be superior. Each result is a property of these networks under this action family.

> **Correction (§64.8, added after doc 64 was first committed).** The registered consequence has a **structural
> ceiling**, which I missed in the design (doc 63) and in the first write-up.
>
> - **Why it is capped.** o2 (add-one) asks the **same output head** to produce F + 1 on the same prompts that o1 asks
>   to produce F. Each prompt can be correct under at most one map, so acc_old + acc_new ≤ 1. This holds in all
>   1,152 records. Under o1, J = acc_old ≤ 1.
> - **Who is affected.** Every learner already at exam accuracy 1.000 has **zero headroom**, so ΔJ ≤ 0 is forced.
>   That covers all P, all H and T `mass_only` 307/311: 10 of 24 learners.
> - **Consequences.**
>   - "No action improved a P or H network" is an artefact of the design, not a finding about those networks.
>   - The P/H/T comparison mixes learners that can only be damaged with learners that can also gain.
>   - The anti-alignment of loss-based predictors under o2 is implied by the contradictory objective itself.
> - **What survives.** Statements about predicting *damage magnitude*, Taylor validity on the loss, and learned
>   predictors' transfer are unaffected. Universal-02 (doc 65) uses a separate output interface for the new map, so
>   preservation and acquisition are not logically exclusive.

## 64.1 Construction validation (§63.6): all checks passed

- **P:** all 4 learners are exact on all 9,126 prompts.
- **T:** zoo hashes match. Familiar accuracy is 1.000 in 11 of 12 learners (`acc_only_304`: 0.877). Unseen accuracy
  ranges from 0.25 to 0.999, as in the historical record.
- **Panels** are disjoint: train 512, calibration 512, exam 1,024 (half unseen).
- **Group masks** cover the stated tensors. All 24 learners were **restored bitwise** after their 48 actions.
- **H** (programmed encoder plus trained decoder): exact on all 9,126 prompts in all 4 seeds, including unseen.
- **H → T (released for 500 steps with all parameters trainable):**
  - familiar accuracy stays at 1.000;
  - unseen accuracy **erodes**: 0.768, 0.854, 0.981 and 0.985.

  This is a transition finding in its own right. Releasing the programmed encoder to training trades away part of the
  exact generalisation it supplied, even though no training signal on unseen renderings exists.

**Base-state differences that condition everything below.**
- **Exam accuracy differs by type.** P and H start at exam accuracy 1.000. Eight of the 12 T learners start at
  0.58–0.88, because they fail on unseen renderings.
- **Calibration loss differs by type.** P learners are exact in argmax but **poorly calibrated**: calibration
  cross-entropy on the original task is about 1.7 nats. T and H are saturated, at about 1e-4 to 0.5 nats.

## 64.2 Primary result: does the calibration response (p3) predict the exam consequence?

Values are Spearman ρ between p3 and the exam ΔJ over each learner's 48 actions.

| type | n | per-learner ρ | median |
|---|---|---|---|
| T | 12 | 0.92, 0.83, 0.61, 0.83, 0.82, 0.92, 0.72, 0.96, 0.75, 0.83, 0.81, 0.92 | **0.83** |
| P | 4 | C 0.95, C-R1 0.95, L 0.98, L-R1 0.99 | **0.97** |
| H | 4 | 0.98, 0.96, 0.97, 0.98 | **0.975** |
| HT | 4 | 0.98, 0.97, 0.96, 0.97 | **0.97** |

**Baselines.** The median ρ of p4 (group size), p5 (radius) and p6 (random) lies in [−0.26, 0.10] in every type.

**Top-1 regret of p3** (best actual ΔJ minus the ΔJ of the action p3 ranks first):
- at most 0.002 in every P, H and HT learner;
- 0.000–0.032 in T;
- random regret reaches 0.94.

**Contrast with S15.** S15 found per-parent cross-panel ρ of 0.60, −0.81, 0.38 and −0.43 on trained networks. Here p3
transfers in every learner of every type. The two studies differ in the action family, the outcome and the panel sizes
(S15 had 64 prompts per panel), so this is **not** a replication failure of S15. It shows that the S15 failure does not
generalise to this action–consequence problem.

## 64.3 Registered predictions: verdicts

**1. Within-panel validity (as corrected in §63.9).** Taylor p1/p2 was registered to predict the calibration
loss change with median ρ ≥ 0.9 at r = 0.02 in every type.

**Verdict: NOT SUPPORTED. It fails in three of four types, and T meets it only on p2.**

| type | p1 median | p2 median |
|---|---|---|
| T | 0.85 | 0.91 |
| P | −0.21 | −0.38 |
| H | −0.48 | −0.14 |
| HT | −0.32 | −0.07 |

**The sign convention was checked in the code.**
- p1 = −g_cal · δ, where δ = −(g_train/‖g_train‖)·r‖θ_g‖. p1 is therefore the first-order predicted **decrease** in
  calibration loss.
- `dce_cal` = base CE − post-action CE is the actual decrease.
- A correct Taylor approximation gives positive ρ. The negative values are genuine failures, not an inverted sign.

The diagnostic below (§64.5) shows why: the actions are far outside the linear regime for P, H and HT.

**2. Cross-panel transfer is higher for P than for T, with H and HT in between.**

**Verdict: P > T is SUPPORTED and *clear*.** All four P learners (0.95–0.99) exceed the T median (0.83).

**"H and HT in between": NOT SUPPORTED.** H and HT are at or above P.
- H median 0.975 and HT median 0.97, against P 0.97.
- No P-vs-H or P-vs-HT difference is clear.
- H and HT are each clearly above T.

The registered rationale was that canonical variables make responses generalise. §64.5 shows that this is
**confounded**: the P/T gap comes almost entirely from consolidation actions, which barely change T at all.

**3. Scale is not the explanation (C-R1/L-R1 within 0.2 of C/L in transfer ρ).**

**Verdict: SUPPORTED.** The transfer ρ values are C 0.95 vs C-R1 0.95, and L 0.98 vs L-R1 0.99.

Reducing the gain from about 12,000 to about 110 also does **not** restore Taylor validity. The ratio of actual to
predicted loss change stays between 0.00 and 0.01 (§64.5). Scale is therefore not the explanation for the Taylor
failure either, at least not within this range.

**4. Learned predictors do not beat the best programmed predictor within type, and transfer worse across types.**

**Verdict: SUPPORTED.**

Leave-one-learner-out median ρ for q1 and h1, against p3:

| type | q1 | h1 | p3 |
|---|---|---|---|
| T | 0.74 | 0.74 | 0.83 |
| P | 0.94 | 0.92 | 0.97 |
| H | 0.96 | 0.95 | 0.975 |
| HT | 0.95 | 0.93 | 0.97 |

Cross-type median ρ of q1:

| fitted on → tested on | ρ |
|---|---|
| T → P | 0.36 |
| T → H | 0.35 |
| T → HT | 0.39 |
| P → T | 0.74 |
| H → T | 0.63 |
| HT → T | 0.42 |
| H → HT | 0.93 |
| HT → H | 0.95 |
| P → H | 0.83 |
| P → HT | 0.85 |

**Transfer is asymmetric.** A q1 fitted on T transfers poorly to every other type. A q1 fitted on P or H transfers to T
at about its T within-type level.

The hybrid predictor h1 (p3 plus a learned residual) is **worse** than p3 alone in every type, and its cross-type
transfer is negative in one direction (T → P −0.46). The learned residual adds type-specific noise.

**5. Acquisition (o2) is less predictable than consolidation (o1) in every type.**

**Verdict: NOT SUPPORTED.** Median p3 ρ, o1 vs o2:

| type | o1 | o2 |
|---|---|---|
| T | 0.01 | 0.96 |
| P | 0.96 | 0.93 |
| H | 0.96 | 0.95 |
| HT | 0.93 | 0.97 |

In P and H the two objectives are equally predictable.

In T the registered measure inverts the prediction, but §64.5 shows that T's o1 value is a **floor effect**, not
unpredictability.
- T consolidation actions barely move exam accuracy (standard deviation 0.002–0.004).
- 9 of the 12 T learners have constant ΔJ in the o1, r = 0.02 cell.
- The registered `rho()` scores constant inputs as 0.

## 64.4 What the loss-based predictors predict

**Pooled over actions, p1 and p2 are negatively correlated with exam ΔJ in every type** (median p1: T −0.72,
P −0.40, H −0.46, HT −0.31). Under o2, the Taylor target is the summed old + new cross-entropy. The add-one term
(18–95 nats at baseline in T, H and HT; 2.7 in P) dominates it.

**Actions that most reduce the add-one loss are the actions that most damage retention.**
- On these networks, no action improved net ΔJ by more than 0.053.
- Among P and H learners, none improved it at all: the maximum ΔJ is 0.000.
- Even so, the largest add-one accuracy gains were 0.10–0.30 in P and H, 0.09–0.17 in HT and 0.04–0.15 in T.

A loss-change predictor therefore ranks actions by acquisition speed, and the registered consequence (acquisition plus
retention) rewards the opposite. This is a **target mismatch**, not only a linearisation failure. Any
self-improvement loop that scores candidate developmental actions by predicted loss reduction would, on this evidence,
select the most destructive ones.

## 64.5 Post hoc sensitivity (not registered; `sci/r2_sensitivity.py`)

Null actions (zero-norm groups) are removed, and ρ is computed within each objective × radius cell. Values are type
medians.

| type | cell | p3 vs exam ΔJ | Taylor p1 vs calibration loss Δ | Taylor p2 | sd of exam ΔJ |
|---|---|---|---|---|---|
| T | o1, r 0.02 | 0.32 (9/12 constant) | −0.07 | 0.40 | 0.002 |
| T | o1, r 0.1 | 0.44 (4/12 constant) | −0.05 | 0.12 | 0.004 |
| T | o2, r 0.02 | 0.85 | **0.97** | 0.95 | 0.123 |
| T | o2, r 0.1 | 0.97 | 0.70 | 0.69 | 0.174 |
| P | o1, r 0.02 | 0.95 | −0.57 | −0.51 | 0.360 |
| P | o2, r 0.02 | 0.97 | 0.57 | 0.21 | 0.307 |
| P | o2, r 0.1 | 0.86 | 0.38 | 0.15 | 0.272 |
| H | o1, r 0.02 | 0.96 | −0.72 | −0.30 | 0.391 |
| H | o2, r 0.02 | 0.94 | −0.71 | −0.53 | 0.373 |
| HT | o2, r 0.02 | 0.98 | −0.84 | −0.47 | 0.338 |

**Readings.**
1. **The step size is matched in parameter terms, not in effect.** The same relative displacement, r · ‖θ_g‖, barely
   changes T's exam accuracy under consolidation (sd 0.002). It changes P, H and HT accuracy by about 0.3–0.4 sd,
   mostly as damage. A matched *functional* step size would be needed for a fair cross-type comparison of
   predictability. This is the main confound in prediction 2.
2. **Within acquisition cells the type ordering is mixed.**
   - At r = 0.02, T 0.85 vs P 0.97. It is not clear: T values range from 0.58 to 0.98, and P_C (0.85) does not exceed the T median.
   - At r = 0.1 the ordering reverses: T 0.97 vs P 0.86. **Every T learner (0.92–0.99) exceeds the P median**, so the
     reversal is clear.
   - "P transfers better than T" therefore does not hold within the acquisition cells.
3. **Taylor is valid only in the non-saturated, near-linear regime.**
   - It is valid in T under o2 at r = 0.02 (ρ 0.97; ratio of actual to predicted loss change 0.93–1.07).
   - It fails in saturated o1 regimes: base original-task cross-entropy is ≤ 2e-3 in H, HT and 10 of 12 T learners.
   - It fails wherever the programmed encoder is present (P, H, HT). There the ratio of actual to predicted change is
     0.00–0.01 for P under o2, and between −187 and +1.7 for H and HT under o1.
   - The pooled within-panel ρ of 0.85/0.91 for T in §64.3 is **inflated by pooling** across objectives whose
     loss-change magnitudes differ by about 10⁴–10⁵.
4. **What p3 predicts in P, H and HT is mostly damage magnitude.** Their best action is "change nothing": the maximum
   ΔJ is 0.000, and in no P or H learner is any action positive. Damage is panel-general, so it transfers. That is
   useful for avoiding harm, but it is different from predicting improvement.

## 64.6 What R2 establishes, and what it does not

**Established for these 24 networks under this action family:**
- An executed calibration rollout (p3) predicts the exam consequence well in every type and every learner (ρ ≥ 0.61;
  median ≥ 0.83), with near-zero top-1 regret.
- First-order Taylor prediction of calibration loss change fails except for acquisition in trained networks at small
  radius.
- Loss-based predictors are anti-aligned with the acquisition-plus-retention consequence.
- Learned predictors fitted on trained networks transfer poorly to programmed and hybrid networks; the reverse
  direction transfers better.
- Releasing a hybrid's programmed encoder erodes unseen-rendering exactness (to 0.77–0.99) while preserving familiar
  accuracy.

**Not established:**
- That programmed or hybrid networks are *more predictable*. The P > T gap is confounded with unequal functional
  step size and T's floor in consolidation, and it reverses for acquisition at r = 0.1.
- That any action *improves* P or H networks under this action family. None did, but none could (§64.8): their ΔJ is capped at 0.
- That p3 is affordable: it is an executed rollout per candidate, which costs as much as taking the action on a second
  panel.
- Any population claim, or any claim about recurrent, self-modifying or procedural learners. Those were omitted; see
  the matrix.

**Consequence for the audit roadmap (AUDIT §7, gate for R3+).**
- The R2 criterion "consequence prediction transfers to an independent panel" is **met by p3 for these networks**.
- It is **not** met by any predictor cheaper than executing the action.
- The functional-step confound must be removed before any type comparison is used to choose a learner type.

Recommended next registration (R2b):
1. calibrate each group's radius to a fixed **functional** displacement, for example a fixed calibration-loss
   change or a fixed KL divergence on calibration outputs;
2. add a second-order (Hessian-vector or line-search) predictor;
3. score predictors against the registered composite consequence, not the loss.

## 64.7 Deviations and notes

- **Pre-execution correction.** §63.9 corrected prediction 1 before execution. No other deviation from doc 63.
- **Constant inputs.** The registered `rho()` returns 0 when an input is constant (SciPy `ConstantInputWarning`).
  This occurs in T's o1 actions. The registered medians use it as is; the sensitivity table reports the cells as
  constant instead.
- **Null actions.** P_L and P_L_R1 have 20 null actions: zero-norm head groups that are unused in Design L. The other
  learners have 0 or 4. They are included in the registered ρ, where they tie at 0, and excluded in §64.5. Excluding
  them changes the P p3 median from 0.97 to 0.94.
- **Exploratory status.** §64.5 is post hoc and exploratory. It was computed after the registered results were seen,
  and is labelled as such wherever it is cited.

## 64.8 Correction: the consequence is capped by construction

This error was found while designing Universal-02, after doc 64 had been committed. No result value changes; what
changes is the interpretation.

**Why the outcome is capped.**
- Under o2, a developmental action trains the original output head toward (F + 1) mod 13 on prompts whose original
  target is F. A prediction cannot equal both, so for every prompt [correct_old] + [correct_new] ≤ 1.
- Therefore J_o2 = acc_old + acc_new ≤ 1, and J_o1 = acc_old ≤ 1. The headroom is 1 − J_base.

Verified in `runs/r2/actions/*.json`: across 1,152 action records there are 0 violations of acc_old + acc_new ≤ 1.

| learners | headroom under o2 at baseline |
|---|---|
| P_C, P_C_R1, P_L, P_L_R1, H_6301–6304, T_mass_only_307, T_mass_only_311 | **0.000** (ΔJ ≤ 0 forced) |
| HT_6301–6304 | 0.004–0.088 |
| other T | 0.019–0.375 |

**Consequences for §64.2–§64.6.**
1. "No action improved a P or H network" (§64.4, §64.6) is **forced by the design**, not observed behaviour. It is
   withdrawn as a finding.
2. **For zero-headroom learners, p3's transfer ρ measures how well it ranks damage.** Damage is panel-general, so
   transfer is expected to be high. The P/H versus T comparison (prediction 2) therefore compares damage ranking with a
   mixture of damage and gain ranking. This is a **second confound**, in addition to the functional step size
   (§64.5). Prediction 2's "clear" verdict stands numerically, but it carries no information about whether
   construction type affects predictability.
3. **The anti-alignment of loss-based predictors with ΔJ under o2 (§64.4) follows from the contradictory objective.**
   Reducing add-one loss on the shared head necessarily removes old-task correctness. The warning about loss-based
   scoring of developmental actions holds only when the new objective conflicts with the old one, which this design
   imposed. It is narrowed accordingly.
4. **Unaffected:**
   - the Taylor results (they concern loss changes, not capped accuracies);
   - the learned-predictor transfer asymmetry;
   - the per-cell sensitivity readings about functional step size;
   - the H → T release finding (§64.1).

**Design lesson (applied in doc 65).** A developmental task that is meant to test preservation together with
plasticity needs an output interface, or a task cue, under which old and new targets are **jointly satisfiable**.
Otherwise preservation and acquisition are zero-sum by construction, and no supervisor can achieve both.
