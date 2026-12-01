# 63 — Registration: R2, developmental consequence prediction across trained, programmed and hybrid networks

**Status.** Committed **before** any R2 outcome is evaluated. Construction validation (§63.6) is allowed beforehand.

**Authority.** The owner's Universal Neural Research Directive (29 November 2026), and the audit roadmap step R2
(`research/cie_audit/AUDIT.md` §7). Directive coverage and omissions: `research/cie_audit/DIRECTIVE_MATRIX.md`.

**Standing rules.**
- One fixed numerical environment (PyTorch 2.15, 1 thread, deterministic).
- Historical models are loaded read-only and never written.
- Conditions are compared as distributions over networks.
- Negative results are preserved.
- At most 3 workers.

## 63.1 Question

Can the consequence of a **developmental action** on an **independent** future objective be predicted before the
action is taken? Does that predictability depend on whether the network was trained, programmed or built as a hybrid?
Does a predictor fitted on one network type transfer to another?

S15 (replayed in audit batch 01) found, for 4 trained networks:
- local response is predicted perfectly within a panel;
- but calibration-panel rankings do not transfer to an independent panel (per-parent ρ 0.60, −0.81, 0.38, −0.43).

R2 asks whether that failure is a property of **trained** networks, or of the action–consequence problem itself.

## 63.2 Learners (24; all TinyTyped d = 64, 4 heads, MLP 256, 69,831 dense parameters; 9,126-prompt task)

| type | networks | source |
|---|---|---|
| **T** trained | 12: `mass_only`, `acc_only`, `neither` × seeds 304, 307, 310, 311 | `runs/zoo_swap` (historical, bitwise reconstructible; read-only) |
| **P** programmed | 4: Design C, Design L, C-R1 and L-R1 (balanced minimal gain) | `sci/construct.py`, `sci/robust.py`. C/L gains reach 12,000, R1 about 110: the scale control |
| **H** hybrid | 4: Design C embeddings and attention frozen (programmed encoder) + MLP and unembedding re-initialised and trained (seeds 6301–6304, 2,000 AdamW steps, lr 2e-3, wd 0.01, batch 512, full familiar data) | built here |
| **H→T** released | 4: each H network after release, with all parameters trainable for 500 further steps | built here (transition: hybrid → fully trainable) |

**Omitted, with reasons (see the matrix):**
- recurrent, self-modifying and procedural learners: none available in matched form;
- T → P consolidation: no exact consolidation exists for these networks.

## 63.3 Actions

For each learner there are **48 candidate actions**: 12 parameter groups × 2 objectives × 2 radii.

**Parameter groups (12):** 8 attention heads (layer × head: q/k/v rows plus the output-projection columns, as in S15);
MLP W_in; MLP W_out; embeddings (E_c, E_p); unembedding W_U.

**Objectives:**
- **o1 consolidate:** cross-entropy on the original task.
- **o2 acquire:** a new output map, add-one (F + 1 mod 13).

Each is computed on a fixed familiar **train** panel of 512 prompts per learner.

**Action.** 20 normalised-gradient steps on the group's parameters only. Each step has displacement
r · ‖θ_g‖ / 20, relative to the group norm so that scale differences between types do not decide the result, with
**r ∈ {0.02, 0.1}**. The original weights are restored between actions.

## 63.4 Consequences (outcomes; measured after each action, on panels disjoint from train and calibration)

- **ΔJ_new:** change in add-one accuracy on an **exam** panel of 1,024 prompts, half of them unseen renderings.
- **ΔJ_old:** change in original-task accuracy on the same exam panel (retention).
- **The primary consequence is ΔJ = ΔJ_new + ΔJ_old** under o2, and ΔJ_old under o1.

## 63.5 Predictors (developmental optimiser networks)

Each predictor scores all 48 actions using only the train and **calibration** panels (calibration: 512 further
familiar prompts), never the exam panel.

| type | predictor |
|---|---|
| programmed | **p1** first-order Taylor on calibration: g_cal(J) · δ, with δ the action's first-step displacement |
| programmed | **p2** first-order Taylor on calibration with the full 20-step displacement (finite-step direction from a rollout on the train panel) |
| programmed | **p3** actual response on calibration (S15's "calibration transfer"; an executed rollout, which is expensive) |
| programmed baseline | **p4** group size; **p5** radius only; **p6** random (seeded) |
| trained | **q1** a 2-layer MLP (16 hidden) on per-action features: the p1–p3 values, train/calibration gradient norms and cosine, group-type one-hot, radius, objective. It is trained on actions of training learners and tested on held-out learners. |
| hybrid | **h1** p3 plus a q1-style learned residual correction |

**Transfer design for q1/h1:**
- (i) leave-one-learner-out within each type;
- (ii) cross-type: fit on T, test on P, H and H→T; fit on P, test on T; fit on H, test on T and P.

## 63.6 Construction validation (before outcomes)

- Every P learner exact on 9,126.
- H/H→T familiar accuracy recorded.
- T learners hash-checked against the zoo.
- Panels are disjoint by prompt index.
- Group parameter masks cover exactly the stated tensors.
- The restore-after-action check is bitwise.

## 63.7 Measures and predictions

**Per learner:** Spearman ρ between each predictor and the actual ΔJ across that learner's 48 actions; top-1 regret
(the best actual ΔJ minus the ΔJ of the predictor's top choice). These are summarised by type as a median over
learners, with every learner reported.

**Registered predictions:**
1. **Within-panel validity:** p3 predicts calibration-panel response almost perfectly at r = 0.02 in every type
   (median ρ ≥ 0.9), as in S15.
2. **Cross-panel transfer depends on network type:** median ρ(p3, exam ΔJ) is **higher for P than for T**, with H and
   H→T in between. Rationale: programmed networks compute through exact canonical variables, so their responses
   generalise across prompts. Falsified if T ≥ P.
3. **Scale is not the explanation:** C-R1/L-R1 do not differ from C/L in transfer ρ by more than 0.2.
4. **Learned predictors do not beat the best programmed predictor within type, and transfer worse across types**
   (q1 cross-type median ρ < its within-type ρ).
5. **Acquisition (o2) is less predictable than consolidation (o1)** in every type.

**Interpretation rules:**
- With 4 networks per P/H/H→T type, all type comparisons are descriptive.
- A difference is called "clear" only if every network of one type exceeds the median of the other.
- No population claim is made.

## 63.8 Cost and outputs

- **Cost:** 24 learners × 48 actions × 20 steps on batch 512; exam and calibration evaluations; H training of
  4 × 2,000 steps plus 4 × 500. An estimated 1–2 CPU-hours.
- **Outputs:** `runs/r2/` (per-action JSON, learner manifests and hashes, H checkpoints with optimiser state);
  `sci/r2.py`. Results go in doc 64.

## 63.9 Correction before execution (found while implementing; no outcome computed)

Prediction 1 as written is degenerate: p3 *is* the calibration-panel response, so ρ(p3, calibration response) = 1 by
definition.

The intended within-panel validity check, as in S15, is restated:
- **first-order Taylor (p1, p2) predicts the actual calibration-panel loss change, with median ρ ≥ 0.9 at
  r = 0.02 in every type.**

To support it, every action also records the actual cross-entropy change on the train, calibration and exam panels.
The accuracy-based ΔJ remains the primary consequence for predictions 2–5. Taylor predictors are scored as predicted
loss *decrease*.
