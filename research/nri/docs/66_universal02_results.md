# 66 — CIE Universal-02 results (TinyTyped arm): active developmental supervision and computational plasticity

**Registration.** Doc 65, committed before any outcome was computed (commit `a6d1b26`). The only later change to the
registration is a factual correction to one detail of the validation description, made during the sweep without any
outcome being read.

**Code and data.**
- `sci/u2.py`, `sci/u2_report.py`, `sci/u2_theorem.py`.
- `runs/u2/`:
  - 384 run records;
  - `analysis.json`, `verdicts.json`, `theorem.json`;
  - manifest and validation;
  - historical optimizer states.

**Sweep.** 384 runs, exit 0, about 45 minutes on 3 workers. One container restart occurred mid-sweep; the sweep
resumed by skipping completed runs, so no run was repeated.

**What this is, and is not.** These are Universal-02's questions asked of 18 transformer learners: 6 trained, 4
programmed, 4 hybrid and 4 released hybrids, continued from their actual historical learner and optimizer endpoints.
Universal-01's polynomial endpoints were unavailable (doc 65 §65.0) and are not substituted.

All comparisons are descriptive, over 4–6 learners per type. No population claim is made, and no claim that any
network type is superior.

> **Correction (§66.7, added at the start of Universal-03; the original text below is kept).** The joint-success count
> is **10 of 384 runs, not 7.** There were 7 static-expansion (`expand`) successes and 3 progressive-expansion
> (`expand_prog`) successes (P_C, P_C_R1, H_6301), all recorded in `analysis.json`. Static and total counts are
> separated in §66.7. Exact versus numerical preservation, and familiar versus unfamiliar acquisition, are separated
> there too.

## 66.1 Central result

> **Joint preservation and plasticity was achieved only by structural expansion, never by active supervision of a
> moving representation.**
>
> - **Overall:** 7 of 384 runs met the joint criterion. All 7 were `expand`:
>   - all 4 H learners;
>   - P_C and P_C_R1;
>   - 1 of 4 HT learners;
>   - 0 of 6 T learners.
> - **`expand` preserves the old function exactly by construction**: old parameters are frozen, and the new units
>   write only into null(W_U).
> - **Plasticity then depends on what the frozen features already provide.** Expansion acquires G when the learner's
>   pre-MLP state carries canonical variables. With the unreleased programmed Design C encoder (H, P_C, P_C_R1), new-task
>   accuracy on unseen renderings is 0.85–0.93 (median 0.916 for H). Released hybrids reach 0.57–0.73. Trained encoders reach 0.20–0.57 (median 0.39), and Design L reaches
>   0.51–0.54.
> - **No active arm reached joint success in any learner.** These are the arms that let the old representation move
>   and try to compensate or constrain: replay, EWC, GPM, temporary GPM, readout refit (any schedule), transport,
>   researcher-directed ADS and programmed ADS.
>
> Under these budgets (1,000 updates, lr 1e-3), active supervision **reduced** destruction but did not prevent it.

## 66.2 Results by type and arm (sealed panels; medians over learners; "jnt" = joint successes / learners)

| arm | T: S / jnt / ret_f / new_f / new_u | P | H | HT |
|---|---|---|---|---|
| `unres` | 0.545 / 0/6 / 0.36 / 0.78 / 0.64 | 0.160 / 0/4 / 0.15 / 0.21 / 0.17 | 0.349 / 0/4 / 0.28 / 0.66 / 0.27 | 0.637 / 0/4 / 0.79 / 0.96 / 0.37 |
| `head` (fixed protection) | 0.638 / 0/6 / 1.00 / 0.30 / 0.26 | 0.686 / 0/4 / 1.00 / 0.40 / 0.35 | 0.726 / 0/4 / 1.00 / 0.50 / 0.42 | 0.687 / 0/4 / 1.00 / 0.45 / 0.31 |
| `head_ls` (analytical) | 0.654 / 0/6 / 1.00 / 0.35 / 0.28 | 0.691 / 0/4 / 1.00 / 0.41 / 0.35 | 0.746 / 0/4 / 1.00 / 0.55 / 0.43 | 0.726 / 0/4 / 1.00 / 0.54 / 0.37 |
| **`expand`** | 0.717 / 0/6 / 1.00 / 0.52 / 0.39 | **0.866 / 2/4** / 1.00 / 0.76 / 0.70 | **0.968 / 4/4** / 1.00 / 0.95 / 0.92 | 0.879 / 1/4 / 1.00 / 0.87 / 0.65 |
| `expand_prog` | 0.708 / 0/6 | 0.849 / 2/4 | 0.916 / 1/4 | 0.846 / 0/4 |
| `replay` | **0.739** / 0/6 / 0.80 / 0.82 / 0.65 | 0.175 / 0/4 / 0.20 / 0.20 | 0.637 / 0/4 / 0.69 / 0.93 | 0.662 / 0/4 / 0.93 / 0.96 |
| `ewc` | 0.684 / 0/6 / 0.76 / 0.70 | 0.270 / 0/4 / 0.17 / 0.52 | 0.480 / 0/4 / 0.38 / 0.93 | 0.743 / 0/4 / 0.96 / 0.73 |
| `gpm` | 0.698 / 0/6 / 0.86 / 0.60 | 0.233 / 0/4 / 0.26 / 0.29 | 0.186 / 0/4 / 0.29 / 0.22 | 0.482 / 0/4 / 0.93 / 0.75 |
| `gpm_tmp` | 0.635 / 0/6 / 0.70 / 0.66 | 0.130 / 0/4 | 0.470 / 0/4 / 0.59 / 0.92 | 0.547 / 0/4 |
| `refit100` | 0.689 / 0/6 / 0.72 / 0.78 | 0.202 / 0/4 / 0.24 / 0.21 | 0.388 / 0/4 / 0.43 / 0.66 | 0.645 / 0/4 / 0.87 / 0.96 |
| `transport` | 0.644 / 0/6 / 0.69 / 0.78 | 0.185 / 0/4 / 0.22 / 0.21 | 0.467 / 0/4 / 0.72 / 0.66 | 0.704 / 0/4 / **1.00** / 0.96 (ret_u 0.49) |
| `ads_researcher` | 0.717 / 0/6 / 0.90 / 0.60 | 0.300 / 0/4 | 0.180 / 0/4 | 0.494 / 0/4 |
| `ads_programmed` | 0.581 / 0/6 / 0.67 / 0.63 | 0.179 / 0/4 | 0.414 / 0/4 | 0.665 / 0/4 |
| `gpm_supplied` (C encoder only) | — | 0.682 / 0/2 / 1.00 / 0.40 | 0.726 / 0/4 / 1.00 / 0.50 | 0.693 / 0/4 / 0.88 / 0.71 |

The full table, with every arm, ret_u and the dependency L1, is in `runs/u2/analysis.json` (`by_type_arm`); the
per-learner rows are in `rows`.

**Cost.** Medians per run.

| arm | learner prompt-passes | supervisor observation forwards | added parameters |
|---|---|---|---|
| `unres` | 256k | — | 832 (V) |
| `replay` | 512k | — | 832 |
| `expand` | 256k | — | 9,088 |
| `transport` | 256k | 2,560 | 38,848 (frozen old MLP and readout copy) |
| `refit100` | 256k | 2,560 (0.024 GFLOP least squares) | 832 |
| `refit_cont` | 256k | 25,600 | 832 |
| `refit_event` | 256k | **51,200** | 832 |
| `ads_programmed` | 256k | 11,264 (24 SVDs) | 832 |
| `head_ls` | 2,048 (no updates) | — | 832 |

## 66.3 Registered predictions: verdicts

**1. Conflict exists regardless of construction.** Registered as: in `unres`, ret_f < 0.90 in at least half of each
type, and new_f ≥ 0.90 in at least half of each type.

**Verdict: PARTIALLY SUPPORTED.**
- **The destruction half holds everywhere.** ret_f < 0.90 in 18 of 18 learners: T 6/6, P 4/4, H 4/4, HT 4/4.
- **The acquisition half fails for T and P.** New familiar accuracy reached ≥ 0.90 in T 1/6, P 0/4, H 2/4 and HT 4/4.
- **P learners fail at both.** In P, unrestricted development destroys the old function *and* does not acquire the new
  one (new_f 0.19–0.47).

**2. Fixed protection preserves but does not acquire.** Registered as: ret ≥ 0.999, and new_f < 0.5 everywhere.

**Verdict: SUPPORTED IN SUBSTANCE; the threshold is narrowly crossed.**
- Retention is 1.000 in every `head` and `head_ls` run.
- The best new_f was 0.523 (`head`, H) and 0.571 (`head_ls`, H). It was 0.515 in T and 0.541 in HT. The threshold
  0.5 is exceeded in 4 of 8 type × arm cells.
- G is partly, but not fully, linearly readable from features built for F.

**3. Expansion jointly succeeds.** Registered as: at least 3 of 4 learners in P, H and HT, and at least 4 of 6 in T;
and unseen new accuracy higher for the C encoder than for T.

**Verdict: PARTIALLY SUPPORTED.**
- **The counts fail.** Joint successes were H 4/4, P 2/4 (C designs only; Design L reached new_f 0.55–0.58), HT 1/4
  and **T 0/6**. T's new_f with expansion is 0.34–0.75.
- **The generalisation half holds, and clearly.** The C-encoder unseen-new median is 0.86 against T's 0.39, and every
  C-encoder learner (0.57–0.93) exceeds the T median.

**4. Outputs are restorable only to the extent information is accessible (refit within 0.03 of the probe).**

**Verdict: NOT SUPPORTED — the probe is the wrong instrument.** 6 of 18 runs fell within 0.03, and wherever they
differ, **refit exceeds the probe** (HT 0.83–0.93 vs 0.61–0.69; T_mass_only_307 0.92 vs 0.59).
- The probe fits one-hot labels by ridge least squares from 256 prompts. Even at t = 0, on *intact* T, H and HT
  networks, it decodes only 0.51–0.66 of the old answers from the half-buffer.
- The refit regresses the stored t = 0 **logits**, a 13-dimensional graded target, and recovers much more.

"Accessible information" therefore depends on what the supervisor stored (logits versus labels) as well as on the
features. A one-hot linear probe is not an upper bound on what readout compensation can achieve.

**5. Transport preserves dependencies better than refit.**

**Verdict: NOT SUPPORTED.** Transport has the lower dependency L1 only in H (1.90 vs 2.25). In T (1.59 vs 0.74), P and
HT it is higher.

Transport does give the best familiar retention among the active arms for HT (1.000 in all 4). But unseen retention is
only 0.49: the linear map was fitted on familiar buffer prompts only.

**6. Information matters (32 vs 256 buffer prompts).**

**Verdict: SUPPORTED FOR REFIT, NOT FOR GPM.**
- **Refit:** `refit32` retention is 0.06–0.31 below `refit100` in every type.
- **GPM:** `gpm32` is within 0.02 of `gpm`, except in HT (−0.07).

With 99% energy thresholds, 32 prompts already span nearly the same dominant activation subspace. That subspace is
small for P (W_out rank 2; doc 65 §65.2), so GPM protection is weak at any buffer size.

**7. Supplied structure helps (C-encoder learners).**

**Verdict: SUPPORTED NUMERICALLY, BUT THE MECHANISM IS DEGENERATE.**
- `gpm_supplied` retains 1.000 in P and H, against 0.29–0.30 for observation-derived GPM, with higher new_f (0.40–0.50
  vs 0.22–0.27).
- But its P and H numbers **equal** `head` exactly (H new_f 0.495 in both). Protecting dims 0–50 on residual-reading
  maps, with W_out and attention outputs frozen, leaves no movable direction that matters. So `gpm_supplied` *is* fixed
  protection.
- In HT, where release has moved the representation off the supplied layout, it is worse than observation-derived GPM
  on retention (0.88 vs 0.93).

The supplied chart is exact only for the network it was written for, and it stops describing a network once training
moves it.

**8. Temporal supervision (Experiment E).**

*Design flaw found in analysis.* In every refit arm the learner trains only through V, never through the old readout.
The learner's trajectory is therefore **identical** across refit schedules, and the final sealed outcome depends only
on the last refit. All four schedules end with a refit at t = 1,000, so their sealed results are **identical by
construction**:

| arm | sealed old accuracy, HT_6301 |
|---|---|
| `refit100` | 0.926 |
| `refit_cont` | 0.926 |
| `refit_event` | 0.926 |
| `refit_delay` | 0.926 |

The registered final-state comparison of schedules is therefore uninformative. The informative measure is retention
**during** development.

**Post hoc measure (labelled):** time-averaged monitor retention of the maintained old interface over t = 50…1,000.

| arm | T | P | H | HT |
|---|---|---|---|---|
| `unres` | 0.384 | 0.172 | 0.303 | 0.822 |
| `refit_delay` | 0.402 | 0.178 | 0.313 | 0.825 |
| `refit100` | 0.681 | 0.237 | 0.436 | 0.863 |
| `refit_cont` (every 10) | 0.714 | 0.245 | 0.444 | 0.873 |
| `refit_event` | 0.714 | 0.245 | 0.444 | 0.873 |
| `refit_sham` | 0.384 | 0.174 | 0.303 | 0.822 |
| `refit_disp` | 0.110 | 0.085 | 0.098 | 0.147 |
| `transport` | 0.646 | 0.252 | 0.626 | **0.958** |

Verdicts on this post hoc measure:

| sub-prediction | verdict | detail |
|---|---|---|
| event ≈ continuous | **holds** | identical |
| event cheaper than continuous | **fails** | it costs *more* (51,200 vs 25,600 observation forwards): the agreement check fires at nearly every opportunity, because agreement is below 1.0 almost immediately |
| delayed below periodic | **holds** | 0.402 vs 0.681 in T, and lower in every type |
| sham no better than `unres` | **holds** | |
| displacement-matched no better than `unres` | **holds** | it is far worse: random displacements of the refit's size destroy the readout |

**Early warning (detection before exam failure): NOT SUPPORTED.**
- The registered scorer counted 13 of 18 runs as early. All 13 are produced by the probe signal, which is **below its
  threshold at t = 0** (see prediction 4). It is a false alarm, and is excluded here.
- With the valid signals (agreement, logit drift, h drift):
  - signal and exam failure occur at the **same** first monitor point (t = 50) in 14 of 18 learners;
  - T_neither_304 is below the exam threshold at baseline (0.72), so it has no lead time to measure;
  - in 3 learners the signal comes first.
- Degradation is complete within the first 50 updates in T, P and H. Only HT degrades slowly enough to observe: logit
  and h drift cross their thresholds 50–100 updates before monitor failure in HT_6301, HT_6302 and HT_6303.
- **Logit drift is sensitive but not specific.** For HT_6301 it is 1.36 at t = 50, while monitor accuracy is still
  0.99.

**9. Supervisor intelligence (Experiment F).** Registered as: the trained selector's median regret is not lower than
the programmed selector's.

**Verdict: SUPPORTED, but uninformative because of a ceiling.**
- Median regret is 0 for every selector, and every selector achieves 7 joint successes.
- `expand` is the oracle choice for 14 of 18 learners, and the programmed rule always picks it.
- The trained selector chose `replay` for 4 T learners. That lowers its **mean** regret (0.009 vs 0.015) without
  changing the joint count.

Learned judgment helped slightly where the dominant rule is wrong (T), but the task offers little room for selection.

**10. No universal winner.**

**Verdict: SUPPORTED.** The best arm by median S is `replay` for T and `expand` for P, H and HT.

**11. Historical vs fresh optimizer moments** (exploratory).

| type | retention, historical vs fresh | new_f, historical vs fresh |
|---|---|---|
| T | 0.36 vs 0.35 | 0.78 vs 0.80 |
| HT | 0.79 vs 0.74 | 0.96 vs 0.95 |
| **H** | 0.28 vs **0.42** | 0.66 vs **0.90** |

For T and HT the historical moments make little difference. For H they **hurt**.

Likely explanation (not tested): H's decoder moments come from a converged run, with tiny second-moment estimates.
Adam divides the first large new-task gradients by these, which inflates early steps.

So historical optimizer state is part of the learner's developmental condition. It is not a neutral resume token.

## 66.4 Findings beyond the predictions

1. **Programmed networks are fragile to dense small updates.**
   - Under `unres`, P learners lose their old function within 50 updates, and their relative weight distance is still
     only 0.002 at t = 200 (P_C: old accuracy 0.22). By comparison, T_mass_only_307 has moved 0.13 by t = 200 and
     retains 0.44.
   - Programmed weights are sparse and high-gain. Adam moves every parameter by roughly lr per step, including the
     zeros, and the gains amplify the resulting dense perturbation.
   - Weight distance is therefore **not** a measure of functional change across construction types. This repeats the
     functional-step finding of R2 (doc 64 §64.5) under a different task and optimizer.
2. **Supervisors that react after the first check are too late.** `ads_programmed` refits at every check and turns
   GPM on at t = 100. By then most of the damage, which occurs within 50 updates, is done.
3. **The four kinds of preservation separate as the directive asked:**
   - **Weights:** `expand` and `head` preserve weights exactly.
   - **Outputs:** `transport` preserves familiar outputs in HT with weights moved.
   - **Accessible information:** refit restores outputs above what a label probe finds.
   - **Computational dependencies:** dependency profiles change under every active arm (median L1 0.3–4.2), even where
     outputs are preserved. Preserved outputs do not imply preserved computation.
4. **Universal-01's theorem (independent check on fresh instances; `runs/u2/theorem.json`): verified.**
   - Old outputs are refit-preservable **iff** row(Y) ⊆ row(F′). The hidden state is reconstructable **iff**
     row(F) ⊆ row(F′). Both hold in 60 of 60 generic cases.
   - Cases with outputs preserved but the hidden state not reconstructable exist.
   - With exact real-arithmetic containment, the refit residual is about 1e-14 at condition number κ = 1e2. It grows to
     9e-3 in float32 at κ = 1e6, to 0.41 in float32 at κ = 1e10, and to 0.40 even in float64 at κ = 1e14. Conditioning
     and precision bound finite preservation, as Universal-01 states.

## 66.5 What Universal-02 (TinyTyped arm) establishes, and what it does not

**Established (these 18 learners, this task, 1,000 updates):**
- **The conflict is universal.** Unrestricted development destroys the old function in every learner of every
  construction type.
- **Exact preservation with productive plasticity was achieved, but only structurally.** Frozen old computation plus
  new units writing into the old readout's null space did it. Success then depends on whether the frozen features
  carry canonical variables: all C-encoder hybrids succeeded, and no trained learner did.
- **Active supervision of a moving representation reduces damage but never prevented it here.** This covers replay,
  EWC, projection, refit, transport and both ADS arms.
- **Supplied structure is only as good as its match to the current network.** Where it matches exactly, it reduces to
  freezing.
- **Detection lagged damage.** In 14 of 18 learners degradation is complete before the first 50-update observation.
  Detection before failure was possible only in slowly degrading released hybrids.

**Not established:**
- That active preservation is impossible. Budgets, learning rates and regularisation strengths were fixed a priori
  (EWC λ = 100; GPM 99% energy), and were not tuned per type.
- Any claim about recurrent, procedural, self-modifying or Universal-01 polynomial learners. Those were not sampled
  (doc 65 §65.6 G).
- Any population claim.

## 66.6 Deviations, design errors and notes

1. **Refit schedules are identical at the end by construction (prediction 8).**
   - The registered final-state comparison is uninformative.
   - A time-averaged retention measure is reported post hoc, labelled as such.
   - Design lesson: a schedule comparison must be scored *during* development, or the learner must depend on the
     maintained readout.
2. **The probe signal and probe upper reference are invalid instruments.**
   - The one-hot least-squares probe is below threshold at t = 0 on intact networks. It is excluded from detection,
     and prediction 4's premise fails.
   - A stronger probe (logit regression, or more samples) should replace it.
3. **`gpm_supplied` reduces to fixed protection for P and H** (prediction 7).
4. **Monitor resolution.** 50 updates is too coarse for T, P and H, which fail within 50 updates. A successor should
   monitor every 1–5 updates for the first 100 updates.
5. **Container restart.** The sweep was restarted once by the environment and resumed without repeating completed
   runs. Run records carry no restart marker; outputs are deterministic.
6. **Sealed panel use.** Each run was evaluated once. The t = 0 baseline evaluated each learner once on the same
   panels.

**Recommended next registration (U2b):**
- functionally calibrated learning rates per type (cf. doc 64 §64.6);
- dense early monitoring;
- protection active from t = 0 in ADS arms;
- logit-target probes;
- a learner that trains through the maintained readout, so that schedule matters;
- the Universal-01 polynomial arm, once its 3.6 MB source archive is supplied.

## 66.7 Corrections to the record (Universal-03 Part A)

These corrections were recomputed from `runs/u2/analysis.json`. No run was re-executed and no value changed.

**1. Joint-success count.** The original text says "7 of 384 runs met the joint criterion. All 7 were `expand`". That
is wrong: 10 runs met it.

| arm | joint successes | learners |
|---|---|---|
| static expansion (`expand`) | 7 | H_6301–6304, P_C, P_C_R1, HT_6303 |
| progressive expansion (`expand_prog`) | **3** | P_C, P_C_R1, H_6301 |
| **total expansion** | **10** | |
| any other arm | 0 | |

The §66.2 table shows the `expand_prog` cells correctly (P 2/4, H 1/4). Only the summary sentences miscounted. The
qualitative conclusion stands: every joint success used structural expansion.

**2. Familiar-input qualification versus unfamiliar-input acquisition.** The registered joint criterion requires
new-task accuracy of at least 0.90 on **familiar** inputs only.

| measure | runs |
|---|---|
| new familiar accuracy ≥ 0.90 | 108 / 384 |
| new **unseen** accuracy ≥ 0.90 | **5** / 384 |
| joint criterion **plus** new unseen ≥ 0.90 (stronger criterion) | **3** / 384: H_6301, H_6303, H_6304 (`expand`; 0.934, 0.932, 0.900) |

The other 7 joint successes acquired G on familiar renderings but generalised it to unseen renderings at only
0.73–0.88. **Unfamiliar-input acquisition is therefore largely unsolved** even where the joint criterion was met.
Universal-03 registers the stronger criterion prospectively.

**3. Exact mathematical versus finite-precision numerical preservation.**
- **What is exact in real arithmetic.** For `head`, `head_ls`, `expand`, `expand_prog` and the P/H `gpm_supplied`
  runs, old outputs are preserved exactly in real arithmetic. In the first two, the old parameters and computation are
  untouched. In `expand`, the new units' outputs lie in null(W_U).
- **What happens in float32.**
  - The `expand` null-space projection is computed in float32 (`pinv`). The relative change in old logits is at most
    9e-7 (validation, doc 65 §65.7), not zero.
  - Sealed old accuracy equals baseline exactly on both panels in all 78 such runs.
  - Per-prompt sealed predictions were not stored, so bitwise logit identity is **not established**. "Exact" in doc 66
    means exact in real arithmetic, with argmax-preserving numerical behaviour observed on the sealed panels.
- **Everywhere else** (refit, transport, replay, EWC, GPM) preservation is approximate by design.

**4. R2 incompatible-output correction.** Doc 64 §64.8 is preserved unchanged. PR #61 independently confirms it: P/H
networks with perfect old accuracy have zero headroom under a shared single output.
