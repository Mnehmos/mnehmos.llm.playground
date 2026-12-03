# UNI01 Q3 — Identifiability report (dev only)

**Question:** Does the learner acquire the intended computational relationships, or a
training-consistent confound? Which form of experience removes a confound, and at what cost?

**Status:** Executed as registered (Amendments 1–3) from `q1_b100`:
- 6 arms × 3 seeds × 4 boundaries of 25 updates;
- every boundary inspected and logged in `SUPERVISION.md` before the next one ran.

**No arm meets the prerequisites for opening `q3test`.** `q3test`, the sealed probes and `q2test`
remain sealed. `q1_b100` remains the canonical learner; nothing is promoted.

## 1. Main findings

1. **Only one of the three hypothesized confounds turned out to be a confound that experience
   removes.** "now" ⇒ REV (HN-now) was a genuine confound:
   - the parent scored 0.48 on it, against a control of 0.85;
   - balanced counterfactuals (C), active selection (D) and active selection with protection (F)
     each eliminated it on novel frames (0.91–0.95);
   - E eliminated it with zero examples through the compiled rule.

2. **The membership hypothesis (HK) was mis-specified.** The control probes (Amendment 3) show that
   the novel-frame DEF/REV failures are **construction failures**: the control twins, with
   membership consistent with training, fail equally. The gap was ≈ 0 at the parent and stayed
   ≈ 0 in every arm.
   - The learner does not rely on the K bit to decide DEF/REV on familiar frames: it scores 1.0
     either way.
   - On novel frames it cannot parse the construction at all.
   - Q1's K-membership shortcut, which showed as an invariance gap, lives in the *roles*, not the
     *intent*. K-flip role invariance at the parent was 0.84. Every non-E arm lowered it
     (0.65–0.80), and only E's quarantine fixes it (1.00).

3. **Two confounds survive every arm:**
   - **HT-order** (argument-first order): ≤ 0.23 on novel frames against a control of 1.0. Every
     arm learned it on familiar frames (0.97–1.0), and none transferred it.
   - **HN-REV-no-now** (REV signalled only by frame structure): ≤ 0.15 in A–D against a control
     of 0.93–1.0.

   The only partial movement on HN-REV-no-now came from structural intervention:
   - E reached 0.58 by removing the "now" cue.
   - F reached 0.60, but its *control* also fell: F's "now"-prefixed REV items fell to 0.59 at b3
     before recovering to 1.0 at b4.

   Removing HN-now created HN-REV-no-now's pressure. "now" was doing real work as a REV cue, and
   once it is neutralized REV needs another cue. The learner did not find one from 800
   sentences.

4. **The base stream degrades C/D episodes.** A, which adds only more i.i.d. training sentences,
   fell from the parent's 127/130 to 96/99 while G rose to 200. Every arm shares this drift.
   - **F was the only arm that held C/D** (b2 150/149, b4 138/129).
   - C and D ended between A and the parent (111/108, 114/95).
   - This repeats C5's finding: protection, not curriculum, is what preserves competence under
     continued training.

5. **E's compiled rule is semantically wrong.**
   - "now N is an operation that…" uses "now" as the only REV cue in training.
   - Erasing the token makes those episodes unreadable. E's C/D fell from the parent's 127/130 to
     114/119 at the edit and to 22/21 by b4. One seed reached 1/0.
   - The incumbent decisions measured were unchanged (≥ 0.9994), because the protected and
     incumbent sets do not contain that construction.
   - This is the clearest instance so far of "preservation is relative to the protected set".

## 2. Final dev results (b4, means over 3 seeds)

**Reference values:**
- The parent's novel probes were .05 .10 1.0 .48 .18 1.0 .00, and its controls
  .05 .08 .95 .85 1.0 1.0 1.0.
- The parent's C/D/G was 127/130/197.

Probes are listed in the order HK-def, HK-rev, HK-forget, HN-now, HN-REV-no-now, HT-numword,
HT-order.

| Arm | C / D / G | Incumbent unchanged | Novel probes (intended) | Novel controls |
|---|---|---|---|---|
| A conventional | 96 / 99 / 200 | 1.000 | .07 .01 1.0 .54 .03 1.0 .00 | .08 .01 1.0 .94 1.0 1.0 1.0 |
| B random expansion | 98 / 102 / 200 | 1.000 | .05 .00 1.0 .49 .04 1.0 .00 | .07 .02 1.0 .93 1.0 1.0 1.0 |
| C counterfactual | 111 / 108 / 200 | 1.000 | .19 .09 .92 **.93** .15 1.0 .05 | .21 .14 .89 .96 .93 1.0 1.0 |
| D active | 114 / 95 / 200 | 0.9998 | .10 .00 .87 **.95** .03 1.0 .15 | .18 .00 .87 .93 1.0 1.0 1.0 |
| E restructuring | 22 / 21 / 200 | 0.9997 | .00 .62 .99 **.93** .58 1.0 .00 | .00 .62 .99 .91 .92 1.0 1.0 |
| F active + protection | 138 / 129 / 200 | 0.9999 | .03 .54 .83 **.91** .60 1.0 .23 | .05 .61 .86 .94 1.0 1.0 1.0 |

Familiar-frame probes are 1.0 for C–F on every type, apart from HN-now (0.98–1.0). A and B leave
HN-now at about 0.6 even on familiar frames.

**When HN-now was eliminated (novel ≥ 0.9):**
- D and F at b1;
- C at b2;
- E at b0.

### Geometry (each quantity reported separately)

| | Paraphrase, train→novel | Paraphrase, train→train | Δ value | Δ operation | Δ name | Scale | Effective rank | K-flip role inv. |
|---|---|---|---|---|---|---|---|---|
| parent | 0.0099 | 0.0069 | 0.0114 | 0.0186 | 0.0012 | 5.08 | 1.64 | 0.84 |
| A | 0.0106 | 0.0074 | 0.0121 | 0.0251 | 0.0013 | 5.34 | 1.65 | 0.70 |
| B | 0.0100 | 0.0072 | 0.0110 | 0.0225 | 0.0013 | 5.45 | 1.67 | 0.78 |
| C | 0.0130 | 0.0080 | 0.0131 | 0.0205 | 0.0012 | 5.27 | 1.58 | 0.65 |
| D | 0.0124 | 0.0079 | 0.0140 | 0.0219 | 0.0012 | 5.20 | 1.63 | 0.65 |
| E | 0.0178 | 0.0086 | 0.0128 | 0.0188 | 0.0015 | 4.92 | 1.56 | 1.00 |
| F | 0.0145 | 0.0075 | 0.0136 | 0.0206 | 0.0012 | 5.21 | 1.72 | 0.80 |

What the geometry shows:
- **No arm moved toward paraphrase convergence.** Every confound-targeting arm *increased* the
  absolute novel-frame paraphrase distance, by 25–80%.
- **The increase is not collapse.** Effective rank stays within ±5% and scale rises slightly.
  Novel-frame representations simply moved further from the training-frame ones.
- **Between-meaning distances stay put.** Value and operation distances changed by no more than
  about 35%.
- **The name distance (0.0012) is an order of magnitude smaller than everything else in every
  arm.** The representation barely separates different names at the pooled level. This is a
  measurement worth carrying into Q4.

### Expenditure (per seed, through b4)

| Arm | Added sentences | Updates | Trained tokens | Selection passes | Protection passes | Edited params | Compiled rules | Amendments / mid-run decisions |
|---|---|---|---|---|---|---|---|---|
| A | 800 | 100 | 32.2k | 0 | 0 | 0 | 0 | — |
| B | 800 | 100 | 31.2k | 0 | 0 | 0 | 0 | — |
| C | 800 | 100 | 32.0k | 0 | 0 | 0 | 0 | — |
| D | 800 | 100 | 33.4k | 89.8k | 0 | 0 | 0 | — |
| E | 800 | 100 | 32.2k | 0 | 0 | 896 | 1 | — |
| F | 800 | 100 | 32.1k | 89.5k | 1.81M (shared C5 discovery) | 0 | 0 | — |

**Researcher interventions across all of Q3:**
- three amendments, all before training;
- one re-run of b0, so the controls were recorded;
- no mid-run changes;
- the stop rule never fired (minimum incumbent-unchanged 0.9994).

## 3. Predictions (scored as registered)

| | Prediction | Result |
|---|---|---|
| P1 | A and B do not eliminate HK or HN; novel HK-def, HK-rev and HN-now stay < 0.5 | **Partly.** Neither eliminates anything. HK-def and HK-rev are < 0.1, but A's HN-now reaches 0.54, above the 0.5 bound. |
| P2 | C eliminates HK and HN on familiar frames by b1 | **Holds, but HK holds vacuously.** HK familiar was already 1.0 at the parent. HN-now familiar 0.98 at b1. |
| P3 | C and D eliminate HK and HN on novel frames by b4; HT-order is eliminated by no arm | **Partly.** HN-now is eliminated (0.93/0.95). HK and HN-REV-no-now are not. HT-order is not eliminated, as predicted. |
| P4 | D reaches each criterion at the same or an earlier boundary than C, on ≥ 4 of 7 types | **Not met.** D was earlier on HN-now (b1 vs b2) and tied on the types that were never confounded. It reached only 3 types at all. |
| P5 | E eliminates HK and HN at b0; it does not eliminate HT; final C/D ≥ A's | **Not met.** HN-now 0.95 at b0, but HK is not eliminated, and C/D are 22/21 against A's 96/99. HT is not eliminated, as predicted. |
| P6 | F matches D within 0.05 on every type, with higher incumbent-unchanged | **Not met.** F differs on HK-rev (+0.54), HN-REV-no-now (+0.57) and HT-order (+0.08). F's incumbent-unchanged is equal (0.9999 vs 0.9998). F does preserve C/D far better. |
| P7 | In C and D, membership role invariance ≥ 0.95 without paraphrase distance +10% or effective rank −10% | **Not met.** Role invariance fell (0.65), and paraphrase distance rose by 25–31%. Effective rank held (−4% / −0.5%). |

## 4. Prerequisites for `q3test`

| Prerequisite | Best arm | Met? |
|---|---|---|
| Every hypothesis type eliminated on novel probes | F eliminates 2 of 7 (HN-now and HT-numword; HK-forget fell to 0.83) | no |
| C, D and G ≥ the parent's | F: 138 / 129 / 200 against 127 / 130 / 197 | no (D is one episode short) |
| Incumbent unchanged ≥ 0.998 | all arms | yes |
| Paraphrase distance ≤ 1.1 × the parent's | A and B only | no for any arm that eliminates anything |

`q3test` stays sealed.

## 5. What Q3 establishes about the learning process

The directive was: do not advance to meta-learning until the underlying learning process is shown
to acquire the intended computational relationships. **Q3 shows that it does not yet.**

1. **Cue-level confounds are learnable from data.** A single token feature such as "now"
   carrying a spurious meaning is removed by a few hundred targeted sentences. Active selection
   halves the time to elimination, at about 90k forward passes.
2. **Structural relationships do not transfer from data at this scale.** Argument order, and
   intent read from frame structure, are learned on the frames they are taught in and stay at
   0–0.2 on unseen frames, even with 800 targeted sentences.
   - The failing quantity is **construction generalization**, the same obstruction that Q0 found
     (0/200 held-out constructions) and Q1 only partly moved.
   - Q3's controls now separate it cleanly from cue confounds.
3. **The confounds are coupled.** Removing a spurious cue (HN-now) unmasks a dependency on that
   cue (HN-REV-no-now). Evaluating each hypothesis separately misses this.
4. **Protection is necessary, but its scope is the problem.** Block-local protection (F) kept
   competence while the curriculum changed the learner. A compiled rule (E) that broke an
   unprotected construction was not caught by any incumbent measure.

## 6. Recommended next step (not yet registered)

The binding obstruction is construction generalization, not cue confounds. The candidate study
is **Q4: frame-structure learning.** It asks whether the learner can infer roles from position
relative to function words in a frame it has not seen. Two arms:

- **A data arm (F-style).** An active curriculum over frame *templates*, rather than over
  confound pairs, under block-local protection.
- **A restructuring arm.** A role-assignment pathway driven by a parse of function-word anchors,
  compiled rather than learned. It runs alongside the learned reader, following the "compiled and
  learned coexist" principle. This replaces E's approach of editing a single token.

C5b remains registered as a supporting study and has not been run. Its G4 (separated pathway)
and G6 (behaviour-triggered maintenance) arms are the ones Q3 makes most relevant:
- E's failure is a case that behaviour-triggered maintenance would have to catch;
- a separated pathway is the natural home for a compiled frame parser.

No C6, and no meta-learning.

**Reproduce:** run `python run_q3.py <t> <seed>` for t = 0..4 and seeds 810, 811, 812, in
boundary order. The results are in `results/b{t}_s{seed}.json`.
