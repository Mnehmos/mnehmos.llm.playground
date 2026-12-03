# UNI01 methodology: lessons made mandatory

Three apparent improvements in UNI01 turned out to be misleading. Each one is now a standing
control. A result that lacks the control for its kind of claim is reported as *unqualified*.

| Apparent improvement | What it actually was | Where it was found | Mandatory control |
|---|---|---|---|
| Syntactic generalization (dev C/D 0 → 64%) | A K-membership shortcut in role assignment, plus selection on dev constructions (sealed test C/D ≈ 10%) | Q1 Amendments 5–6, closure | Causal ablation of every non-linguistic input; counterfactual invariance; a sealed suite with disjoint constructions; no claim of generalization from dev |
| Large intervention effects (s02: C 0 → 40) | A favourable draw (C 3–11 on four other streams) | Q1 Amendment 6 | At least 3 stream replicates for any effect that decides a promotion; matched conventional control on each stream |
| Semantic convergence (paraphrase ratio 0.67 → 0.07) | Expansion of between-meaning distances; paraphrase distance on novel frames unchanged | Q1 S14 | Report the numerator and denominator of every ratio in absolute terms |
| Invariance preserved by projection (ratio 0.66 → 0.13) | Again denominator expansion; absolute paraphrase distance rose | Q2 C5 b0 | Same as above, applied to my own reports; a stated ratio without its parts is not reported |
| Subspace rotation during development (overlap 0.33) | Randomized-sketch instability: two sketches of one state overlap 0.35 | Q2 C5 b2 control | Sketch-to-sketch overlap at the same state as the floor for any subspace-change claim |
| Composable developmental directions (cos 0.87–0.998) | Inherited Adam momentum, plus near-linear local dynamics | Q2 Phase A, Amendment 1; confirmed by Phase C1 (fresh-Adam joint-vs-sum distance 0.48) | The optimizer-state control set below; joint training as the comparison for any composition claim |

## Development is a transformation of (θ, Ω)

(θ_{t+1}, Ω_{t+1}) = D(θ_t, Ω_t, g_t). With Adam, g = 0 still moves θ, because
m ← β₁m and v ← β₂v and the update m̂/√v̂ stays non-zero. A parameter displacement is therefore
a property of (objective, history), not of the objective alone.

**Optimizer-state controls,** required for any claim about developmental directions, their
composition or their reuse:

| Control | Isolates |
|---|---|
| no update | the parent |
| zero-gradient update with inherited Ω | inherited drift |
| reset first moment | directional momentum |
| reset second moment (with its own bias-correction counter) | adaptive scaling |
| reset both moments | adaptation without history |
| SGD without momentum (step size matched to fresh Adam's first-step norm) | ordinary gradient additivity |
| first-order direct edit (a single step along the parent gradient, norm matched) | the intervention without an optimization trajectory |
| matched joint training | whether composition adds anything over training on the summed objective |

Subtracting the zero-gradient displacement is diagnostic only. It does not remove interactions
between gradients and inherited moments.

## Separate the four properties

A capability claim states which of these was measured. They are not interchangeable.

1. **Semantic invariance:** the output does not change under meaning-preserving changes
   (identifier, paraphrase, K membership).
2. **Representational accessibility:** the information is decodable *across constructions*
   (cross-construction or LOCO probes, never random folds).
3. **Computational correctness:** episodes and programs are right on a sealed suite.
4. **Developmental accessibility:** the capability can be acquired by a bounded intervention while
   preserving incumbent competence:

   A_ε(S) = {δ : L_inc(S+δ) ≤ L_inc(S) + ε},
   D_B(S, T) = sup over δ ∈ A_ε(S) with c(δ) ≤ B of [L_T(S) − L_T(S+δ)].

   This is estimated empirically by the best target gain found under a preservation constraint
   and a cost budget, with the search procedure and its cost reported.

## Supervision identifiability

Repeated language failures share one cause. The training distribution does not identify the
intended computation, so the learner picks *a* function consistent with the data:
- in Q1, the slot and the type of a token are confounded;
- the K bit and REF are confounded;
- "now" and REV are confounded.

More i.i.d. data does not fix this. The remedy is to name the competing hypotheses and supply
observations on which they disagree (Q3).

## Preservation is relative to the protected set

Preservation measured on a protected set says nothing about capabilities outside it (Q2 C5:
G and dev C/D moved independently of 600 protected sentences). Every preservation claim names its
protected set and reports at least one unprotected capability panel.

Q3 E is the sharpest case. A compiled rule erased the only REV cue in one training construction.
Dev C/D fell from 127/130 to 22/21, yet incumbent decisions stayed ≥ 0.9994 unchanged. A
structural edit must be checked on every construction that contains the edited feature, not only
on the incumbent set.

## Probes need control twins

A failure on a counterfactual probe does not show that the learner uses the confound. Q3's HK
probes failed at 0.05–0.10, but their control twins (the cue set as in training) failed equally:
the failure was a construction failure. Report the identifiability gap (control − probe) beside
every probe. Removing one cue can unmask a dependency on it (HN-now → HN-REV-no-now), so coupled
hypotheses are probed together.

## Accounting

Total developmental expenditure includes:
- rejected sprints and controls;
- verification and diagnostic computation, which was 18× training in Q1;
- researcher modifications: amendments, instrument corrections, edits.

Accepted updates are developmental age, not cost.

## Unchanged rules

These continue to apply:
- one canonical lineage (`q1_b100` is the parent);
- registration before execution;
- amendments, never edits;
- sealed suites measured once;
- origin labels on every capability.
