# CIE-J04.1 — Independent verification, capacity-aware judgment

Status: mathematical audit and exact finite synthetic tests, not native training. Historical source pinned at ac087f8, PR #54 docs 69–70, analysis.json and three persistent lineage JSONs. PR #151 metadata corroborates prior J01.1 scope. No checkpoint replay or independent timing measurement.

## Closure ledger

C11: M+ under deterministic allocation of C slots, k successfully reserved/used late, stage-independent net gains G1,G2, all differential selector costs and error losses accounted. Advantage = k(G2-G1)-Csel-Derr. NEON counterexample: 13.5 versus 4, delta 9.5. Expected arrival count alone does not imply exhaustion: three independent attempts with p=.75, C=2, probability of fewer than two successes = 5/32, despite E[N]=2.25.

C11.1: M+ finite-horizon stochastic extension. If attempt succeeds with probability p, reward g, consumes one slot, else loses b and consumes none, then V_t(c)=max(V_{t+1}(c),p[g+V_{t+1}(c-1)]+(1-p)[-b+V_{t+1}(c)]), V_terminal=V_t(0)=0. Accept iff p*g-(1-p)*b >= p*(V_{t+1}(c)-V_{t+1}(c-1)). This follows by conditioning on the next transition and backward induction. For general state/action kernels use Q=E[r+V(next state)] with actual capacity, preservation, and all lifecycle costs; subtract overhead only once. Optimality is relative to known kernel, not autonomous learning or unrestricted shifts.

C12: CG diagnostic information is economically useful iff E[max_a E[Q(a)|Z]]-max_a E[Q(a)] exceeds full diagnostic costs (one-stage, no state-changing observation). Different class profiles alone do not imply positive value; if same action maximizes every profile, gain zero. Greedy approximate Q regret <=2 sup_a|Qhat-Q| pointwise (two triangle inequalities). Transfer requires held-family error control and coverage of feasible actions. No autonomous diagnosis established.

C13: M- numerical tolerance implies prediction preservation in general. Example logits (0.001,0) -> (0,0.001) within infinity tolerance .01, argmax flips. M+ if old top-two margin >2 epsilon and infinity perturbation <=epsilon, argmax preserved by pairwise difference. Bitwise implies numerical for finite outputs; bitwise and numerical sets nest inside prediction only with margin guarantee or explicit prediction constraint. Structural preservation and all-domain functional equivalence are separate. Strict preservation does not automatically reduce every displacement cost or outperform an optimal less-constrained policy under the same objective.

C14: CG rank-based slack. For old stacked linear readouts W on d-dimensional features, common preserving write space has dimension d-rank(W). Adding readout B consumes rank([W;B])-rank(W), not number of added units. All heads including fallback readouts may consume rank. A full functional or numerical certificate additionally requires correct arithmetic/implementation, domain and graph assumptions. Neither rank slack nor dead-unit count is a certificate of acquisition.

## Historical cross-check

Universal-10 Stage 1 registered method choices were HT -> cproj_broad, H -> expand, P and T -> reclaim. Stored analysis verdict 14: median regret .072621742884318 vs expand .03197776774565381, means .1212848077217738 vs .06383740156888962, joint 6 vs 8, wall 1572.167s + diagnosis 79.788s vs 782.792s. The menu did not include later distillation, and the original reclaim implementation had AdamW leakage. Not a scarce-resource comparison; no identified causal reservation effect.

Stage 2 raw lineages T_mass_only_307, H_6301, P_C: all 12 stage records have common-null dimensions 51,38,25,12, independently of whether chosen arm was expand, distill, reclaim, or fallback head. T G3/G4 fallback head still installed interfaces. Later tasks G2–G4 none qualified. Expansion was attempted at all four stages, including slack 12; it was not literally blocked. Dead native units depleted after reclamation. Counterfactual alternative lineage paths are absent. Rank loss, optimizer/representation failure, and preservation constraints all remain possible explanations; neither scarcity nor miscalibration is isolated. Finite domain prediction identity is not bitwise logits. No extrapolation beyond domain.

## Executed checks

Local Python exact fractions: 400 stage-vs-enumeration, 2025 stochastic reservation-vs-enumeration, 2640 deterministic identity, 2025 optimal dominance, 1280 information-value nonnegativity, 2401 pointwise regret bound = 10771 comparisons (overlapping finite grids; not independent samples). Deterministic delta 19/2; scarce late arrival delta -1/2; stochastic early delta 485/128; expected late count > capacity but failure-cost example delta -55/64. For the last example C=2, early five certain +2 attempts, late three p=.75, g=3, b=4, reserve one at cost .5. For scarce late arrival C=2, five certain +2 early, one late p=.25 g=12 b=0, cost 1.5. For stochastic early C=2, early n=3 p=.75 g=2 b=1, late n=2 p=.5 g=12 b=3, cost .5. No claims of prospective registration or native neural qualification.

## Next experiment (not run)

Matched persistent parent bytes, stage-order permutations, separate rank and neuron budgets, true no-head abstention, independent counterfactual lineages, cost-matched fixed expansion, fixed reservation, model-based stochastic shadow-price selector and frozen structural predictor; evaluate actual measured costs and held-family performance. Charge all branch trials, diagnostics, preservation tests, parameter/optimizer storage and failed work. Record rank increments, output bit comparisons and prediction identity independently; prohibit evaluation leakage. Demonstrate autonomous feature discovery only with learner-derived diagnostics and held-family validation. No RSI claim.
