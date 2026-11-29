# CIE-J01.1 — Independent audit of NEON-J01

Coordinator review; no merge, native model promotion, or RSI claim. Seven requested historical PRs inspected (#67, #83, #89, #90, #122, #124, #127); #124 report initial fetch failed and retry succeeded. PR89 raw 24 folds reaggregated for all ten policies, matching all 240 recorded regret fields. PR90 raw outcomes and source audited. No native optimizer state restored, no measured full lifecycle cost, no independent historical alpha/epsilon calibration.

## Mathematical corrections
C1: linear lower bound valid via independent fair optimal-action labels, but for >2 actions the regret under E- is B(1-P(a2)), at least B P(a1), not necessarily equal. Comparator is clairvoyant dynamic oracle.
C2: false. Constant action utilities u(z,0)=1, u(z,1)=0 (L=0), train at z=0, held at z=h>0, policy selects 0 only at z=0. eta=0, training regret=0, Wasserstein=h, held regret=1. Repair: require r(z) itself K-Lipschitz, giving held true regret <= eps_in+K*delta_W+2eta. Or use Lipschitz action-value predictor (Lhat) and greedy policy: train mean uniform prediction error e=E max_a|u-uhat|; held regret <=2e+2(L+Lhat)delta_W+2eta. No iff claim.
C3: exact one-step pure information value identity for unchanged terminal action set and payoffs, incremental costs counted once. General persistent changes need Bellman continuation values, new actions, resource effects and opportunity cost.
C4: fixed-budget geometric upper-bound minimizer valid. It is minimax only if hazard lower bound is tight, all valid candidates pass and all n checks charged. With early stopping and exact hazard s=alpha epsilon, q=1-s, J(n)=cv[(1-p)n+p(1-q^n)/s]+pLq^n; forward difference cv(1-p)+p(cv-Ls)q^n. n* is first nonnegative difference, and n=0 if difference at zero nonnegative. Without a lower bound on valid survival or actual hazard, robust viability is not equivalent to actual superiority. For safety require explicit error tolerance as well as economic threshold; empirical passes do not prove global preservation.
C5: exact utility subtraction conditional on common downstream costs, rates and utilities: (1-p)deltaFN G+p(deltaFP+rho-1)L+clearn+cfb-cpre>0. Include training, feature extraction, maintenance and verification costs in matched accounting. Strictness requires positive weighted error or cost gap.
C6: standard linear OFUL rate ~O(d sqrt(T_unc)), not generic ~O(sqrt(d T_unc)). Sound exclusion alone cannot imply zero regret on decided episodes; must certify optimality among safe actions or include preflight decision regret and check costs. Safe residual action set or exact commit shield required; no zero-safety guarantee from bandit confidence alone. Immediate reward regret does not imply persistent-state regret.
C7 remains open. Structural invariance itself has to be justified or acquired, not supplied and assumed generalizable.
Feature inversion: with true family means .9 and .1, the minimal common-reference sup-norm discrepancy is .4, not .8 (the latter is the pairwise difference).

## Historical accounting
PR89: adaptive 21/24 exact, 320 optional trials and 22016 calibration scores vs mathematical-preview4 15/24, 96 trials and 7680 scores. Mean regret .01082765 vs .00965590; adaptive held coverage 22/24, programmed 24/24. Unique historic optional teacher evaluations 384, descriptor rows 768 and correlations 5376. No new native forwards. Units cannot be converted into elapsed or complete NDU without prices; feedback-tax mechanism plausible but not isolated.
PR90: aggregate 2048 contexts. Fresh selected counts 1073503; frozen selected+shadow 1629446; online selected+shadow 1675766, before shared training 416506 and prediction/update overhead. Online pays both arms. Frozen shadow preserves common state. This is direct operation-count feedback/shadow inversion, not complete wall-clock cost.
PR67: fresh preflight trial count 973->641; partial lifecycle 10.2891->9.5315 s. Learned best-of-three 3.0860 s vs programmed 2.3233 s; different accepted outcomes. PR83 exact pruning 10368->9595 scores; trained 9813; all candidate fits already incurred. PR122 zero frozen retrieval: 11807 surrogate vs cold 11615, prior training 48279; observed objective favored zero, so not evidence of unjustified LCB collapse. PR124 fresh benefit dominated by one isomorphic graph. PR127 non-equivalent fresh quarter portfolio 1111 vs cold 909 ticks; deliberate stress 1878 vs 7874. No all-family economic claim.

## Executed synthetic diagnostic
Python standard library, seed 240119. Exact rational enumeration: 81 fixed-budget and 81 early-stop objective configurations checked against integer search. 2400 training rows / 1600 held rows (6/4 replicated synthetic strata, not genuine new computational families). Structural Bernoulli valid probability .9/.1; syntactic binary feature inverted in held rows; unsafe incumbent bit independently sampled .2 and exposed to programmed gate. G=10,L=20,cv=.5,cd=1,hazard=.5,unsafe cost=30, preflight=.1,prediction=.02, label+update=1.02. All learned arms charged 2448 training units. Full fixed verification spend even on early failures; no native computation. Two-stratum empirical estimates and bounded exploration, not OFUL or full HYB-DEV. Cost units stipulated, not measured. Not prospectively registered; exploratory after manuscript review. Strong fixed-budget4 baseline compared, true-prior gate is not a hindsight oracle.

Held NDU / false accepts / unsafe attempts:
- always abstain 0 / 0 / 0
- preflight fixed2 70 / 167 / 0
- preflight fixed4 1220 / 46 / 0
- preflight exhaustive12 -2940 / 0 / 0
- preflight syntax learned -6429.4 / 151 / 0
- preflight structural frozen 1392.6 / 16 / 0
- bounded adaptive hybrid 1330.56 / 16 / 0
- true-prior gate 3902 / 30 / 0
Matched structural frozen beats fixed4 by 172.6; adaptive only 110.56 and loses to frozen by 62.04. Both positive only in this stipulated panel; acquisition burden and feature assumptions matter. Retrospective training preflight syntax and structural both 3515.46 vs fixed4 2759; not independently held. Bounded LCB toy (safe positive utility 2, initial LCB -1, radius 3/sqrt(1+n), feedback 1): frozen 0/1000 actions, bounded 976/1000 actions and net 1950 after 2 feedback labels. Demonstrates mechanism, not explanation of historical zero-cap selection.

Next: independently derive admissible invariant features from actual native or computational discovery tasks; test a prospective family-disjoint protocol against exact strong preflight, cold and frozen controls; charge feature extraction, training, feedback, updates, safety verification, and wall-clock. Archive historical verification hazards and correction losses before applying optimal-budget claims. No generalizable transferable judgment or RSI established.
