# NEON-V01 independent audit
Base: CIE-V01.12 / PR 147. A-C executed in Python (NumPy 2.3.5, SciPy 1.17.0); D independently executed in JavaScript against the actual historical candidate tables. No neural updates. No general RSI promotion. Full scripts and raw A-C outputs, D aggregate timings are retained in the conversation archive NEON-V01-verification.zip; this repository commit records the audit and numerical summaries, not the full archive.

## A. L4 resolved deductively
Let n be positive, h=n², X=Z={0,...,n}, d(i,j)=h|i-j|, R identity, L=1, f(i)=(ih,n(i mod 2)). For even separations the pairwise defect is zero; for odd separations it is maximized by adjacent indices, so Delta=sqrt(h²+n²)-h=n²/(sqrt(h²+n²)+h)<1/2. For any admissible g put E=max_i ||g(i)-f(i)||. If E>=n/4, then E>=n/16. Otherwise each consecutive vertical difference in g exceeds n/2 in absolute value, and h-(g_x(i+1)-g_x(i)) >= (g_y(i+1)-g_y(i))²/(2h)>1/8 by the step-length constraint. Sum over n steps; nh-(g_x(n)-g_x(0))<=2E. Therefore E>=n/16 and E/Delta>n/8. This proves divergence with a fixed two-dimensional output and finite line metrics; the domain diameter grows. It does not claim a bounded-diameter counterexample.

Numerical SOC formulation solved by SLSQP (no installed conic solver). Adjacent step constraints suffice by triangle inequality. For n=4,8,...,40, approximate minimax errors 0.612554,1.187059,1.766378,2.347247,2.928844,3.510851,4.093114,4.675553,5.258115,5.840769; error/Delta ratios 1.243960,2.383356,3.538880,4.699075,5.861347,7.024747,8.188839,9.353387,10.518258,11.683364. Floating-point dual lower bounds within 2.1e-9 of repaired primal values; not exact interval certificates. Mathematical closure does not depend on numerics.

## B. Misspecification
Uniform points in [0,1]^d, f(x)=0.4*x0+1[x0>.85], adversarial-noise envelope .05, simulated uniform noise; L=.4, true global D=1. Estimated D=max(0,max_ij(|yi-yj|-.1-.4*dij)). For each d,n: 1000 calibration plus 1000 evaluation transcripts, 64 heldout points each. Seed 2601. Columns d,n,point failure,any failure,additive calibrated margin,heldout any failure:
1,4,.5615,1,.997671,.046
1,16,.93528125,1,.993505,.054
1,64,1,1,.031232,.055
4,4,.312234375,1,.980052,.052
4,16,.29865625,.998,.965121,.061
4,64,.206609375,.994,.054629,.052
16,4,.285203125,.998,.777378,.051
16,16,.198828125,.972,.748349,.052
16,64,.08890625,.904,.128070,.037
Inflation uses 950th order statistic of maximal nonnegative error-minus-radius across calibration transcripts. Not a guarantee of 95% heldout coverage; 951st order statistic gives finite exchangeable marginal 95% coverage for new transcripts under same law. No finite multiplicative factor on Dhat can repair every zero-Dhat case.

## C. Adaptive overfitting
Uniform finite domain of 1000, frozen error set size 200, IID with replacement, 100000 sequences, seed 2602. Adaptive candidate sets exactly 200 unseen points to 1, target zero, and agrees on all audited points. Queries 1,5,10,20,30,50: frozen survival .80228,.32746,.10795,.01146,.00104,.00003; adaptive survival 1 in all cases. Frozen theoretical .8^n; adaptive failure follows immediately, not merely empirically. Candidate commitment plus fresh audit or valid uniform/conditional confidence accounting required.

## D. Historical exact objective replay and timing
Recovered actual Boolean tables and seven archived workload row files from PR147 stack. Reconstructed all 3162 groups, 116548 instances. Independent partition subset DP, ascending seed, compulsory coordinate bounds agree with archive for every group. Gate tests seed equality with compulsory lower bound; hybrid falls back to full DP. Full solver returns optimal objective, not order reconstruction. First attempted audit failed due to misindexed compact row fields; corrected seed index 9 and exact index 21 before successful replay. Five alternating wall time runs per bin, including digit setup but excluding retrieval/reconstruction, IO and deployment. Counted units are digit extraction, partition candidate insertions and cells, compulsory scans, DP relaxations; not FLOPs.
bin, groups, exact gate, full ops, gate ops, hybrid ops, full ms median, gate ms median, hybrid ms median:
1-16,132,0,253390,43551,287351,46,7,52
17-32,1961,992,6496058,1211275,4010347,1061,161,666
33-64,1034,494,13818942,1456201,7508089,2138,194,1181
65+,35,17,154252,57997,136795,23,7,19
Totals: 1503 direct certificates, full 20722642, gate 2769024, hybrid 11942582 counted units. Sum bin medians 3268 vs 1918 ms. Negative small-group result retained. General economic gate with common setup: if G extra gate expenditure, S avoided full solve cost, I success indicator, hybrid beats full iff E[G]<E[I*S]. Relative to seed, additional planning expenditure P paid by R repeats iff R(u_seed-u_new)>P. Zero execution improvement cannot amortize positive expense by repeats alone. No held-family economic generalization or full lifecycle guarantee.

## Manuscript corrections
2.1 set-theoretic existence, not algorithmic computability. 2.2 and 2.4 proofs valid within assumptions; finite intervals require nonempty observation panel. 2.5 union bound needs frozen candidate class or valid uniform correction; adaptive proposals with fresh audits and summable conditional budgets remain sound. 3.1 overstates impossibility for restricted classes; exact positive certificate iff transcript fiber is contained in desired property. 3.2 fixed finite true defect gives finite slack, unknown defect gives no uniform bound. 3.3 product-sum recurrence correct but one expansive factor does not force exponential growth. 3.4 P,W iff false; for complete deterministic machines of at most N states compare disjoint union of at most 2N states, refinement distinguishes inequivalent initial states by word length <=2N-1. No known state bound permits hidden delayed divergence. 3.5 non-Lipschitz loss need not be unbounded. 3.6 minimax monotonicity requires fixed action class or equivalent conditions; with proper hypotheses restricted to version space, deleting center leaves endpoints +/-1 and raises radius from 1 to 2. Worst-case nondegradation is not per-target preservation. Section 4 radius alone certifies midpoint, arbitrary h requires sup_x[r(x)+|h(x)-mid(x)|]<=tau. Max radius query is not necessarily optimal: line {0,2,3,4} with f(0)=0 and 1-Lipschitz, query 4 yields worst-case radius 2, query 3 yields 1. Model refutation differs from candidate refutation.

## Ledger
L4 closed mathematically, L6 fixed/adaptive distinction strengthened, L7 corrected to fiber-based impossibility, L8 scoped, L9 bounded-state theorem corrected, L10 historical fixed-order subset independently replayed; other historical counts and native state not replayed here. B,D demonstrated only in specified distributions/workloads. Persistent native integration, autonomous structural-assumption acquisition, transferable supervisory economics and generalizable RSI remain unresolved.
