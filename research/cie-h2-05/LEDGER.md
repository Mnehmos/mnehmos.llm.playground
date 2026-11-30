# CIE-H2.05 — independent NEON-H06 audit and eleven-problem ledger addendum

2026-11-29. Sources: user-supplied NEON-H06; prior H audits in conversation; V05 closure on PR165 (research/cie-v01-neon-v05/CLOSURE.md, blob 6a70757e1dec20243c14f4f336b6e0cdebecff54). This is an additive ledger, not replacement of Agent V's independent ledger. Historical IM08/L01 metrics remain reported (R). No neural checkpoint replay or lifecycle measurements.

## Claim audit

- H-23 M+ conditional accounting identity: compare qualified utility Q=E[Iqual U], full costs and actual end-to-end expected losses. With Q matched and common loss ell, H E[(e_stat-e_nat)ell-(c_nat-c_stat)] > B_nat-B_stat. Routing error equals answer error only if every wrong route fails and every correct route succeeds. Candidate availability is not exact selection or output correctness. The asserted universal dominance of lower error is false: B equal, c_nat=1, c_stat=10, ell=1, e_nat=1, e_stat=0 gives native cost 2 vs 10 under a soft-loss model; hard quality constraints exclude it. At hard matched qualification use feasibility first.
- H-24 M+ simplified identity: initial transfer saving plus cumulative rental saving minus interference, runtime, qualification/utility and other incremental costs. Rank contraction is a diagnostic, not a calibrated monetary loss or proof of interference. Counterexample 1 numerical net 5-0.49H: +0.10 at H=10, -0.39 at H=11; historical 1/48 does not establish these costs or causality.
- H-25 CG: programmed vs trained comparison must include signed differences in complete construction, description, runtime, storage, verification, losses and qualified utility. The abbreviated inequality holds only if other terms cancel.
- H-26 M+ full accounting identity; define gross qualified utility gain minus loss change before subtracting differential training and all supervisor costs. Avoid double billing design and external bits; price actual inference/engineering, keep side-information separately recorded and tariff sensitivity explicit. I_ext=0 alone neither proves autonomy nor is necessary for autonomous learning from ordinary observations; forbid task-specific privileged interventions after policy lock, distinguish autonomous and assisted claims. Counterexample 2 net 10-40=-30. Pseudocode requires preauthorizing observation, design, execution, verification and rollback, not a realized checkpoint cost; positive-profit e-test rejects nonprofitability, failure to cross is not evidence of unprofitability. For loss-stop use separate reversed test or escrow cap. Sequential checkpoints in one lineage are not independent causal replicates; compare matched persistent lineages and charge all branches.
- H-27 M+ two-period identity under specified fixed-price rescue and no service of q2>Q by either branch: OV=E[1{Q-q1<q2<=Q} min(V2,Bcap)]. Counterexample 3: 2-0.5*30=-13. Claimed monotonicity as Q falls is false: q1=2,q2=5,V2=10,Bcap=4, Q=7,6,5,4,3,2 yields OV 0,4,4,0,0,0. If expansion can serve q2>Q or has capacity-dependent costs, general OV=E[F(Q,X)-F(Q-q1,X)] with F(q,X)=max(0,V2-b(q,X)), b=0 if fits and +infinity if infeasible. For example Q=4,q1=2,q2=5,V=10, expansion price 2 per missing unit gives OV=4 despite q2>Q. Multi-period Bellman continuation difference, not additive pairwise options. Equality means indifference.

## New constructive boundary: capacity reserve and hard constraints

For a state s including capabilities, provenance, remaining flow and reusable stock, with feasible actions A(s) and transitions P, define J_t(s)=max_{a in A(s)} E[r_t(s,a)+J_{t+1}(s')]. Accept immediate allocation iff its qualified immediate net reward exceeds the continuation-value difference of the wait and take states, including release/reclamation, costs and risk. This is exact but does not supply an efficient estimator. If task-specific future value unbounded and arrivals unrestricted, no finite reservation threshold guarantees oracle-level regret. Two indistinguishable futures (no later task vs a later task with arbitrary value requiring the last slot) force either current missed value or arbitrary future loss for a deterministic controller; scale current reward as needed to rule out a uniform additive regret bound. No competitive ratio claimed here.

## Executed finite checks

Exact integer arithmetic, synthetic grids selected for this audit. Capacity identity: 102245 cases (14520 endpoint cases), zero mismatches. Native crossover: 62208 cases, zero mismatches; 8059 cases favor native despite higher error under soft-loss accounting. Sharing identity: 3960 cases, zero mismatches. These verify algebra on finite grids, not actual architecture quality, causal attribution or empirical generalization. No historical checkpoint training/replay. See verify.py and its stdout results in this branch.

## Cumulative eleven-problem ledger delta

1 Observational identifiability: OPEN; candidate availability does not identify correct strategy. Require distinguishing semantic observations.
2 Mathematical generalization: OPEN; all H results scoped to stated economic assumptions, not unfamiliar-task correctness.
3 Autonomous hypothesis-space expansion: OPEN; acquisition/search break-even from H04, actual discovery and accounting unresolved.
4 Computational accessibility: OPEN; separate execution correctness, semantic routing and end-to-end qualification (H-23).
5 Finite developmental feasibility: OPEN; require actual qualified interventions under full caps.
6 Computational preservation: OPEN; qualified utility and loss comparison must include incumbent preservation.
7 Developmental freedom: PARTIAL; H-27 conditional capacity option identity; general continuation model, no operational closure.
8 Complete developmental economics: PARTIAL; H-23–27 conditional identities, H-09 measured lifecycle profitability still OPEN.
9 Transferable developmental judgment: PARTIAL; economic thresholds, no verified cross-family controller transfer.
10 Persistent native integration: OPEN; native execution is not proof of semantic routing or native discovery.
11 Recursive developmental improvement: OPEN; H-26 distinguishes assisted improvements, internal generation and subsequent causal economic qualification still needed.

Prior H caveats remain: H-10 isolated bundles only (economic complementarity may not follow a DAG); escrow vs unrestricted oracle tradeoff; anytime pointwise null rejection not a minimum-mean or future-profit certificate; prior H05 sunk-cost invariant not greedy global optimality; irrecoverable provenance defeats delayed logging; stock reserve includes transient workspace. Earlier H-14–18 identifiers collide between independent and NEON checkpoints; retain namespaced cross-references, do not overwrite. H06 identifiers refer to NEON-H06.

## Next closure requirements

Recover IM08 paired candidate availability/selection/output traces with actual cost and error losses; L01 compare all 18 ADS conditions at each declared budget with fixed-schedule and unsupervised controls, sealed intervention policies, paired persistent runs, supervisor compute, observation bytes, external privileged information, failed branches and complete encoded size. Universal-10 compare always allocate, reserve, reclaim and expand under matched curriculum and resource caps; estimate continuation value only from training tasks. Report hard qualification separately from net surplus; no promotion on statistical significance alone. Heavy-tailed monitoring requires a certified tail/moment assumption or enforceable bounded costs; unrestricted finite-sample profitability certification impossible (H04-06). No full empirical closure claimed.
