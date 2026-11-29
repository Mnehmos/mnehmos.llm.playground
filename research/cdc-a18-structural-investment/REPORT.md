# CDC-A18 supplemental: structural developmental knowledge and investment

## Scope
Continues the A18 transfer experiment's scientific question, not its neural checkpoints. Prior transfer script stored no supervisory state. No historical neural tensors modified; no promotion. Two prospectively registered finite exact binary identification experiments, 29,760 policy episodes, 4,320 distinct problems. Reproduce with `OPENBLAS_NUM_THREADS=1 python run.py`, `python pruning.py`, `python audit.py`. Timing varies; stored traces deterministic in this environment. Registration hashes also bind the previous transfer source/results/protocol.

## 1. Structural transfer without stable observation positions
12 lineages, 160 episodes each, eight policies. Fresh row and column permutations on every episode, 64 hypotheses, 128 queries; threshold pilot, interval/random/sparse transfer blocks in rotated order. All 15,360 correct. All six binary code columns guaranteed distinguishability (a researcher-supplied restriction). No policy receives the family label or permutation. Frozen and updated arm selectors use identical 40-episode round-robin pilot and exact weighted cost of past episodes, then select budget from 1/4/16/full. Updated explores every eighth episode. Positional control uses full greedy pilot and frozen positional ranking. Entry-equivalent cost = candidate/retention/lookup entries + 512*oracle queries; not FLOPs. Shared setup 1.124441 CPU seconds and 1.127822 wall seconds per policy over all 1,920 environments.

| Policy | Queries | Entries | Proxy total | CPU seconds excluding shared setup and serialization |
|---|---:|---:|---:|---:|
| cold |11520|31000320|36898560|0.298903|
| random |98551|1606078|52064190|0.595494|
| sample1 |12353|13020466|19345202|0.302627|
| sample4 |11977|10519437|16651661|0.276264|
| sample16 |11746|9821754|15835706|0.254919|
| frozen |11850|11989599|18056799|0.324595|
| updated |11885|12374765|18459885|0.279179|
| position |11821|16551115|22603467|0.338895|

Updated proxy worse than frozen in 11/12 lineages, aggregate +2.23%. Updated wall time happened to be lower; do not infer a robust timing advantage from one execution. Frozen and updated both lose to fixed sample16 after pilot expenses; in test alone frozen 12,943,704 versus sample16 12,820,606. Random wins proxy at query prices 0 and 64, sample16 at 512 and 4096. No universal best policy. State serialization CPU 0.007898 s across all 96 states; payload 98,258 bytes including unused arrays and metadata. Policy timers include initialization, scoring, bookkeeping and verification; traces and result export outside policy timers. No real external observation cost measured.

## 2. Certified structural knowledge
On fresh seeds 100..111, 40 problems in each of five families (including novel hierarchical masked queries), compare full greedy and guarded 16-query sample with/without permanent retirement of constant queries, and packed full greedy with/without retirement. All 14,400 episodes correct. All four full-policy traces exactly identical on 2,400 worlds. Packed construction charged in measured runtime; logical entries do not measure packed machine work. Full and sample baselines use same implementation within matched pairs.

| Policy | Queries | Logical entries | CPU seconds | Wall seconds |
|---|---:|---:|---:|---:|
| full |14400|38750400|0.584395|0.586344|
| full prune |14400|32879136|0.522594|0.524681|
| packed |14400|38750400|0.484778|0.485941|
| packed prune |14400|32879136|0.445107|0.447202|
| sample16 |14943|11625513|0.565977|0.568009|
| sample16 prune |14692|7142993|0.373687|0.375053|

Sample retirement reduces logical entries 38.56%, queries 1.68%, policy wall time 33.97%. Add common setup wall 1.728820 seconds to each: matched lifecycle wall 2.296829 vs 2.103872 seconds (8.40% lower). Result output excluded, simulated oracle. New hierarchical family sample retirement: mean queries 6.727 -> 6.352, entries 3186.060 -> 2460.069; random dense family identical query and entry count, slightly higher CPU with retirement. Sparse: mean entries 13203.850 -> 5854.896. Full retirement reduces scoring entries without changing selected queries, packed reduces popcounts 1,807,200 -> 1,089,744. All these elapsed differences are empirical, not machine-independent complexity claims.

## 3. Mathematical closures
**Constant-query retirement.** For exact observations and nested version sets W subset V, if h(q)=c for all h in V then h(q)=c for all h in W. Such a query cannot distinguish survivors at any descendant. For a finite distinct-row dictionary and non-singleton V, some unused query has positive split: otherwise any two survivors would agree on every column (used columns already agree). Full greedy choosing maximal smaller partition, with fixed tie ordering, never chooses a constant query; removing known constant queries therefore leaves its trace unchanged by induction. This also proves scoring-entry nonincrease for the full retirement variant, without assuming any family distribution. It does not imply wall time nonincrease, or equal traces for sampled policies. Multi-valued extension holds with any criterion strictly preferring a nontrivial partition to a constant one. For noisy deterministic responses, identical predicted response sets provide no discrimination under the same uncertainty model, but can still expose model misspecification.

**Scope and counterexample.** If V consists of functions (q1,q2)=(0,0),(1,0), q2 is constant and can be retired for in-class identification. An out-of-class target (0,1) is identified incorrectly after q1; q2 would falsify the entire model. Likewise expanding V by (0,1) invalidates q2's retirement certificate. Cache validity requires a subset relation or recertification. Do not retire falsification queries simply because they are uninformative inside a current class. No finite ordinary test certifies an unrestricted class. Maintain separate in-class identification and out-of-class validation obligations.

**Permutation and sampling.** Under independent uniform relabeling of m query positions, any fixed k-subset based on previous tasks is a uniform k-subset of current semantic queries. For b informative queries, probability of hitting at least one is 1-C(m-b,k)/C(m,k); no positional transfer advantage in expectation for such a fresh subset. This only applies to a fresh sample independent of current semantic ordering conditional on the state; fixed episode order filtered adaptively is not asserted to have this probability at every later step. If all remaining queries distinct-row separate, guarded fallback ensures a positive split and exact identification in at most N-1 informative observations; balanced six-bit columns make six observations possible here. Greedy lower bound ceil(log2 N) is a worst-case bound, not every-path necessity.

**Investment.** For a rule with investment B and future cost savings s_i=C_i-R_i (including verification and maintenance), reuse is economical iff sum s_i>B. If B<=B_U and s_i>=s_Li, sum s_Li>B_U is sufficient; if B>=B_L and s_i<=s_Ui, sum s_Ui<=B_L rules out strict savings. Bounds must be justified; past means are not guaranteed future bounds. Two indistinguishable historical streams can diverge into future tasks favoring opposite arms. Hence no universally profitable update decision from past costs alone without assumptions on future workload. General structural retirement proves validity, not economic profitability; overhead must be paid. For full greedy, count saved score entries exactly as sum over states |V_t| * (# retired columns still otherwise eligible). With entry price p, known overhead H, net positive only when p*saved_entries>H, under this cost model.

## 4. Replay and limits
Independent set-based replay of all 29,760 episodes and 268,938 observations: every response, survivor count, terminal target verified; full greedy decisions independently rechecked. Same generated environments and same author, not independent custody or new exam. Full code, results, states, traces, logs and manifest packaged. No ADS factorial, no autonomous discovery of structural rule, no historical neural integration, no optimizer state continuation. User did not specify pricing, finite world family, or 16 sample size: researcher choices registered prospectively. Subsequent priority: discover retirement-like invariants from observations and certify them under hypothesis expansion, then learn when to apply them without overhead; measure across native persistent systems. A19 deferred.

Evidence archive SHA-256: `404e8167b8f6613a46325ec4fc5fd617b2231fe97c6bfa714fc2cd718605811c`. Complete local archive delivered in research conversation; not committed here.
