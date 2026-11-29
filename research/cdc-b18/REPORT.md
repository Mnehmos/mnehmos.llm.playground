# CDC-B18 — Mismatch-driven computational repair and generative abstraction
Coordinator review only; no promotion or merge. Actual B14 native checkpoint remains unrecovered (no matching branch or B14 Library folder found); B18 continues B17's discrete experimental branch, not the native neural lineage. Primary protocol committed before execution, diagnostic protocol committed after primary and before diagnostic.

## Primary
48 seeded independent six-task curricula, 288 targets, nine policy arms, 2,592 decisions. Supplied imperfect two-operation anchors, six binary operations and six consumers on Z13^2. 240 target functions provably differ from anchor and all one-edit neighbors but are reachable in two edits; 48 additional three-append targets excluded from the two-edit reachable class by exact offline checks. Same 12 discovery and four challenge labels, 153 disjoint exam pairs, 240 unique syntax previews maximum per bounded policy. No exam feedback. Initial anchor supplied rather than discovered; this measures conditional repair. Target generation used 347 attempts, 59 rejected, 95,867 offline equivalence checks and 771,770 primitive calls. This cost is separate from developmental policy work. Target truth tables and final controller states preserved.

| Policy | Correct /240 representable | False accepts /288 | Previews /288 | Primitive calls /288 |
|---|---:|---:|---:|---:|
| Random restart paths |115|7|52778|2702347|
| Local random |84|6|58824|2966531|
| Residual-guided |144|8|45917|2299817|
| Persistent residual |151|8|45182|2257451|
| Learned |84|9|56608|2728279|
| Learned reset |84|6|58824|2966531|
| Hybrid |143|8|45611|2277803|
| Shuffled residual |103|6|54717|2749745|
| Uncapped local search |236|9|137781|7203843|

Residual-guided repair (12-label mismatches rank parents) improves over random restart and local-random search while requiring fewer previews. Shuffled-label control achieves 103 vs 144; the control retains true-label candidate fitting and alters ordering only, not a full label randomization. Persistent edit counts add seven qualifications versus residual-only and save 735 previews. Learned parent ranking uses 14 weights, 11,163 scoring evaluations and 45,445 SGD-style updates; hybrid uses 11,163 scores and 34,448 updates. Learned target is observable child mismatch improvement, not exam qualification. Parent order is fixed within each task; updates affect later tasks only. The learned-reset arm therefore has zero-weight ordering identical to local random, despite incurring 47,661 updates; it is an initial-state control, not a strong within-task adapting comparator. The hybrid learned scores only break residual ties. This negative result does not rule out different learned policies, features, or training targets. Memory counts are a 12-scalar symbolic store (3 single-edit and 9 paired-category counts). All arms receive 4,608 label exposures, shared across arms; not independent measurements. Primitive counters include common anchor diagnostic and search evaluations but exclude exam checks, candidate construction, sorting, memory allocation and scoring/update arithmetic. Restart eagerly constructs possible paths before random ordering; generated but unvisited paths are not charged as previews. Counts are not total FLOPs, wall time or measured bytes; the full-search reference is deliberately unmatched. Duplicate syntax proposals recorded separately. First consistent fit can be wrong even in the representable class.

| Phase | Restart | Local random | Residual | Persistent residual | Learned | Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| First /48 |20|16|30|30|16|30|
| Related /96 |49|35|56|60|33|56|
| Changed edit family /48 |24|19|32|32|18|30|
| Changed-family related /48 |22|14|26|29|17|27|

Residual direction transfers to changed families without historical learning; persistent memory does not improve first encounter with changed family (32/48 each), only related tasks. No exact acquisition of deeper targets in any arm (excluded from allowed repair depth); 3–5 false accepts per arm on those 48. Even uncapped search fails four in-bank tasks through early observationally consistent wrong fits.

## Post-primary exact feasibility diagnostic
For each anchor all one-edit neighbors were assessed, and legal second-edit descendants checked for full-domain equality, short circuit after first true child per parent. All 240 representable tasks confirmed at least one viable parent and all 48 deeper targets confirmed none. 454,118 child checks and 9,314,365 primitive calls, separate expensive oracle analysis, not available at development time.

| Diagnostic | All representable 240 | Residual successes 144 | Residual failures 96 |
|---|---:|---:|---:|
| Mean best viable parent rank |7.075|1.9375|14.78125|
| Viable parent ranked first |92|90|2|
| Viable parent in top five |140|137|3|
| Some viable parent strictly reduces anchor mismatch |181|139|42|
| Some viable parent attains global minimum one-edit mismatch |115|112|3|

59/240 have no strictly improving first edit on the observed mismatch metric, despite a true two-edit path. 125/240 have no viable minimum-mismatch first edit. Rank and success are mechanically related to the search order and cap; the stratified comparison is descriptive, not a prospective classifier. These demonstrate discrete local obstruction, not a continuous neural loss-landscape theorem. The deeper 48 verify the capacity exclusion only within the supplied grammar and two-edit horizon. An improvement step may be incompatible with any exact two-edit solution, and a useful first step can increase mismatch or leave it unchanged. The oracle cost greatly exceeds ordinary repair cost; an economical predictor of viability is still needed.

## Mathematical interpretation
For observed inputs O, define d_O(h,f)=sum_{x in O} 1[h(x)!=f(x)]. Let N(h) be allowed one-edit neighbors and V_2(h,f)={g in N(h): exists q in N(g), q=f on the full domain}. A finite two-edit solution exists iff V_2 nonempty (for exactly two edits). A strictly decreasing first step toward an exact solution exists iff min_{g in V_2} d_O(g,f) < d_O(h,f). The residual rule selects from all neighbors, not V_2, so neither small d_O nor strict improvement certifies viability. A one-step best-residual policy can be trapped by nonmonotone dependencies. Diagnostic V_2 requires true domain labels and is not a deployable certificate. Observed failures do nonetheless contain directional information, as evidenced by paired residual-vs-shuffled and random controls.

## Next research gate
B19: nonmonotone developmental feasibility and economical lookahead. Compare fixed breadth, diversity-preserving beams, cost-aware second-order/discrete two-step residual prediction, adaptive depth escalation, learned viability estimates, and sampled rollout at matched costs. Use fresh held edit families, including unseen deeper paths and exact capacity-negative controls; evaluate false preflight rejections and missed beneficial nonmonotone moves. Preserve historical native checkpoints if recovered; do not substitute this symbolic pilot for native neural plasticity. Full universal 18-cell ADS matrix, procedural/self-modifying neural arms, native optimizer continuation, causal native inference and communication GIFs remain incomplete. No RSI claim.

## Reproduce
node research/cdc-b18/pilot.js > reproduced.json
node research/cdc-b18/diagnostic.js > reproduced_diagnostic.json
Primary source executed before recording outputs; diagnostic reloads target and row files. Summary, target tables, final weights/memory and 2,592 rows committed. Seven row shards: 0,400,800,1200,1600,2000,2400. No historical native artifacts modified.

## KISS
We tested whether a mathematical failure can guide the discovery of a better computation. Every task began with an imperfect program, and the system had to find two changes that repaired it. Ranking candidate changes by their observed mathematical errors recovered 144 of 240 possible computations, versus 84 for random local search. Remembering successful kinds of edits increased that to 151. The learned ranking policy did not outperform the simple rule. We then checked every possible two-edit path using the full mathematical domain. In 59 tasks, every first step capable of reaching the exact answer failed to reduce the observed error. This exposes a limitation of improvement-driven development: a computation may need an initially unproductive change before a useful one becomes possible. The next problem is finding these paths economically, without relying on an expensive exhaustive oracle. These results concern a supplied discrete grammar, not native neural acquisition or recursive self-improvement.

Social: Residual-guided mathematical repair solved 144/240 tasks vs 84/240 random local search; memory raised it to 151. Yet 59 tasks had no strictly improving first step toward an exact solution. Development needs economical nonmonotone lookahead.
