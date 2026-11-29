# CDC-B20 — Compositional feasibility factorization

Coordinator review only. Native B14 branch and Library endpoint remained unavailable on the latest check. This is a continuation of the B15–B19 discrete research lineage, not native neural development; no historical learner or optimizer modified. Primary protocol was committed before execution; a sequential refinement protocol was committed after the primary and before its execution. An initial primary execution aborted during post-search audit because the candidate decoder took the suffix modulus before removing the prefix-ID field; corrected the decoder, added an explicit round-trip/range assertion, reran the complete primary. No results from the aborted execution are presented as evidence.

## 1. Mathematical result: factorize finite developmental reachability

For a two-operation anchor with original operators a1,a2, fixed operand roles and consumer c, a proposed final syntax has two original-position operators b1,b2, l appended actions and consumer g. Under the supplied grammar (replace operator, replace consumer, append primitive; no deletion or role reassignment), the exact minimal syntactic edit distance is

d = l + 1[b1 != a1] + 1[b2 != a2] + 1[g != c].

Necessity: each additional position must be created by one append; changing either original operator or the consumer requires its own replacement. These actions cannot discharge two of these obligations at once. Sufficiency: make the indicated replacements and append the final actions in order. Repeated edits are unnecessary for reachability of the final syntax. This is syntactic minimal distance, not minimal distance to an equivalent behavior. There are 6 choices for each original operator, 24 append actions (6 operators times 2 operands times 2 orders), and 6 consumers. The number of distinct reachable syntaxes at radius 3 is

sum_{l=0..3} 24^l sum_{j=0..min(3,3-l)} binom(3,j) 5^j
= 216 + 2184 + 9216 + 13824 = 25440.

Independent edit-graph BFS exactly matches the canonical syntax set for all three sampled anchors (25,440 each, 24,389 at the third frontier). This check counts syntax, not semantic equivalence.

For observed input x and output y, write F_p(x) for the two-operation prefix, and S_s(z,x) for a fixed suffix including its consumer. Define A_s(x,y) = {z in Z13 : S_s(z,x)=y}. For each suffix, let E_s be prefix indices satisfying the edit-budget constraint, and I_x(z)={p:F_p(x)=z}. Then the observationally consistent prefix set for this suffix is exactly

E_s intersect intersection_{(x,y) in O} union_{z in A_s(x,y)} I_x(z).

The identity follows in both directions from deterministic composition and exact preimages; it imposes no monotonicity requirement on individual edits. Noninjective operators use sets, not a single inverse; multiplication by zero, min/max, threshold consumers and other noninvertible maps remain admissible. Each preimage is a 13-state bit mask; eligible prefix sets are 36-bit masks. Cache repeated preimage transformations and prefix-index unions. An empty join proves no prefix for that suffix agrees with the observations. All suffix joins empty proves no radius-3 syntax agrees with the observations. This is a sound bounded infeasibility certificate, not a global impossibility result. Nonempty joins certify consistency, not truth, unless class membership and identification are justified.

## 2. Fresh study

48 distinct target tables: 16 minimum functional edit radius 2, 16 radius 3, and 16 radius 4 (unreachable at radius 3). Two- and three-edit cases include mixed supplied operators, consumers and append edits; four-edit cases use four appends. Full-domain target exclusion checks certify minimum functional radius within the supplied grammar; target generation is offline and inaccessible to solvers. 63 attempts, 15 rejected, 455,049 candidate exclusion checks, 12,196,892 binary and 2,718,618 consumer invocations. Each task supplies identical 16 labeled inputs to all arms; remaining 153 inputs reserved from search. All arms enumerate exactly the same radius-3 candidate family, without a preview cap or early first-fit acceptance. They may short-circuit incompatible row tests. The direct baseline has no shared prefix cache, and the cached baseline is deliberately strong.

| Method | Binary calls | Consumer calls | Sum | Exact survivor syntax IDs |
|---|---:|---:|---:|---|
| Direct forward |7,016,792|1,572,639|8,589,431|899|
| Cached forward |1,411,838|1,572,639|2,984,477|899|
| Backward preimage join |1,162,489|16,172|1,178,661|899|
| Hybrid join |1,358,275|1,047,738|2,406,013|899|

Exact sorted survivor ID agreement on 48/48 tasks for all four arms. Every one of the 32 reachable targets retains an exact full-domain candidate, and none of the 16 radius-4 negatives has one. All arms consider 836,640 suffix groups covering 1,221,120 candidate syntax pairs. The pure backward join reduces primitive invocations by 86.28% (7.29x ratio) compared with direct forward, and 60.51% (2.53x ratio) compared with cached forward. These are counts of binary/consumer calls, not timing or total FLOPs. Backward join performs 2,214,402 preimage lookups, 790,327 inverse lookups, 1,102,185 union lookups, 117,320 counted index/union bit operations and 1,102,185 row intersections; 1,131,429 state-membership tests; 3,702 output-decoding checks. Its preimage, inverse, union, forward and index entry counts (summed across separate tasks, not simultaneously resident) are 1,113,461 / 85,789 / 17,594 / 23,616 / 8,528 respectively. Construction of eligible masks, list enumeration, map/string/BigInt overhead, allocation, sorting, cache memory and output extraction arithmetic are not fully charged by these counters. No measured wall time or resident memory; actual economic dominance is not established. Hybrid uses cached forward for <=2 eligible prefixes but performs more primitive calls than pure backward. This is a negative dispatch-policy result, not evidence that hybridization is universally inferior.

All 899 surviving syntaxes are evaluated on the 153 unlabeled remaining input points to group identical behaviors, without consulting truth to construct the classes. 52 distinct classes summed over tasks; 487 exact syntaxes. This extra behavior-equivalence computation costs 754,749 primitive calls per full panel (shared once for audit, charge to each independent policy if used in deployment). At 16 observations, 29/32 reachable tasks have one correct behavior; three have multiple behaviors and are withheld. Of 16 radius-4 negatives, 13 empty, two ambiguous and one falsely accepted singleton. Aggregate: 29 correct, one false, five ambiguous, 13 empty. This shows why a computational certificate must explicitly state its assumptions about target class membership.

## 3. Actual B19 retrospective continuation

Reloaded the committed 96 B19 target tables, anchors and seeds, using the original observation ordering. No reconstructed substitutes. Forward-cache and hybrid exact sets match on 96/96; in a separate registered follow-up an independently authored pure backward implementation matches all saved syntax-ID sets on 96/96. All 72 reachable B19 targets retain a correct behavior; 42/48 two-edit and 21/24 three-edit become unique correct behaviors. The 24 four-edit negatives yield 20 empty sets, one ambiguous set and three false singleton behaviors. Overall 63 correct, three false, ten ambiguous, 20 empty. 1,951 syntax survivors, 712 exact syntaxes and 136 behavior classes. Exact behavior grouping costs 1,647,810 additional primitive calls.

| Method | Correct /96 | False accepts | Primitive calls in search | Scope |
|---|---:|---:|---:|---|
| B19 residual |33|3|1,387,536|360 previews, first fit|
| B19 monotone |34|3|1,082,657|360 previews, first fit|
| B19 learned |30|3|1,423,795|360 previews, first fit, training excluded|
| B19 rollout |38|3|1,384,105|360 previews, first fit|
| B20 cached forward |63|3|6,182,515|complete exact set|
| B20 hybrid join |63|3|4,986,623|complete exact set|
| B20 independent backward join |63|3|2,650,440|complete exact set|

B19 rows are historical measured results from PR #85, not reexecuted policies; the search budgets and acceptance rules differ. Backward join searches the entire reachable syntax family and uses more primitive calls than bounded rollout. Including behavior grouping it costs 4,298,250 primitive calls (before uncounted overhead). This is a coverage/qualification improvement, not an apples-to-apples runtime or matched-cost victory. It recovers unique correct behaviors on 21/24 three-edit cases versus rollout's 2/24, without consulting any intermediate residual. B19's independently trained 16-scalar predictor and training cost remain separate; no fresh learned method tested at the exact-set budget. Backward retrospective: 4,582,586 mask lookups, 1,697,465 inverse lookups, 2,280,139 unions and row intersections, 265,503 counted bit unions, 2,553,096 state tests, 2,305,033 mask-cache entries summed over tasks. Source and raw counters preserved.

## 4. Sequential follow-up: resolving ambiguity without increasing grammar

Reconstructed all 2,850 syntax survivors across both panels. All 144 behavior/true-syntax counts exactly agree with primary results. Evaluated 436,050 candidate-output rows, costing 1,966,509 binary + 436,050 consumer invocations. Repartition the previously examined 153 points into 48 audit-pool and 105 terminal points, using a fixed seed. This is an exploratory post-primary simulation, not a freshly independent custodial exam. Compare random querying and entropy maximization over behavior classes (not redundant syntax counts); once singleton, entropy policy falls back to same seeded random ordering among still-unused inputs. Both stop at empty; both continue auditing singleton candidates up to the label cap.

| Additional cap | Random correct | Random false | Entropy correct | Entropy false | Total labels per policy |
|---|---:|---:|---:|---:|---:|
|0|92|4|92|4|0|
|1|94|4|100|5|111|
|2|95|3|103|5|221|
|4|95|1|103|3|438|
|8|97|0|104|2|864|

At cap 8, entropy resolves all 104 truly reachable tasks (fresh 32/32, B19 72/72), but falsely accepts two of 40 unreachable targets; random resolves 97/104, leaves nine ambiguous tasks overall and falsely accepts zero. Entropy requires 7,198 class prediction reads for scoring, 1,090 entropy-score evaluations, and 993 filtering comparisons, versus 1,242 filtering comparisons and no entropy scoring for random. Both share the signature-generation cost above. Importantly, entropy initially INCREASES false acceptance from four to five: distinguishing in-class hypotheses may turn an ambiguous out-of-class problem into a confidently wrong singleton. A singleton is not a model-class adequacy certificate. The two policies have identical observed label totals for each reported cap on these panels; this is empirical, not required by design. No noise, independent custodian or universal statistical superiority claim.

## 5. What this establishes and does not establish

Established: exact compositional reachability decomposition for the supplied edit grammar; sound and complete finite observational-consistency joins; preservation of every true reachable final behavior on all 104 representable targets; substantially fewer counted primitive invocations than direct/cached exhaustive forward on the fresh panel; dramatically better depth-three coverage than historical bounded search, at additional overall measured work; active entropy efficiently resolves ambiguity within the class, but is not reliably out-of-class falsification. This is programmed mathematical feasibility reasoning. It does not invent a grammar, learn arbitrary causal abstractions, guarantee preservation through intermediate states, or establish unrestricted continual development or RSI.

Not done: native B14 recovery, native causal execution and optimizer continuation, full universal 18-cell neural ADS matrix, procedural/self-modifying neural comparisons, full communication GIF series, measured CPU/memory/FLOP matched costs, fresh learned-vs-exact matched budgets, arbitrary DAG/continuous feasibility. Decisions authored without external guidance: finite domain, radius, edit grammar, target mix, 16 labels, cache layout, hybrid cutoff and audit cap. These choices bound every result. No historical weights were modified or promoted.

## 6. Next challenge — CDC-B21

Reusable feasibility machinery and open-class developmental judgment. Investigate whether transition preimages, partial evaluations and equivalence classes can be retained across tasks to amortize discovery rather than rebuild every index. Separate candidate-space compression from learned cross-family decision-making. Use exact finite proof plus fresh tasks with new grammar families, independently held target classes and non-chain DAGs; compare sound cache reuse against cold recomputation, budget-aware direct/constraint dispatch, and adaptive class expansion. Crucially, distinguish queries that resolve ambiguity within a model class from queries that test whether the class itself is inadequate. Measure complete lifecycle costs, peak memory, actual elapsed CPU, false rejections and false certifications. Recover B14 native artifacts before any neural continuation; no proxy promotion.

## Reproduce
From a checkout containing B19 and B20:
node research/cdc-b20/pilot.js research/cdc-b19/targets.json > reproduced.json
node research/cdc-b20/followup.js > reproduced_followup.json

Exact executed source; 48 fresh target tables, 144 survivor sets, 384 primary solver rows, 96 independent backward replays, 144 behavior audits, 288 refinement traces, both registrations and summaries committed. Candidate-ID decode bug in aborted first attempt corrected before reported rerun. No historical weights are included or altered.

## KISS synthesis
We tested whether a computational system could reason about combinations of changes instead of guessing one change at a time. Because the tested operations have a small finite state space, we worked backward from observed answers to determine which intermediate states could produce them. Joining these constraints with possible earlier computations identified exactly the same consistent programs as exhaustive forward search, using 86% fewer counted primitive operations. The method preserved every reachable target and recovered many of the difficult three-step computations missed by earlier bounded search, although it required more total work than that limited search. Additional observations resolved every reachable target when chosen to distinguish candidate behaviors, but two unreachable targets still appeared correct. Mathematical feasibility, identifying a computation, and recognizing when the hypothesis class is wrong are distinct capabilities. The method is programmed and bounded, not a demonstration of native neural learning or recursive self-improvement.

Social: Exact backward constraints matched exhaustive search across 48 fresh tasks with 86% fewer primitive calls. On 96 prior tasks, they recovered 21/24 three-step solutions vs 2/24 rollout, at higher total cost. Model-class uncertainty remains.
