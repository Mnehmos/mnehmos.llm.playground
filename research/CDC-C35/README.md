# CDC-C35 — Ordered equal-cost developmental transformations

Executed continuation of C34. Standalone replay.py is a tested standard-library-only reproducer of the core semantic counts. Run python research/CDC-C35/replay.py.

## Mathematical closure

For finite binary expression grammars with deterministic, compositional operators and unit additive tree cost, use the ordered pair (operator count, preorder token sequence). For a fixed finite alphabet the order is well-founded and context-compatible: strictly smaller operator count remains smaller after insertion into a one-hole context; for equal count, fixed binary arity gives equal token lengths, so lexicographic order is preserved by insertion. Apply a universally certified identity only if its instantiated replacement strictly decreases this order. This is terminating and preserves at least one minimum-cost representative of every reachable semantic function: choose the lexicographically least among minimum-cost terms, which cannot contain a reducible subterm. Induction on tree size proves that bottom-up enumeration with these prunings can construct it. Confluence and uniqueness of all normal forms are NOT claimed. Balanced variable multiplicities suffice for equal instantiated cost but are not necessary if checking the actual instantiated cost dynamically. Scope excludes hidden effects, DAG sharing cost and context-dependent costs unless separately qualified.

## Measured results

12 fresh environments, q=2,3,4,7 (q=4 is a modular ring, not a field), three operator arrangements per q. Three-variable rule discovery with size <=2, bounded synthesis size <=3, and six four-variable transfers with frozen rules. 120 retained strict rules; 604 selected equal-size rules from 1801 candidates. Rule budget 64 equal-size identities per environment.

| Procedure | Semantic evaluations (18 exams) |
|---|---:|
| Unrestricted | 351936 |
| Strict pruning | 245838 |
| Strict + ordered equal-cost pruning | 116161 |
| Semantic dynamic programming | 138246 |
| Post-hoc combined + semantic DP | 107092 |

All 18 minimum-cost maps equal, 92193 aggregate semantic entries. Independent audit: 724 retained rules, 59594 assignment checks; all 18 maps independently reproduced. Unsafe unconditional equal-rule pruning loses 17449 aggregate semantic entries and increases 64 surviving minimum costs across 12 three-variable exams.

Five randomized repetitions per three-variable environment, sum of per-environment median wall times (seconds): unrestricted 0.934258; semantic DP 0.581221; warm combined 0.947252; cold combined including rule discovery 1.644984. No general lifecycle economic superiority; DP remains stronger baseline. Single-run four-variable timings and post-hoc hybrid exploratory only.

## Local evidence SHA-256

run.py cf964f7d39724859bb8545a619fac50bd69414be339818241333b84cba223441
results.json 45902a1f195594758fbc571a29697de8a9c1e157a285f508b9ff4ecaadb73c3f
audit.json 4ed2574f873f083e68ed1340d8fae11c4d5ea855f40a60fba472ae207ac13025
benchmark.json d8d269c3c9ce4866b681f02d1601b106c6671e9dc3a9b8345bcaada1b580fb3d
replay.py 271bf1e429f4b15b7c0a15f9cf50ba3fde8e7233e361f5cf8f5e40d77629d33d

Full raw results, timing harness, audit, historical dependencies and protocol are in the separately generated local reproducibility archive; this PR contains the standalone replay and closure report, not that archive. Native neural lineage, autonomous invention of orientation, persistent lifetime advantage, full ADS qualification and RSI remain unresolved. Next: economically compiled equality reasoning against semantic DP, and matched lifetime budgets.
