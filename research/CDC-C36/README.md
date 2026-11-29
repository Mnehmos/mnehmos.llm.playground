# CDC-C36 — Compiled semantic action schedules

Continuation of C35 (PR #133). Executed symbolic study with a shared bytes.translate kernel, 27 environments (12 historical, 15 fresh), 3 workloads per environment, and 3 randomized timing repetitions per mode. Workloads (arity,bound): (2,3),(3,3),(4,2).

## Mathematical closure

For pure deterministic finite binary operators with additive unit tree cost, let S={(a(x),b(x)): x in X} be the joint support of two complete semantic vectors. Two oriented operator tables give identical outputs on those vectors iff they agree on S. Keep one action per restricted-table equivalence class; omit classes equal to either child projection. This preserves minimum-cost semantic dynamic programming by induction: minimum-cost trees have minimum-cost children; the retained action produces the same semantic vector at the same cost. Projection outputs already have strictly smaller cost. Global unary tables can use a zero-cost dummy terminal; constant tables need only one cost-1 evaluation; diagonal maps can be deduplicated or omitted if an equal or cheaper unary construction exists. A certificate on S is sound on subsets of S, not arbitrary supersets. Cache keys must include algebra identity and support. This is not a theorem about shared DAG cost, hidden state, proof diversity or native neural networks.

## Results

| Mode | Semantic evaluations | Sum of median block time (s) |
|---|---:|---:|
| Ordered semantic DP | 258670 | 0.649667176 |
| Symmetry DP | 193111 | 0.355408355 |
| Global specialization DP | 173919 | 0.344839595 |
| Fresh support compilation | 170660 | 0.440676427 |
| Persistent support compilation | 170660 | 0.422651014 |

All 81 workload maps equal (141525 aggregate semantic entries). Global specialization saves 2.97% elapsed time vs symmetry DP (14/27 wins); 46.92% vs ordered DP. Persistent support compilation saves 4.09% vs fresh support compilation (27/27 wins), reduces misses 4804 to 2394, but is 22.56% slower than global specialization (0/27 wins). Initial compiler construction included in timings. No superiority over strongest baseline for persistent support compilation. Fresh intentionally redundant/unary grammars account for most incremental global specialization advantage.

Separate executed audit: 81 workload replays; 18 exact historical C35 map comparisons; 1024 mode qualifications against exhaustive tree enumeration across all 256 ordered pairs of Boolean binary operators; 8676 support certificate checks. Unsafe reuse of a diagonal support schedule on independent operands loses AND and OR. Audit reuses compiler implementation; no independent laboratory replication.

## Local evidence hashes (SHA-256)

- C35/results.json: 45902a1f195594758fbc571a29697de8a9c1e157a285f508b9ff4ecaadb73c3f
- C36/run.py: cce3a92d22723421fc571c647b9cd72eff7c714b9317aa6711392776eec05460
- C36/results.json: 80b6a71c47265eb8dd4b43fa6ff45c93a8f586bb58b929aa2aea68e1099ff62c
- C36/audit.py: 284e0990e799442160245fd22d8c2da6dfe3e3ace3a43746f1bb7c1186480f34
- C36/audit.json: 92d57b51114cac446205937bf78e5f99fe3675b40ea3661e0809f77cc9c69138
- C36/PROTOCOL.md: 5e0d0b79746561906d2573feabf4167cf1839f8f3014d4bd55795a28f441a1d1

Full exact source, raw timings, audit, parent results and replay are in local C36-reproducibility.zip; this commit is the evidence ledger, not the full archive. Next: economically adaptive dispatch, native kernel qualification, matched lifetime cost. Autonomous invention, native neural continuity, full ADS and RSI remain unresolved.
