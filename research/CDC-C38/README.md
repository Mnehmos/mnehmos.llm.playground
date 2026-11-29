# CDC-C38 — Certified semantic quotienting

Continuation of C37 (PR #140). Executed 72 workload conditions across 21 fresh grammars, q=2..8, including nine Boolean scaling conditions. Three randomized repetitions per mode. C37 packed global DP versus orbit DP using identical tables and evaluation kernel. All 72 full minimum-cost maps equal (295092 aggregate entries, 63359 orbit representatives). Semantic evaluations 356425 -> 91400; pair calls 56910 -> 14215; permutation applications 323481. Sum of per-workload median times 217.649 ms baseline versus 4043.990 ms orbit, 0/72 wins. Full maps materialized, so no measured memory compression. Negative control omitting relative alignments loses 278708 entries, no increases among survivors. 21 brute tree reference comparisons.

Post-hoc C38B replay on same 72 workloads, three randomized repetitions, four modes: packed 229.349 ms; original orbit 4110.457 ms; native axis transpose 774.074 ms; generator traversal 1397.678 ms. All maps equal. Native wins 1/72; generator 0/72. On scaling subset generator reduces permutation applications 61501 -> 39033 and original orbit time 157.711 -> 30.040 ms, still slower than packed 8.495 ms. Timings include compiler, permutation setup, expansion and map materialization, exclude separate audit, imports, startup and serialization. No economic superiority.

## Mathematics
Let finite group G act on assignments and hence functions by precomposition with inverse. Pure pointwise operations commute with the diagonal G action. If terminal library and costs are invariant under G, relabeling expressions preserves cost; inverse relabeling gives equal minimum costs within each orbit. For operands u=g.a, v=k.b, h(u,v)=g.h(a,g^{-1}k.b). Thus one representative of a and all relative alignments of b suffice. Induction over additive tree cost yields complete minimum-cost reconstruction. Operand reversal requires transposed tables, as implemented. No assumption of independent operand invariance. XOR(x,x) loses XOR(x,y) when independent relative alignments are omitted. Unequal leaf costs can invalidate quotienting. Further theorem: with stabilizers H_a,H_b, relative alignments may be restricted to one representative per double coset H_a\G/H_b, since stabilizer of a maps results to the same orbit. This extension is not implemented. Orbit-stabilizer gives orbit size |G|/|H_a|; explicit map reconstruction requires an output record per distinct function. Adjacent transpositions generate S_n, so orbit traversal under them is complete and needs at most (n-1)|orbit| attempted edges.

## Audit and provenance
768 mode comparisons against independently enumerated trees for all 256 ordered pairs of Boolean binary operators, 240 orbit-stabilizer checks, explicit XOR negative control, verified C37 and C36 source/results hashes. No external replication. Local artifact SHA-256:
- run.py 8c1449667afea7ac457d62dff8a26832cecdc2383f5bdac2e4381231932f6b9e
- results.json d3f76ab782b9673791362772c846651001a5685e9db544bfeeda9de47cddabf1
- supplement.py ff6d37d3119607844ffc60e3cff3ab8cd544806b25df6a37481219b792f256e3
- supplement.json 00d139798a00bb7441e4f13ee7dce732737506e38f51c113b01346c8207feb77
- audit.py 7c1e880f5e47892ba1679ca590fac8f9c68be4571c21ec482e1a24157299016b
- audit.json 92d5bd6905cf09c94c58e678c1ebb533888f9a3f27ed862207126703afc4b44b

Full reproducibility archive separately provided. Researcher supplied group and implementations. No native neural continuity, learned dispatch, autonomous symmetry discovery, full ADS, persistent advantage or RSI claim. Next: stabilizer/double-coset compression and demand-driven reconstruction under matched query semantics and lifetime costs, automatic discovery of admissible group actions.
