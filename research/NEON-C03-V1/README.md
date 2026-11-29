# NEON-C03.V1 — Independent mathematical and native verification

Parent PR #149 (f8f71529ce7df285b6045e848b6265c1b280db08); all seven hashes of its recovered archive verified. Original NEON-C02 QUAL specification and historical exhausted Universal-10 checkpoints unavailable. New replacement QUAL, not historical replay. C++ bounded Boolean engine reimplementation extends parent method. No native neural lineage changes.

## Mathematical closure

C10: positive-ray folding in an isolated affine/ReLU/affine block is exact in real arithmetic, not generally bitwise FP. Approximation bound sqrt(B²+1) sum_j ||v_j|| ||a_j-alpha_j a_i||. Nonzero incoming and zero outgoing weights do not guarantee nonzero gradient; frozen packed tensor rows require explicit optimizer-state isolation. Oddness alone is insufficient for arbitrary scaling. No renewable Task 5 acquisition demonstrated.

New theorem: group nonconstant ReLU rows by unoriented hyperplane H, with positive and negative scaled output sums P_H,N_H. ReLU(-z)=ReLU(z)-z gives f=affine residual + sum_H (P_H+N_H)ReLU(z_H). Each nonzero kink coefficient forces a derivative jump on H away from other hyperplanes. Thus exact minimal nonconstant ReLU width with unrestricted affine skip equals number of nonzero kink hyperplanes (all R^d, one hidden layer). Without skip, constructive upper bound adds 2 rank(linear residual). Not a deep-network or reachability guarantee. Executed 200 exact rational cone cases (5400 inputs), 100 affine decomposition cases (4900 inputs); FP32 reassociation and zero-gradient counterexamples.

C11: moving operator labels requires joint orbits G \ (S_k x O_1 x ... x O_k), not operand-only quotient. Fix first operand, then operator under its stabilizer, then align subsequent operands under prefix stabilizers. Exact conjugation, terminal closure, cost invariance, additive increasing tree costs imply minimum-map preservation by induction. Fixed-label subgroup alternative valid. MAJ self-dual; MUX not self-dual without data-branch swap or conjugate label. Input negation requires terminal closure. Group growth need not strictly compress. Independent 64 labelled triple orbit tests, 666 orbits.

C8: exact work preflight. For positive costs and operators of arity >=2, every child of transition at budget B has cost <=B-2. Compute exact pilot map through B-2. Let F_j denote exact min-cost j layer. W_G(B)=(1/|G|) sum_g sum_{sigma fixed by g} sum_{sum j_i+c_sigma<=B} product_i |Fix(g,F_{j_i})|. This counts all labelled ordered transition orbits without target synthesis; ordinary baseline counts include commutativity multiset pruning. Exact count is not a latency or economic certificate.

C12: substituting cache-tier latencies is conditional algebra, not a guarantee of latency determinism from size. Same footprint different access pattern refutes universal drift-elimination. Safe promotion needs independently justified baseline lower and transformed upper cost bounds incl. qualification/maintenance; otherwise abstain.

## Executed native research

101 workload conditions, nine families, n=3,4, B=7,9,11 (some expensive signed n4 B11 omitted); 909 randomized timed runs in final engine, 107432 full map entries per mode, 322296 recursive witness checks; all maps equal. 909 preflight runs and 303/303 exact predicted counts. Optimized packed baseline specialized operators and commutative/majority pruning. Group methods enumerate labelled ordered orbits. Timing includes setup, search, expansion, excludes witness audit. No actual RSS or target reconstruction timing.

| Mode | Aggregate median ms | Evals | Representatives |
|---|---:|---:|---:|
| Packed | 16.131019 | 2212942 | 107432 |
| Permutation | 48.323157 | 315634 | 8487 |
| Full discovered candidate group | 72.257385 | 54049 | 2911 |

Full group 97.56% fewer evaluations vs packed; 77/101 strict representative reductions vs permutation, 24 ties; 18/101 timing wins vs permutation, 3/101 vs packed, all latter n3 signed B11. Group size 6–768; n4 positive AND/OR and NAND/NOR 48, signed 768. MAJ+MUX without dual label and unequal-cost AND/OR 24 positive, 384 signed. No open-class symmetry invention. Full setup 61.408ms of 72.257ms; no operational superiority overall.

Cache proxy: 20 footprints 8KiB–64MiB, sequential/random cycles, 3 repetitions, 120 native measurements. 32MiB sequential 1.391ns vs random 117.857ns; held-size MAE scalar 23.226ns, tier-only 18.551ns, pattern+tier 7.923ns. Max latter residual 74.671ns. Actual engine allocation lower bounds <=7.7MB excluding payloads; no measured L3 transition or hardware miss-counter attribution; proxy is not canonicalization.

Replacement exploratory QUAL: binary calibration 46, held ternary/mixed 55. Regression uses only exact pilot counts, group size, n, pilot entries. Correct choices 50/55 vs always packed 52/55. Held packed 9.349ms; selected 9.620ms; with preflight 63.544ms; calibration lower bound 230.953ms; net -285.148ms. Descriptive calibration mean savings full vs packed -.584ms, approximate lower -.754ms; no positive horizon, reject promotion. Original C02 sequential gate unavailable; no net lifecycle advantage, C9 open. No RSI claim.

Full separately provided reproducibility archive SHA256:
0eb7f463fde044b8ca3fd170cd5480fd0a200688180d62a2fb58c263b1c35ddf

Selected manifest hashes:
- engine.cpp dc00f868da9bd99f46edaa690061c08bf1920c2eefbd3bd281016df0d85dfdd5
- preflight.cpp 5ca09bb4a6293bfb0371c308b5457033b03b2b9d03c62db3e18d2b7efc951801
- cache.cpp 61e083406d145e87ce496b9df2641177584d90011c7cae1e26e4c6a069eeff8d
- audit.py f2249a7b3e650b035c09b11812de1dd1e0dd7846abeb1ad4ea02df9e8ecc7cd0
- analyze.py f2f4eb423dba41c6ce9424becbb30999c6ad382c376c10b531b290a8dd3d36e3
- timings.csv a46bd8dae267579df2d3466574db1f58024f60c50712a8f4fc41ee4a98edd977
- preflight.csv 73fe58f72e259d4e4f1fa58a04f690cf4df4c160e31f387bc8797c5a3d329cff
- cache.csv eff33f416c2e2a527a9b727fcc8937aedb3e02236946c550b6cd344bbc1d9440
- audit.json e13abaf870aceb61fa7140ba72a17994c7a7d726e7371a3bbd3886bc68255866
- summary.json 1a884631dd1c75eb9e82a4e3423b142f21e4fd518a438d004a06bcb73acd43a1
- REPORT.md 8f7468bf9b14f53f932434e4ab0adfd08f97d3a0a5db045ee27867b340abf9f3

Next: persistent exact fixed-point count certificates across monotone budget sequences, sparse arena and cached prefix alignments, independently held larger-bound families, matched complete economics. C6 U/negative here; C7 ceiling only; C8 M+/E counts, CG runtime; C9 U; C10 M+ restricted algebra, FP generally false, renewable acquisition U; C11 M+/E corrected group action; C12 universal claim refuted, calibrated practical model U.
