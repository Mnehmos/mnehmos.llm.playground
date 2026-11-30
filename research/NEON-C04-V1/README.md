# NEON-C04.V1 — Independent verification and certificate transfer

Parent PR #161 (7faad908390555d47260ee953c564f5f17adacf1). Recovered C03 archive and verified all manifest entries. Historical 2E candidate pools, native neural cell, exhausted Universal-10 checkpoints and original C02 QUAL specification unavailable. New replacement workloads, not historical replay.

## Mathematical audit
- C13: full-domain completeness of one witness per observation class iff restriction on the reachable semantic set is injective (assuming complete generation). Any collision loses at least one function; losing one expression does not imply every later derivation of its function is impossible.
- C14: syntax-certified orbit compression is possible before evaluation; exact semantic equality cannot be assumed free. Retain all orientations and transport observations. Uniform closure implementation requires R|O_G| vs T|O| term/input evaluations, so savings iff |O_G|/|O| < T/R. Closed panels recover T/R. Multi-buckets preserve candidates; queries need an accessible distinguishing oracle.
- C15: antipodal fold valid over real arithmetic with modifiable affine skip. No bitwise or guaranteed reactivation claim.
- New no-skip theorem: f=Lx+b+sum_h K_h ReLU(n_h^T x+d_h), distinct mandatory hyperplanes, nonzero K_h. Minimal one-hidden-layer nonconstant width with unrestricted output bias and no skip is min_{S,N disjoint} (m+|S|+2 rank((L+sum_{h in N}K_h n_h^T) Q_S)), Q_S basis for orthogonal complement of span of normals in S. S doubled orientations, N negative singles. Kinks mandatory, doubled normals absorb arbitrary output-vector linear contributions, extra zero-kink pairs rank-one. Rank decomposition achieves lower bound. 60 exact rational constructed witnesses, 4500 inputs, aggregate width 302 vs constructive bound 358. Not a deep network or historical lineage result.
- C16: exhaustive conjugation checks depend on |D|^arity, not generally linear in arity. XOR dual XNOR; transfer surviving subgroup. Exact hash grouping is expected linear in terms plus evaluation, so no universal quadratic benefit. Semantic-minimal storage loses syntax identities; transport all recipes or use compact equality generators.
- New transfer theorem: adding operators with certified old-grammar read-once macro witnesses of no greater internal cost preserves every minimum-cost semantic layer. Structural substitution proves both inequalities. Reuse fixed-point certificates for shared verified actions, recompute new labelled transition terms. Repeated operands may invalidate cost. Sufficient, not necessary.
- Persistent Burnside certificates: exact minimum-cost layers and fixed-point counts immutable as positive additive budgets grow in fixed grammar. Compute only new layers. Changed grammar requires separate invariant-map proof.

## Executed evidence
Replacement 2E-style modulo-16 domain, 256 inputs, size 7, 5 binary ops, 4 terminals. 163284 syntax terms, 86853 swap-orbits, 3339 semantic functions. All 41800704 full-domain term/input values match reconstruction. 12 panels of size 12; observational single-witness loses 5128/40068 target-condition entries, stratified retains all. 1200/1200 simulated targets resolved with 303 extra queries, max 4; full candidate semantics precomputed, no end-to-end discovery cost claim. Closed panels 46.81% fewer term/input evaluations; closures of size 23/24 increase evaluations. Packed total medians 23.37643 vs 46.74586 ms (168 timed runs).

Dense programmed one-hot ReLU evaluator (not historical IM cell), all 1280 operation/input combinations exact. 48 timed runs, four panels: closed neural medians 910.928 -> 490.766 ms, asymmetric 909.020 -> 859.382 ms. Packed direct closed 7.08815 ms, asymmetric 7.12893 ms. Arena creation/audit outside timers; no optimized neural or general lifecycle claim.

Eight grammar extensions: all 120876 syntax terms reconstructed from 13092 reps; 37152270 equal unordered pairs represented by 120066 star edges. Valid dual transfer MAJ, XOR+XNOR, NAND+NOR, ternary parity, MAJ+XOR+XNOR; reject binary XOR, NAND, MUX alone. Admissibility-only microbench sum 19448 -> 12483 ns; source proof and enumeration excluded.

Persistent preflight: 18 grammar sequences, 72 budget conditions, 1080 final timed runs. All exact counts match actual group synthesis. Cold 28.542837 ms, incremental pilot with fresh fixed-point scans 8.324710 ms, cached fixed-point counts 6.082722 ms. 18/18 vs cold, 17/18 vs incremental. Initial control calculated unused counts; corrected, original measurements retained.

Cross-grammar macro certificate reuse: discovered 8 ternary read-once truth functions, 4 dual-pair extensions, 24 positive conditions, all complete maps and exact work predictions match. 48 cheaper-label negative controls rejected; all changed pilot maps. 336 timed runs, cold 10.009942 vs transfer 8.854667 ms including source pilot and catalog discovery once per four-extension suite, group rebuilt on both arms. 11.54% gain, six of six suites. Extensions constructed from catalog, not blind novel family. Storage/maintenance, RSS, external replication unavailable. No general lifecycle or RSI claim.

Ledger: C6 general U; C8 exact and incremental M+/E; C9 narrow qualification savings E, recursive U; C10 exact architecture M+, historical capacity U; C11 corrected M+/E; C12 universal cache guarantee refuted; C13/C14 corrected M+/E; C15 antipodal and no-skip width M+, constructed witnesses E; C16 admissibility and cost-dominating macro transfer M+/E, universal quadratic benefit refuted. Next: cost-dependent substitution certificates beyond read-once, genuinely held unrelated grammars, complete lifecycle accounting, genuine exhausted neural checkpoint verification.

## Reproducibility
Separate evidence archive SHA256:
c111bf76a660cfca791dd00f1a5e6f03f69f623d0383926c2aa5e41d4decb0d7
Selected manifest:
- REPORT.md 19cede1c0bb8dedf9e85b1d3aebd7c0e91841d2addac738de1440ba1a46bd960
- pool.cpp b215bffa53925cc85944a39a5b8ded485d6ace0c7620213aff016ce1f426d589
- pool.csv 09c2910c84932b683bb0c483c578e01ca442fbfa6abcd1ee1a4eb13f2a14e05e
- neural_pool.cpp 1f2066a567e2136b417ca77c2fa4e7344a344617dd0c726291241e0ecc2727cb
- neural_pool.csv fd4a6511668145640147a6bed5d53ac484342c14ea0b2d47672ba9badd2d746f
- transfer.py 8bdf229ca67a925ebb304b9c20021d83d5590d13f39cf5f4b232b2effb5b54a9
- transfer.json 5e7fa4972fb3b96717efd4ec827cc6f3c7343c72716a260f68d43074e9a7c9ef
- width.py 0104f277b3099b6693fa1cd2fdc0790749f1b6cb94acd7b5ac6617b4368284d1
- width.json d615e2d46d7df5f0d69b0193c57e5855dd3cb17faea43b16d213c708703575d2
- persist.cpp 0c0c5d4f9fa4d58f600fbd61e98d8a799ed4ecaf09636c7f229dae0c3fa025fb
- persist.csv b8d9a521856b13569f0f3f335ff4b8fec7b7c41b183516958944786cfbfd4
- cross.cpp 362092f15dbe0c80ebd4bf15c3c3f15ac2ff924e94ed65767fb87df7b950cc88
- cross.csv 16c8eeece9d1be81a1b931bd1c184d219a7814dfeb3acf7fc073409062212a07
- summary.json 73a42a38019c8564fb309a7e6906c2069c3603a912e4754d819a4caf30e38251
