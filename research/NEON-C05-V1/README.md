# NEON-C05.V1 — Independent developmental provenance verification

Parent PR #166 (08a84f8e659c3f0965a68084c29cc375d75fb863). C04 archive SHA256 verified, 22/22 manifest entries. New native C++ symbolic four-module Boolean LUT testbed, not historical neural lineages, trained/programmed/hybrid comparison, or Knowledge Time Neuron replication.

## Mathematical closure
C17 original universal sufficiency refuted. Histories (0,0,3,3) and (0,1,1,4) share count, mean 3/2, variance 9/4, but differ in probability of meeting budget 3. Equal marginal module reliability does not imply equal joint success: (0,0),(1,1) vs (0,1),(1,0). DAG and moments cannot alone identify causal posterior, threshold utility or multi-module decisions.
Correct theorem: for fixed contingencies/actions, the fibers of the complete action-value signature are the unique coarsest value-preserving partition. Phi sufficient iff value signature factors through Phi. K distinct signatures require ceil(log2 K) fixed-length bits. Sequential sufficient state additionally requires identical reward/observation/next-compressed-state joint kernels under each feasible action and context; Bellman induction. No universal history-independent storage; exact counts require log T bits, Welford constant words only with bounded precision/horizon. Indexed sparse logs need not scale or retrieve like dense full histories.
C18: conjugation valid when g transports complete repair instance (corrupt state, target, footprint, preservation predicates, feasible operations, relevant observations), not merely graph topology. Finding, applying and verifying g cost resources. 408 XOR-mask basis conjugacy checks; symbolic stale-address rollback witness. Native post-consolidation F4 remains U.
C19: general lifecycle J_i=F_i+sum_t(M_it+E[C_it+L_it-I_it U_it]); s dominates b iff J_s<J_b. Stationary equal nonfailure utility/common p yields F_s-F_b<N[(M_b-M_s)+p E((C_b+L_b-I_b U_b)-(C_s+L_s-I_s U_s)|failure)]. Compare each baseline independently. Steps are not elapsed costs; no KTN economics claim.

## Executed research
1152 matched episodes (3 synthetic function families, 3 faults, 4 history lengths, 32 trials), five modes, 5760 timed runs. Each 1152/1152 exact diagnosis, repair and unaffected bit equality. F1 bit corruption, F2 partial-scope alias, F3 held mask orientation. Hidden source; correct full-domain oracle available, scope metadata common across modules. M1 packed indexed full history; M2 latest snapshot+scope; M3 adds orbit library; M4 strong stateless targeted single oracle pass, reuses exact reference. M0-M3 fresh 64-query final audit.

| Mode | Sum elapsed ns | Total oracle calls | Module writes |
|---|---:|---:|---:|
| M0 stateless rebuild | 324592 | 147456 | 4608 |
| M1 raw indexed history | 2508082 | 98304 | 1152 |
| M2 compact snapshot | 2361539 | 98304 | 1152 |
| M3 snapshot + orbit library | 2468230 | 98304 | 1152 |
| M4 strong stateless targeted | 361893 | 73728 | 1152 |

M2 payload 10 bytes vs M1 32770 at T=4096 (3277x); 5.84% lower summed time vs M1, same queries. M2 loses to M0 in elapsed time; additional external query tariff >41.44 ns/query necessary to offset difference absent storage and other costs. M2 loses to M4 in both measured time and oracle calls. M3 384 orbit repairs, no benefit vs M2 with exact snapshots. No general economic dominance. Initial unequal maintenance implementation retained; final matched per-event updates. No actual RSS or general maintenance cost.

Additional missing-snapshot repair transfer: 600 independent scenarios, 300 held orientations within one observed 12-mask orbit, 300 out-of-class single-bit faults. 1800 timed runs. Reusable balanced-split tree (95 nodes, 2560-byte capacity, median construction 22407 ns + 265 ns orbit setup). All modes 600/600 exact after audit, 300/300 out-of-class fallback on both transfer arms. In-class oracle counts 38400 rebuild vs 21090 transferred (45.08% reduction incl. audit); out-of-class 38400 vs 40773 (6.18% increase). Online search elapsed 5279653 ns vs cached tree 185088 ns plus startup 22672 ns (~96.1% saving). Rebuild 159551 ns faster than cached tree; additional oracle tariff >~3.23 ns/query over 600 cases needed to justify measured local time + setup absent storage. Strong one-pass reference needs only 64 calls/episode and beats transferred total query count under mandatory full audit. Known family, not arbitrary failure discovery; no general RSI claim.

## Ledger
C17 refuted generally; corrected value-signature/transition-kernel theorem M+, bounded compression E. C18 corrected M+/E. C19 economic identity M+, bounded comparisons E, general dominance U. C6/C9 general autonomy/recursive qualification U. Native F4 U. Next: certified bounded-memory eviction, provenance authentication and versioned migration, correlated multi-module faults, actual costly neural oracle and strong indexed delta-log baselines.

## Evidence
Full source/results separately archived, SHA256:
abf53841650e7a3cdd17da1f02db0278f2ef1479fde6f72658ae4e95e8e30d93

Selected hashes:
- REPORT.md 480017a7c69026203a09112f2f6cc765c24d9c465a729d38110331a064d3db8b
- prov.cpp c073138864ec6e1babec22b5c838d5ceae8621ee829da32f226fea7a91d89f30
- prov.csv 2e7e8ec363b1d8937674e652d637f6df00ccb1b9dd85d3c4bba092238f3cb3c3
- transfer.csv d5758aac8d53e1e89e95ba6fc37283ea47a781b07bc644fa763f9d228be5c84d
- tree_setup.csv 07c3b3519bc407de946677fa96b8e32c6a887d784339ccb026e2b853d9732517
- audit.py 69e07b418983c78ed026ce7cc08ea5575783aee52053411d5b6bc08a995c5ec7
- summary.json 0fa266feccf028d3c27011a872e38dbcc8633193cd11da95df9d3fb644b0599f
