# CIE-CPU02.3 / CHK01 — Native procedure synthesis and persistent search-state transfer

Executed locally using the recovered CHK09 graph, SHA256 8560a23a6cd7bb1a7664d3245bdbcef6c99e99df2e6be8065c7d6988b3566593. 3,962 units, 12,333 stored parameters, 10,987 nonzero parameters, 256 x 25-bit words and 8-bit PC. No weight, topology or training changes.

## Independent replay
The 22 table rows sum to 22,884, not 23,413. NEON's alleged 529-case discrepancy was an arithmetic error. Five raw suites (4,699; 1,985; 600; 13,824; 1,776) and all prior tick counts reproduced exactly on the saved DAG: 22,884/22,884; 3,631,724 ticks. All original checksums passed. Independent integer transition reference: 1,280/1,280 full states. Subtraction and overflow identities tested exhaustively at 3/4/8 bits and on 64 25-bit boundary pairs.

## Native synthesis
- Affine: 105/105 fitted episodes, 30/30 quadratic rejection, 525/525 held-out queries. 63 candidate encodings; 213 code + 33 data + 9 unused + 1 halt address.
- Piecewise linear: 189/189 fitted episodes, 30/30 quadratic rejection, 1,134/1,134 held-out queries. 112 candidate encodings; 219 code + 34 data + 2 unused + 1 halt address.
- Native search rewrites three actual SUBLEQ source-operand fields, executes those instructions and checks observations internally. Host loads observations and resumes saved program state for queries. Grammar and primitive sources provided externally. In-family uniqueness follows from distinct affine observations or two distinct negative inputs and one positive input for a*x+b*abs(x)+c. Ambiguous positive-only observations permit x and abs(x); executed first-fit predicted -7 at -7 without abstaining. No open-ended identification claim.

## Persistent search state
Cyclic affine search: 222 code + 33 data + 1 reserved halt address. Each curriculum uses all 35 distinct functions. Same task data and step cap in both cold and warm arms; warm preserves candidate operands, host resets episode flags/counters and supplies observations. 210/210 runs correct. All 63 initial candidate positions correctly exhaust cyclic search on impossible quadratic data.
| Curriculum | Cold ticks | Warm ticks |
|---|---:|---:|
| Ordered | 35232 | 4720 |
| Reverse | 34980 | 56301 |
| Seeded random | 34900 | 37669 |

Search-state reuse helps only on favorable task order. Not recursive improvement. No archive, causal prominence, learned lineages, autonomous grammar expansion, native counterexample reorder or general sandbox yet. Generic NEON 80-word kernel not compiled. No unbounded preservation claim; separate program images not simultaneously resident.

Full local package CIE-CPU02-CHK01-native-discovery.zip SHA256 883474b3426b43e400b5c94991fca05a1329239aec1f9f9fbe16a8d6a028e7ad contains baseline archive contents, source, registrations and raw new results. This commit records the ledger, not the full archive bytes.
