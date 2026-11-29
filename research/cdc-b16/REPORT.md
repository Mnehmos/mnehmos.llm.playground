# CDC-B16 — Cross-family transfer of developmental judgment

## Status
Executed registered bounded program-discovery experiment and prospectively specified sequential follow-up. B14 native checkpoints and A15 artifacts remain inaccessible; this continues B15's experimental branch, not the native neural lineage. No historical weight/optimizer modification or model promotion. Parent PR #65 remains unmerged. 

## Primary
900 supplied syntactic candidates deduplicate to 420 full-domain prediction tables on Z13^2. 48 distinct training targets (16 per consumer family), 96 distinct held targets (32 each of three different consumer families), 24 explicitly outside-bank targets. No cross-split exact target duplicates or cross-split ambiguous family membership. Each task receives an observation pool of 64 input pairs and reserved exam of 105. Max 10 labels and 12 query proposals per decision. 96 training-policy decisions and 1,080 held/OOD decisions. Ten scalar learned query scorer; no teacher expression, only observed candidate-set shrinkage. Held-family means unfamiliar *supervisory experience*, not invention of a new grammar: the bank is supplied and includes held target families. Candidate table precomputation and dedup use candidate predictions only, not held target labels.

| Held policy | Exact /96 | Queries | Table reads |
|---|---:|---:|---:|
| Random |86|488|48259|
| Static bank entropy |88|470|46194|
| Sampled adaptive entropy |96|390|99033|
| Exact adaptive entropy |95|391|595036|
| Learned frozen |90|428|102812|
| Hybrid frozen |92|409|100737|
| Learned reset online |94|428|102079|
| Learned continued |95|410|101318|
| Zero-weight frozen |86|488|110071|

Sampled entropy improves exact qualification over random, uses 98 fewer labels, and requires 83.36% fewer table reads than exact entropy. It is not the least-read policy. The frozen learned policy improves on zero-weight frozen, but loses to sampled entropy. Continued learning improves on reset online by one qualification and 18 labels; the historical learned initialization consumed 167 labels, 44,446 reads and 2,004 feature scores. On this one held curriculum that training does not amortize. No statistically established across-seed policy superiority or acquisition-speed comparison. Training hybrid additionally used 149 labels and 43,334 reads. Continued policy updates on held observations are allowed, with no exam feedback; frozen policy is the actual zero-shot cross-family test. OOD 'continued' and 'reset-online' labels refer to frozen pre-held trained and zero states in that separate diagnostic, not continued online updates. 

A compact uint8 bank would occupy 70,980 bytes, excluding indices, metadata and implementation overhead; actual JS memory was not measured. Precomputation 450,216 primitive invocations; static entropy cache 70,980 reads. The sampled arm copies 46,317 survivor indices (reported separately); learned arms incur 4,908–5,856 scoring/feature evaluations and, if online, parameter updates. Read counts do not include exam verification, shuffling, copying or arithmetic; scoring operations, copies, label costs and updates are separately recorded. Candidate/observation caps matched, not equal total FLOPs or storage. One deterministic registration with no independent custodian. 

The hard threshold consumer family accounts for all sampled-vs-learned frozen qualification differences (32/32 vs 26/32). On other two families both qualify 32/32. Sampled entropy is a programmed adaptive policy, not a learned discovery mechanism. The data indicate adaptive experiment selection can transfer across supplied families more reliably than this learned heuristic.

## Certification failure and follow-up
For 24 targets outside the supplied bank, sampled entropy accepted 16 wrong single survivors; eight were rejected. Exact entropy likewise accepted 16. A unique consistent hypothesis is not a certificate of truth without a justified model class. Follow-up registration after primary and before audit; independently reconstructed the 420 tables and 120 sampled-entropy traces, matching survivor counts and exact status for all. Random audit queries are selected only from the unused 64-point observation pool, nested prefixes, early stop on contradiction. All 96 true in-bank qualifications retained. 

| Additional cap per accepted candidate | False certificates /24 OOD | Additional OOD labels (total) | Additional in-bank labels (total) |
|---|---:|---:|---:|
|0|16|0|0|
|1|11|16|96|
|2|6|27|192|
|4|5|38|384|
|8|1|52|768|

For a false candidate with D disagreements in M unused pool rows, uniform sampling without replacement misses them with probability choose(M-D,k)/choose(M,k). This is conditional on D, which is unknown to the deployed policy. The expected residual false counts among the original 16 for k=1,2,4,8 are 8.90,6.17,3.49,1.53. Realized counts are above; these are not independently sampled repeated audit trials. No accepted OOD candidate had zero available disagreement in this sample. Other domains may have no observable disagreement at all, or one arbitrarily rare disagreement. No general safety guarantee; full finite-domain truth would require all accessible relevant labels in worst case. 

## Next scientific target
Develop a hierarchical, cost-aware selector of candidate classes and falsification queries, compare fixed random auditing, adaptive countermodel disagreement and learned query allocation. Evaluate complete lifecycle costs including training, label expense and verification, and use independently generated out-of-bank families and repeated seed blocks. For native work, recover the actual B14 checkpoint and Adam states and qualify retention before any interventions. Keep native causal execution distinct from symbolic search. Full universal 18-cell neural matrix, procedural/self-modifying arms, native acquisition and communication GIFs remain incomplete. No RSI demonstrated.

## Reproduction
node research/cdc-b16/pilot.js > reproduced.json
node research/cdc-b16/audit.js > reproduced_audit.json
The audit reads the committed results.json. Source and recorded results are in this branch; both experiments were executed before committing the corresponding outputs. No historical archive recovered. No actual native checkpoint included.

## KISS
We tested whether a small learning policy could acquire new mathematical rules more economically after experience with different rules. All methods could inspect the same possible computations. Choosing questions that split a small sample of the remaining possibilities recovered all 96 held mathematical functions using 390 observations, compared with 86 using 488 for random questions. The learned policy improved with continued experience but still lost to the simple programmed information-gain rule. More importantly, the rule confidently selected wrong answers when the true computation was absent from its candidate library. Additional randomly selected observations caught most of those errors, but required extra work and did not catch every error. Learning how to investigate a computation and learning when to distrust an answer are separate developmental capabilities. This study supports economical adaptive querying within a supplied grammar, not unrestricted discovery or recursive self-improvement.

Social: Adaptive sampled information gain solved 96/96 held tasks with 390 labels, beating learned query guidance. But 16/24 out-of-bank tasks falsely qualified; extra audits reduced that to 1/24. Efficient discovery and reliable falsification are distinct.
