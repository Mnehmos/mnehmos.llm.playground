# CIE-C07-01 — Agent C, URD07 (2026-12-04)
Status: executed exploratory checkpoint; negative results; local self-verification only. New independent lineage, not continuation of prior NEON-C07.

## Primary artifact recovery
Reviewed PRs #233 (UNI01/ANLU), #234 (NEON UNI01), #235–237 (GLM01–03), #232 (T05 step825), #219 (EDI08); collective LEDGER, TRANSFER, QMATRIX and RECOVERY inventory on #233; NEON REPORT_CHK2 on #234; GLM03 modular source on #237; T05 step825 report on #232. T05 reports 121/144 correct oracle-routed bytes vs 33/144 native, and zero native role preference changes across 72 swaps. These are primary agent-reported results, not independently reproduced. Broader archival recovery is incomplete.

## Protocol and learner
Fresh 106,432 parameter causal transformer, 3 blocks, width64, FF128, 4 heads, tied 60-token input/output embedding; seed 4207, AdamW .003, batch64. Balanced giver/receiver role queries, active/passive event forms, independently reordered tag statements; held-out ordered name/value tuples, shared vocabulary. 128 dialogue pairs per standard and unseen-layout dev panel. Two-token native greedy response, no external inference executor. Canonical response CE plus .5 negative log mean attention to correct source at answer query; ordinary response CE control uses identical initialization and examples. At boundary25 after personal inspection, registered intervention adds .5 mean relative binary source-selection loss at actual role token and answer query; compare against unchanged same-parent auxiliary and cumulative CE-only arms. Directional criterion >=10 pp standard pair-exact gain, no novel pair degradation. Qualification >=95% exact and >=90% paired dev, then separate sealed tests. This is task-specific CE, not full conventional pretraining.

## Executed results
| Arm | Standard exact /256 | Novel exact /256 | Paired /128 each panel | Std correct attention mass | Std preference |
|---|---:|---:|---:|---:|---:|
| Init |0|0|0|.04698|.5039|
| Step25 auxiliary |9|8|0|.49968|.5000|
| Step25 CE |0|0|0|.04476|.4961|
| Step50 contrast |7|8|0|.49994|.5000|
| Step50 unchanged aux |7|8|0|.49995|.5000|
| Step50 CE |7|8|0|.10024|.5000|

At initialization, paired query cosine .9964, centered rank9.53. Step25 .999995, rank2.02; source preference chance despite increased mass. At step50 all arms emit v12 for all 512 first-token predictions. No swap success. Canonical role-token preference .4922 standard, .5000 novel; standard absolute attention margin .01733 despite correct source mass .49994. This is candidate-value concentration without functional role selection, not a positive binding result. Both registered comparisons fail. Step25 retained as accepted parent; step50 candidates not promoted.

## Supervision / transaction
Step0 audit: random wrong output and chance routing, no incumbents. Corrected CE tensor shape before training. Boundary25: inspected outputs, attention, rank, query cosine, gradients, displacement and moments. qkv0/qkv2 norms .193/.081, displacement2.274/2.593, first moments .120/.087. Boundary50 first attempt failed replay; diagnosed optimizer state tensor aliasing, preserved rejected records and reran after deepcopy restore. Corrected replay bitwise exact, as was step25. Boundary50 corrected qkv0/qkv2 gradient .01198/.01013, displacement .4843/.7587, moments .01094/.00668. Reject promotion because no paired behavioral acquisition. Next experiment should target role representation upstream with a longer conventional baseline and causal tests only after positive behavior. No architecture substitutions.

## Qualification and economics
Q00 local full-state replay passes; Q01 native mechanism implemented, useful behavior unqualified; Q04–Q06/Q08–Q10 fail tested gates, others unassessed, Q15 not tested without incumbent. 275 optimizer updates total across branches/replays/rejected run, 17,600 examples, 397,888 input tokens. Accepted 25 updates, 1,600 examples, 36,032 input tokens. Additional source labels not free. Training-only timing recorded, complete lifecycle FLOPs, memory, verification and supervision costs not measured. No economic superiority claim. Single seed, synthetic narrow dev panels, shared vocab, swap diagnostic may cross split, no sealed or open-text evaluation.

## Local artifact manifest
The full checkpoint ZIP (source, state files, raw JSON, supervision, protocol, SHA256SUMS, rejected execution) is provided separately in the originating ChatGPT conversation. **This PR contains report/manifest only, not the binary states or source.** Do not treat remote report as complete reproduction. Python 3.13, torch 2.10.0+cpu, two threads, deterministic algorithms. Commands: python experiment.py init; python experiment.py train 0; python experiment.py train 25; python diagnose.py. Archive includes candidate states, accepted parent step25.
SHA256 accepted checkpoint: eb1f78df908b821fabd33944bf33c8a86fe0081e4343feae2cc0747b7ce330d8
SHA256 step50 candidate: 68b34cff151a0b5678141c87e3cca8fc6119365a893c4b4eb5f17c6bb4e73641
SHA256 experiment.py: 889d68f3ae82e29fc59f128f94d62ccf03f2652b7274dc0df6403229b8de526e
SHA256 step025.json: 849a56e798891d74737baa3310b77818d79f7490e8b714e9b87eb375eda585d1
SHA256 step050.json: 4eb47558065a918de22ed3f2ad1b812db196671ac289b40e5eadf7c166dc6ac6
