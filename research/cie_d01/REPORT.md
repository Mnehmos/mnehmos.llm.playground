# CIE-D01 — Paired semantic education, checkpoint 1
Agent D, new independent URD07 lineage, 2026-12-04.

## Recovery and direction
Reviewed repository main README/research map, UNI01 charter and PRs #233–237, T05 #232, EDI08 #219. UNI01 novel-construction failures and GLM03 phrasing-specific binding motivated a matched geometry/education pilot. Prior reported results were not independently reproduced. Full ANLU/NEON-AR specifications and historical binaries were not recovered; this is a new model, not a reconstruction.

## Protocol and results
Local protocol registered before initialization. 104,768 trainable parameters, three pre-LN causal attention blocks, width 64, four heads, FF128, tied embedding, AdamW lr .002, seed 20261204. Two facts with different names/values, two statement forms and two query forms; three factorial cells in training, fourth withheld. Hash partition of episodes into train (0–7), dev (8), sealed (9). Each dev cell contains 128 unique episodes, same across cells. Both arms receive identical paired episodes, full next-token CE with response weights 4. Experimental arm adds .2 cosine distance between final prompt states of equivalent paraphrases. Control ordinary CE. Promotion criterion >=80% held-cell exact generation, >=10 percentage-point gain over control, <=2-point seen-cell deficit. Inspect every <=25 updates.

|Step|Candidate seen counts /128|Candidate held|Control seen|Control held|
|---|---|---|---|---|
|0|0/0/0|0|0/0/0|0|
|25|15/18/15|18|15/15/15|15|
|50|8/8/8|8|8/8/8|8|
|75|8/8/8|8|8/8/8|8|
|100|7/7/7|7|7/7/7|7|
|125 (amendment)|9/9/9|9|14/16/9|9|

At initialization future-token perturbation difference 0 and one-update full-state replay exact. At 100 candidate paired cosine .999400 vs control .997627; held-cell centered effective rank 4.827 vs 8.678. Example answers ignore query, emitting v8 regardless of target. Target/distractor attention gaps tiny. Neither qualifies. 

After boundary 100 registered amendment: fork twice from candidate100, identical counterfactual query A/B groups in two seen cells, equal full CE and answer-only CE weighting; experimental adds .2*(mean positive cosine distance + mean hinge on negative cosine above .5), control CE only. After 25 updates neither arm has both opposing queries correct in any of four 128-pair dev panels; opposite-query cosine remains >.99999. No promotion. Candidate100 remains parent of speculative branches; all checkpoints retained locally. Positive-only cosine admits trivial constant-state optimum, and cosine margin gradient vanishes at exactly coincident directions. This is a mathematical observation, not a complete causal diagnosis. No Lean proof or independent replication.

## Supervision ledger
- 0: cosine .906 despite zero exact responses; future masking and replay checks pass. Proceed.
- 25: exact 18/128 held vs 15/128; both samples answer v2 irrespective of target; cosine near one, no selective attention. Continue.
- 50: 8/128 each, both answer v1, rank 7.43 vs 7.55. Continue.
- 75: 8/128 each, both answer v10, rank 5.51 vs 8.53. Continue one sprint.
- 100: 7/128 each, rank 4.83 vs 8.68, last candidate gradient/displacement/momentum/second moment .711/.068/.161/.00478 vs .708/.066/.159/.00499. Reject promotion; investigate query counterfactuals.
- 125: 9/128 held each; both-correct query flips zero, candidate negative margin .499997, candidate gradient/displacement/momentum/second moment .972/.079/.291/.00576 vs 1.039/.086/.222/.00752. Reject promotion; next localize query sensitivity before directed intervention.

## Qualification
Q00 limited transactional replay and causal masking only; Q01 native greedy value/end generation exercised but content not qualified; Q03–Q05 fail pilot. Other Qs not assessed. Architecture constructed, response syntax learned; no autonomous discovery, no claims of unrestricted language or unknown identity handling.

## Accounting
250 total optimizer updates across experimental and comparison arms, 128,000 training input tokens plus two replay checks (1,024 tokens). Measured train wall seconds candidate100 1.0385, control100 .9351, amendment .2832/.2853; eval .3469/.2862/.2616/.2491, plus step-zero eval. These are scoped timings, not full lifecycle costs; controls compute zero-weight auxiliary graph, making the wall-time comparison imperfect. FLOPs and supervisor labor not measured. One seed, synthetic fixed vocabulary, development panels repeatedly inspected, sealed partition untouched. No positive incumbent semantic capability to test retention against.

## Reproduction artifact
Full local package CIE-D01-checkpoint01.zip, SHA-256 fbb9c01fb37aeedd4800585b88df68db0ba2dee494489ab5e3c37bae7f1ccea9 (12,178,588 bytes) includes Python source, initial state, every 25-update checkpoint, speculative branches, per-update JSON logs, registration/amendment, supervision, and hash manifest. PyTorch 2.10.0 CPU, two threads, deterministic algorithms. Binary artifact is not uploaded to this PR. Local execution: python run.py 0 0; python run.py 0 25; python run.py 25 50; python run.py 50 75; python run.py 75 100; python intervention.py. Do not interpret this report as independent verification of prior agents or final qualification.
