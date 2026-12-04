# CIE-B07.01 | Shared pointer transport: initial checkpoint 0–100
Date: 2026-12-04. Agent B, new independent lineage under URD07. Canonical learner: pointer_0100.pt, 95,249 stored parameters, seed 20261204. No historical model reconstructed or replaced.

## Historical transfer
Primary source reports inspected: [NEON-UNI01 report](https://github.com/Mnehmos/mnehmos.llm.playground/blob/research/cie-neon-uni01/research/cie_neon_uni01/REPORT.md), [GLM03 report](https://github.com/Mnehmos/mnehmos.llm.playground/blob/research/cie-glm03/research/cie_glm03/REPORT.md), [main evidence ledger](https://github.com/Mnehmos/mnehmos.llm.playground/blob/main/research/RESULTS.md), [artifact registry](https://github.com/Mnehmos/mnehmos.llm.playground/blob/main/research/ARTIFACTS.md), [T05 directive](https://github.com/Mnehmos/mnehmos.llm.playground/blob/research/cie-t05-active-supervision/research/cie_t05/README.md). Latest PR search included #233–237 (UNI, NEON, GLM), #232 (T05), #219 (EDI), #213 (NGD), and earlier ANLU #2–3. These findings were not independently replicated in this checkpoint. Full source/checkpoint review of all named historical lineages remains outstanding.

## Findings
Matched seed, minibatches, 100 updates, same stored parameter count. Two-layer causal Transformer, 64-wide, four heads, 192-wide FFN, 80-token vocabulary. Constructed shared copy distribution mixed with learned vocabulary softmax; no answer parser or host inference dispatch. Control disables pointer; gate unused. Synthetic two-role task. Development panels 128 draws each; seen/unseen/reverse/syntax unique counts 125/115/128/126. Exact train/dev overlap zero; training IDs 16–63, unseen 64–79. Reverse source order is trained, not OOD. Unseen IDs are reserved output tokens, not arbitrary text.

| Update | Pointer seen | Pointer unseen | Pointer reverse | Pointer syntax | Control seen | Control unseen | Control reverse | Control syntax |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|0|0|0|0|0|0|0|0|
|25|26|39|36|0|2|0|2|3|
|50|29|40|37|0|14|0|12|1|
|75|27|40|38|0|34|0|36|4|
|100|30|38|34|0|39|0|36|6|
Counts out of 128. Registered primary threshold >=80% unseen, >=20 pp improvement, seen within 5 pp: FAILED. No broad efficiency or binding claim.

At step 100, crossing every query with the same 128 unseen source pairs gave 128/512 exact answers, 0/128 pairs with all four queries correct, 100% source identity membership across 1,024 identity slots, and 97.27% repeat-one-source answers. Changing first/second queried role in the specified paired comparisons changed neither respective output. The mechanism learned source copying, not semantic role binding. Removing pointer yields 0/128 exact. Swapping source identities gives 35/128 exact, insufficient to establish query control. The 25% crossed-panel score is exactly attainable by a query-independent policy because each of four role combinations specifies a distinct pair. At step 100 target attention mass ~0.5002/0.5003; gate 0.9988/0.9986 then 0.0037 at EOS; final QKV gradient norm .000948 (step25 .03457), actual displacement .001413 (step25 .04760). Distinguish presence of identity tokens, accessible copying, and causal control by query.

## Intervention and transfer records
1. Step50→75 true query/role attention relay aux loss .00347; unseen 38/128 vs ordinary 40/128 and reversed-control 39/128. Rejected; auxiliary geometry learned without functional downstream transport.
2. Step75 direct fitted Q/K geometry: q MSE .23553, k MSE .07010. Seen 57/128 vs parent 27/128; unseen 32/128 vs parent 40/128; reverse 21/128 vs parent 38/128. Equal-norm random edit 9/128 unseen. Rejected. Optimizer state unchanged in edited trial only; no further updates on it.
3. Canonical continued untouched, not replaced. Proposed next direction is counterfactual role-balanced curriculum and/or unsaturated specialized pointer routing with an explicit tied-embedding conventional control. Not executed in this checkpoint.

## Qualification
Q00 bounded local evidence: equal step-zero model tensors; final 25 updates replay exactly for model, optimizer, data/Python/Torch RNG and step in both arms. No historical checkpoint claim. Causal prefix max difference 0 on four examples. Q01 demonstrated bounded 3-token native generation; no open-text qualification. Q05/Q06 identity copying demonstrated, role binding not qualified. Q10/Q11 structural generalization fails. Q15 no independent cumulative incumbent qualification; rejected branches preserved, exact local replay. All other Q objectives untested. No Lean proof performed.

## Costs and caveats
Each principal arm 4,800 examples (4,259 unique), 67,200 training input tokens, 14,400 supervised targets; two relay branches each 25 updates, 16,800 inputs, 3,600 targets; direct fit 384 examples/5,376 input tokens; exact replay two 25-update sprints. Wall-clock instrumentation in JSON includes per-arm training/eval and relay/fit costs; no complete FLOP, supervision cost, inference or lifecycle superiority claim. One seed, synthetic output-only task, untied conventional output, unused gate in control; panels repeatedly inspected, some duplicate draws; no sealed evaluation. Reproducibility is local, not independent. See PROTOCOL.md, run.py, relay.py, direct.py, verify.py, boundary JSON, verification JSON and manifest for complete local artifact package.
