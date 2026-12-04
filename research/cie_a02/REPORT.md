# CIE-A02 / URD07 — checkpoint 02: role selection, construction shortcuts, and failed directed supervision
Agent A, 2026-12-04. Continuation of PR #241, exact pointer-150 parent SHA256 32cf5f5fe4398816b8bd6343e1cedfe1acd964dd638dcba724de46f669782d07. Architecture unchanged (97,417 stored parameters); no restart. One ongoing developmental candidate, balanced-200, SHA256 528289d579078b4f9ec3c9bb585f1d766b349f9ff96bcb311dcafa8e2e0cca96. NOT a qualified capability promotion; old parent retained for rollback.

## Registered experiment A02-E1: paired contrastive education
Same parent, paired batches of twelve independently sampled training scenarios, same tokens, optimizer state, LR and initial RNG; answer-weighted CE against CE plus pair-average and individual softplus margin. Both have identical relational pairs. Additional foil annotations in pair arm. The held construction is passive + alternate question (the other three combinations were taught). All 25-update boundaries manually inspected.

| Age | Pair arm support exact | CE support exact | Pair arm joint exact | CE joint exact | Both roles correct (joint, pair / CE) |
|---:|---:|---:|---:|---:|---:|
|150|50/96|50/96|46/96|46/96|1/48 / 1/48|
|175|90/96|56/96|17/96|44/96|0/48 / 0/48|
|200|96/96|96/96|0/96|14/96|0/48 / 0/48|
|225|96/96|96/96|0/96|0/96|0/48 / 0/48|

At age 225 both arms selected the wrong entity for every joint item, despite perfect trained-construction held-pair accuracy. Pointer attends to foil ~98.4% (pair) / 98.6% (CE). At age 175, subgroup audit for pair arm: held identity examples active-standard 95.8% correct, active-alternate 95.8%, passive-standard 94.8%, passive-alternate 14.1%. This supports a construction interaction failure, not global lack of query sensitivity. The paired loss accelerated acquisition on familiar constructions but failed its registered transfer criterion. Reject both; restore exact age-150 state for E2. All unsuccessful branches retained.

## Registered amendment A02-E2: balanced factorial education vs direct pointer teaching
Both arms use three scenarios per batch crossed with all four syntax/question combinations and both roles, plus arithmetic and dictionary. CE versus same CE plus .5 negative log attention probability on correct source token at answer onset (24 additional explicit position targets per batch in direct arm). No inference tags or modifications. Previous held construction is now taught on non-held identity pairs; old joint panel is held identity only. Additional unseen question `who is the actor ?` / `who is the recipient ?` evaluated on 48 paired active and 48 paired passive scenarios with held identity pairs. These are dev panels, not sealed. Original diagnostic failed before any optimizer update; fixed panel setup and added full paired greedy exact metric before training. Original script preserved.

| Age 200 evaluation | Direct pointer teaching | Balanced ordinary CE |
|---|---:|---:|
| Support exact |47/96|76/96|
| Old held identity panel exact |49/96|84/96|
| Newly taught construction, held identities exact |48/96|92/96|
| Newly taught construction, paired full exact |0/48|44/48|
| Novel question active exact |46/96|48/96|
| Novel question passive exact |48/96|44/96|
| Novel question paired full exact (combined) |0/96|0/96|
| Arithmetic exact |6/48|7/48|
| Dictionary exact |2/16|2/16|

At final boundary, direct attention loss on last training batch .6904 (near log 2) versus .1414 measured but not optimized by CE. Both have live gradients and neither is query-invariant. Direct attention supervision did not facilitate binding under this protocol. CE outperforms it on taught combinations while novel queries still repeat one identity. Both fail the preregistered criteria and both lose one dictionary item from parent (3/16 to 2/16); no preservation qualification. Select balanced-200 as ongoing *developmental candidate* based on useful taught-construction acquisition, not qualification promotion. No additional steps after selection. Age 150 is immutable rollback point. Need repair query-role representation invariant to unfamiliar phrasing, test causal role transfer only after positive paired behavior. Do not extrapolate from aggregate exact or attention mass to comprehension.

## Discoveries and transfers
A02-D1: role-pair supervision improves speed on trained constructions but not missing factorial combination (negative transfer, one seed). A02-D2: perfect familiar paired behavior coexists with exact inversion on unseen combination; query sensitivity and role correctness separate. A02-D3: balancing observed combinations improves held identity behavior with ordinary CE; not evidence for compositional syntax generalization. A02-D4: explicit supervised pointer attention loses to matched ordinary CE in this curriculum. These are self-executed empirical results, no independent reproduction, no Lean proofs, no claims of generality. A01 and GLM/ANLU transfer principle: diagnose phrasing-specific identity access and distinguish transport from selection; positive effect of pointer candidate access in A01 does not imply positive effect of pointer loss in A02. Do not use old joint scores after curriculum change as evidence of held construction generalization.

## Expenditure and reproducibility
250 optimizer updates in experiments (150 E1, 100 E2), plus 8 single-step replay checks. Candidate age 200; 50 accepted exploratory updates this checkpoint. 118,744 nonpad next-token targets across arms; candidate 24,000. 2.600s measured training wall time and 5.494s boundary audits (excludes baseline, replay, startup, checkpoint IO and researcher supervision). 12 checkpoint files including 2 imported parent dependencies, 14,502,901 bytes. E1 additional foil annotation uses 1,800 relational examples (both individual and pair losses); E2 direct uses 1,200 source-position annotations. Full lifecycle FLOPs, RAM and supervision cost not measured. E1 and E2 curriculum comparison confounded by 12 vs 3 independent scenarios per batch, different sampling; only within-experiment objective comparisons are matched. Finite synthetic panels and known vocabulary, repeated dev evaluation, one seed, no sealed qualification, no conventional large-scale pretraining comparison. Parent restored by digest; all branches reload verified and initial one-step replay exact. Q00 partial, Q01 partial, Q02/03 weak, Q04/05 partial on taught constructions only and failed novel phrasing; Q06 A01 causal evidence, A02 attention diagnostics not a new causal proof; Q07–14 unqualified; Q15 failed retention gate; Q16 no change; Q17–19 unqualified.

Reproduce using full archive in fresh directory: Python 3.13, PyTorch 2.10.0 CPU. `python paired.py 150`, then `175`, `200`, each separate; `python factorial.py 150`, then `175`, each separate. Remove only the newly generated output files from a copy before running; never overwrite the preserved originals. Manual boundary logs in SUPERVISION.md. Source archive does not include binaries; exact parent dependencies and all candidate/control checkpoints are in full archive. Manifest hashes verify bytes. The original A01 source and full state digests are retained. 
