# Update 50 prospective continuation

At update 25 same-count width substitution through both recurrent states changes the old forecast by only 0.065 events for a true difference of five. An added path from prefix state repaired the new forecast. The first forecast still requires access to that state. The strongest alternative explanations are a small consumer gradient in a poorly conditioned direction, a missing native width signal, and the different objective causing destructive changes to features. Measurements at the prefix constrain the missing-signal explanation.

Add a zero-initialized 32-coefficient path from the same prefix state to the remaining-count head. Preserve the nonlinear recurrence and the second forecast exactly for the 25-update repair sprint. The proposed update uses the regularized feature Gram inverse as a preconditioner for SGD on the first head alone. The Gram estimate uses 504 training histories without labels. Matched controls use identity-preconditioned SGD on the same parameters, joint AdamW from the transport candidate, and joint AdamW from vanilla step25. Every arm sees the same next 25 training batches. Charge the frozen-feature and full-network sweeps, calibration, solve and checks. Expected outcomes are first-forecast improvement with exact second-forecast preservation, stronger than identity SGD, and second-forecast interference from joint AdamW.

Run development and paired causal checks at update 50 before opening the registered qualification and OOD splits. The transport-length improvement and the hypothesis that the geometric formula dominates the strongest direct fit are distinct. Exact constant-path retention during the first-head repair tests dependency-local preservation; it is limited evidence for stability during subsequent unrelated full-network acquisition.

## Developmental inspection and frozen selection

The conditioned arm lowers first-head error to 0.635, versus 1.599 for identity SGD, 2.213 for joint AdamW starting from the transport edit and 2.448 for joint AdamW from step25. Both first-head-only arms preserve all second-head dev logits bitwise. Joint AdamW moves the second-head error from 0.705 to 2.597, supporting an interference hypothesis. The two-component intervention is selected for the qualification attempt before opening held-out outputs. Freeze its weights and current developmental state while scoring the original registered gates. The selected state remains provisional pending causal preservation, reproducibility and subsequent budget review.

The calibration Gram is singular or nearly singular along multiple activation combinations. The preconditioner uses a 0.002 identity term, preserves the model’s state and output at installation, and is used only for optimization. It adds 4,225 stored training floats and no inference operation. Retain the frozen candidate, the three matched continuation states and the unfavorable comparisons.

## Qualification results

| Arm | Held first MAE | Held second MAE | Held second exact | OOD first MAE | OOD second MAE |
|---|---:|---:|---:|---:|---:|
| Step 25 | 1.816 | 15.111 | 0.0% | 3.716 | 22.391 |
| Terminal-only ridge at 25 | 1.816 | 2.837 | 9.0% | 3.716 | 5.714 |
| Direct transport ridge at 25, equal scalar labels | 1.816 | 0.575 | 49.5% | 3.716 | 1.173 |
| Conditioned first-head continuation | 0.580 | 0.699 | 42.7% | 0.871 | 1.577 |
| Identity SGD first-head continuation | 1.298 | 0.699 | 42.7% | 2.111 | 1.577 |
| Joint AdamW from transport | 1.789 | 2.627 | 10.5% | 3.221 | 3.768 |
| Joint AdamW from step25 | 2.005 | 3.546 | 6.0% | 2.974 | 8.320 |

The conditioned candidate passes both point-prediction MAE thresholds, second exact, real-suffix width use, directionality and dependency-local preservation. It misses the held same-remaining first forecast gate: 0.5014779568 vs 0.5000000000 across 688 matched observations. It continues to lose the architecture- and label-matched direct-fit comparison, and no general full-network retention claim follows. Do not promote the capability at this boundary. Save the conditioned state as the same lineage's provisional continuation for the targeted repair.

The causal result distinguishes two ways transport can work. Same-count width changes now move the first forecast by 4.204 events versus a correct five, up from 0.065 under the earlier development control. But same-remaining changes require the width and count contributions to cancel, and the cancellation still fails by the registered margin. This is the strongest residual obstruction. Numeric gradients and optimizer displacement are recorded per update. The Gram smallest/largest values were approximately 4.92e-7 and 4.01. The unconditioned loss can improve using the high-variance directions while retaining contrast errors on smaller directions.

The complete conditioned state, including the additional optimizer, its LR and all 4,225 preconditioner coefficients, was restored after perturbations and replayed one update bit-for-bit. The dependency theorem applies when the encoder and held head are frozen. The numerical bitwise audit independently verifies the implementation on the development panel. Lean also verifies the exact squared-error decomposition into common and contrast components for the next repair.

The four arms consume 4,800 optimizer histories each and match all 25 batch SHA-256 values. The conditioned arm additionally pays one solve and 504 recurrent histories for calibration. Instrumented CPU totals per arm (including checkpoint and diagnostics) are 0.431 s conditioned, 0.333 s identity SGD, 0.648 s joint transport and 0.623 s joint conventional. Qualification uses 15,840 forwards. Causal evaluation adds 3,584 full forwards, 1,792 suffix replays and 8,960 forecast readouts. Rollback adds 576 optimizer histories. This shows a reduction in updates needed to pass the first MAE threshold in one comparison and under one lineage. The stage does not estimate full lifecycle advantage.

Replay from the prior draft's artifacts using python continuation.py investigate, python intervention.py causal step050_conditioned, python continuation.py qualify, python intervention.py causal step050_conditioned --split test, and python intervention.py rollback step050_conditioned.
