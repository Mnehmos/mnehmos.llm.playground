# Update 125 prospective phase repair

The update-100 learner preserves old behavior but fails the modular task. Correcting its coordinate improves the current-count result, and isolated phase rotation confirms that the old consumer underuses the periodic feature. Test a factorial repair of transport and consumer. Continue the existing period-three extension from its complete step100 snapshot. Keep the recurrent backbone and both prior forecast outputs fixed.

Fit width from the delimiter state and count from the terminal state with the exact same 168 supervised histories used in the update-25 derived readout. The encoder is fixed and the old fit data are reused. Reconstruct remaining count as width minus count. Install these two small affine paths with coefficients stored in the learner. Compare four temporary controls sharing the same parameter capacity and next 25 batches: fitted coordinates and three geometric phase prototypes, fitted coordinates and random equal-row-norm prototypes, the old forecast-derived scalar and geometric prototypes, and fitted coordinates with a zero-initialized phase consumer. New consumers have 3 × 2 coefficients. Preexisting phase weights and the new consumer receive AdamW updates together. Apply 0.25 of the old branch logits as a trained residual and 1.0 of the new logits in all four arms. No inference labels or external predictor enter the run.

Use the original 60% accuracy and 70% rotation gates for both contexts, ≥5 percentage points of mean advantage over the strongest matched control, and bitwise incumbent retention to assess a bounded modular capability. Choose which arm is eligible on development. Freeze that decision before scoring new renderings of the original held states (seeds 102051 and 102052 for held and width extrapolation, 102053 for width 4). Record that those state families have previously been observed in evaluation. Report any gate failures, snapshot rollback, full cost and base forecast qualification separately.

## Developmental inspection and selection

Native development current-count accuracy reaches 66.92%, with 95.04% +1 phase rotation. Remaining count reaches 49.47% with 76.24% rotation and misses the accuracy gate. The fitted-coordinate geometric arm's mean development accuracy is 58.20%, against 50.68% for the strongest matched random control. Supplying the exact coordinate gives 100% dev accuracy in both contexts with the geometric consumer. The improved measured use of the phase channel and the residual oracle gap support the transport/consumer diagnosis. No arm is eligible for promotion. Freeze the best investigative arm and score all arms on the fresh renderings for diagnosis.

## Held results and disposition

| Arm | Held current modulo 3 | Held remaining modulo 3 | Held +1 rotation, current/remaining | Widths 13–14 accuracy, current/remaining |
|---|---:|---:|---:|---:|
| Fitted coordinates, geometric prototypes | 72.38% | 50.48% | 93.52% / 77.33% | 48.08% / 24.83% |
| Fitted coordinates, random prototypes | 63.62% | 40.00% | 91.24% / 67.62% | 36.85% / 34.38% |
| Forecast-derived coordinates, geometric prototypes | 35.43% | 32.76% | 88.19% / 81.33% | 35.17% / 24.93% |
| Fitted coordinates, zero initial prototypes | 72.38% | 21.90% | 82.67% / 40.95% | 49.66% / 23.74% |

The candidate reaches 61.43% mean held accuracy, 9.62 points better than the strongest matched control. It misses the 60% remaining-context gate both in development and on the fresh renderings, so it is provisional. Fitted-coordinate geometric width-4 accuracy is 63.6% and 25.6%. The forecast incumbents are bitwise identical on all challenge panels. Oracle coordinate replacement yields 100% in both contexts across these panels after the consumer repair, identifying the remaining coordinate estimate as a measurable bottleneck. This output is outside native accuracy. Count classification from the same fitted transport ties the zero-initialized arm on held accuracy. The derived prototypes are implicated by the stronger intervention response and by remaining-context performance, while neither the count tie nor OOD failures support general superiority.

The result uses 14,825 stored neural coefficients, including 66 fixed fitted coefficients and six trained phase-prototype coefficients added at this boundary. The alternate model subclasses explicitly store the coordinate and prototype states. Inference uses two continued GRU traces, affine coordinate maps, sine and cosine, and trained contextual logits. Prototypes and the initial transport formula are researcher derived. Exact prototype margin, one-step rotation and coordinate error amplification are kernel verified.

Four arms use 19,200 optimizer histories, 168 re-encoded archived histories and two linear solves. Each arm scores 2,660 development forwards with 10,640 classifier rows and the final challenge charges 17,900 forwards and 71,600 classifier rows across controls and incumbent. Restoring the provisional experimental snapshot after perturbing its adapter, count reader and optimizer reproduces the next complete state exactly. The model is fixed to this synthetic task family at the current boundary. There is no evidence for autonomous developmental redesign or a complete-cost improvement.

Replay with python repair.py investigate, python repair.py challenge, python repair.py rollback and python history.py. The Lean audit adds lean/PhaseConsumer.lean after generating both local .olean dependencies.
