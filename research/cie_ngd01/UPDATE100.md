# Update 100 prospective contextual modular reuse

The provisional update-75 counter records first and second break predictions. Two exact break times recover both width and count. This suggests a reuse test with unfamiliar outcomes: one context asks for the current count modulo three, the other for remaining count modulo three. Both use the same randomized observation histories. No true count, width or residue enters any model at evaluation.

Run three equal-size temporary extensions of the same complete update-75 snapshot for 25 optimization updates. Each head receives the prefix and terminal hidden states, one coordinate extracted from the existing forecasts, and a learned embedding of the context. Compare a period-three sine/cosine pair on the estimated coordinate, a wrong-period five pair, and two nonperiodic tanh features. All arms have identical learnable parameter counts, identical initial coefficients and the same AdamW, query stream and batches. The coordinate choice and sinusoidal prior are researcher supplied. The trainable classifier and context embedding must learn the response. Neither incumbent head nor the shared encoder is updated in this first phase study.

Stage gates on held joint cells: 60% or greater accuracy in both contexts, at least five percentage points above the strongest signature control on mean accuracy, ≥70% causal +1 rotation on uniformly selected histories for each context, stable outputs under +3 shift and bitwise paired incumbent retention. Examine width 4 and widths 13–14 separately. The contrast intervention alters only the two added phase coordinates and holds the remaining hidden variables fixed. A true scalar supplied after training is a diagnostic only. Save empirical controls and complete cost. Use development to select which arm is eligible before scoring the held widths and joint cells. Failed thresholds prohibit promotion.

## Update 100 development inspection

The period-three candidate scores 34.89% for current count and 3.46% for remaining count on development; the two matched controls score 31% and 0% respectively. No candidate meets the pre-registered eligibility thresholds. Keep the period-three learner as a provisional research continuation, and open the held panels only for diagnostic reporting of these frozen arms.

Competing causes are noisy coordinate transport and an underused periodic channel. On the period-three branch, directly replacing the coordinate by the true scalar improves development accuracy to 68.42% and 34.14%, so coordinate error contributes. Even with that correction, remaining accuracy is low. The isolated +1 phase-rotation test gives only 36.99% and 4.51% agreement, while +3 leaves the modal output unchanged. This indicates that the learned consumer often ignores a mathematically periodic input. Output periodicity under a full-period edit is weak evidence by itself. A fresh initialized phase-consumer and a refreshed native count readout would test these explanations separately.

## Held results and disposition

| Arm | Held current mod 3 | Held remaining mod 3 | Held +1 rotation, current/remaining | Widths 13–14 accuracy, current/remaining | Width 4 accuracy, current/remaining |
|---|---:|---:|---:|---:|---:|
| Period three | 32.38% | 8.57% | 35.81% / 54.29% | 34.38% / 27.00% | 43.60% / 45.20% |
| Period five | 32.76% | 15.43% | 16.76% / 2.67% | 31.43% / 32.81% | 39.20% / 40.80% |
| Nonperiodic | 39.62% | 11.24% | 0.19% / 0.00% | 31.53% / 32.22% | 39.20% / 37.20% |

Neither native success nor superiority qualifies. Matched incumbent forecasts hash identically, including the raw unnormalized logits. Oracle count recovery isolates a large deficit in transport and still leaves a consumer deficit. The remaining task inherits the early split's holding out entire r values. The oracle and phase-steering instrumentation are charged and their predictions are absent from the native accuracy numerator.

The contextual readout adds 3,811 trainable coefficients to the 10,942-parameter provisional base, for 14,753 total. It also adds two query embeddings using the same 3,811 count and a single scalar arithmetic reconstruction from existing forecasts. The three arms match 25 × 192 optimizer examples each, initial head coefficients and sampler/batch hashes. Per arm, dev evaluation uses 2,660 recurrent forwards, 10,640 classifier rows, and held diagnostics 3,580 forwards and 14,320 classifier rows. Phase rollback repeats the next full state bit-for-bit and uses 576 optimizer histories. Complete cost includes training and host diagnostic measurements in JSON and does not establish a lower lifecycle cost.

Lean verifies exact count recovery from two forecast coordinates, periodic invariance, modular transport and the separation of same-next-break states by current-count phase. None of those statements asserts that the projected neural estimates are exact.

Replay with python periodic.py investigate, python periodic.py challenge, and python periodic.py rollback. For Lean, produce lean/PredictiveGeometry.olean then run lean/Periodic.lean with LEAN_PATH=lean.
