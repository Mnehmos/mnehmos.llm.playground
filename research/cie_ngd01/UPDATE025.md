# Update 25 inspection and prospective intervention

Step 25 development remaining MAE is 2.0321 (step 0: 3.7979). Targets r=0,5,10 yield means 2.10,4.71,6.09. Loss falls but predictions shrink towards the training center. Embedding gradient norm falls 0.0707→0.0070 across the sprint. Upper recurrent weight gradient falls 0.4484→0.0248. The new readout receives zero task gradient.

Competing causes: (1) the completed-line width information is lost or inaccessible by the terminal state, (2) it remains available but has the wrong readout, (3) the high count probe performance primarily reflects selected grid or nuisance associations. Upper width linear MAE is 0.219 at delimiter and 1.333 at terminal; terminal count is 0.362. A fixed nonlinear probe was worse at terminal width (1.543), supporting a transport test while leaving stronger nonlinear decoders unresolved. Upper terminal centroids devote 99.2% of variance to PC1; this alone has no causal significance. The split rule algebraically reduces to 3r mod 5: held joint cells also hold out whole remaining-count values. All registered splits and scores are retained. Interpretation explicitly accounts for this correlation.

Keep the initial learned path unchanged while testing an additive readout path from the prefix. Width comes from the upper GRU at the delimiter; count comes from the upper terminal GRU. The proposed new readout is the affine identity 2w − c + 2, with both coordinate readouts fitted externally. No programmed counting operation enters recurrent inference. Expected effects: a second-break head using the prefix should reduce MAE compared to the terminal-only fit, and exchanging only prefix states while holding the terminal state fixed should move its second-break estimate by twice the width difference. Width recovery from the original recurrent route is measured separately by a causal boundary splice with the suffix held identical.

Registered intervention budgets: 14, 42 and 168 state examples, four independently seeded cohorts per budget, five random directions per cohort. Label-bearing fits receive the same sampled histories. The derived method uses two scalar labels per history, so direct controls have an additional two-budget same-label-count arm. Direct ridge strength is fixed at 0.001. Evaluate each intervention on development only. Save all resulting checkpoints or the exact coefficient arrays and parent required to reconstruct them. Use the first 168-example cohort as the single base candidate, chosen by first place among the direct and derived transport arms on mean development MAE at the same history budget; close ties within 0.05 events favor the derived candidate for its explicit intervention prediction. A separate 25-update conventional continuation through the full network provides a matched subsequent-learning reference. Sealed evaluation remains closed during these choices.

## Observed intervention and disposition

At 168 histories, mean second-break MAE was 3.487 for terminal ridge, 0.656 for full transport ridge and 0.672 for derived transport. The derived recipe wins the registered within-0.05 tiebreak and the first-cohort checkpoint is retained for continuation. The two-label-budget direct transport MAE was 0.566. The transport improves over terminal-only readout and conventional cached-readout optimization. Its constructive formula fails the registered ≥10% advantage against the strongest direct fit. The four fitting cohorts share one parent and development panel.

Width swaps across 944 same-remaining development examples move the new forecast in the right direction 98.4% of the time. The first forecast changes by 1.611 events on average and fails the 0.5-event gate. Isolated prefix swaps leave the first forecast unchanged and move the second in the predicted direction on 100% of pairs, with 0.562 events mean error versus 2Δw. Norm-matched random prefixes give 48.7% directional agreement. Under 96 same-count pairs, native suffix replay changes the first forecast by just 0.065 events in absolute mean against a true width difference of five. This controlled loss of responsiveness supports a transport obstruction.

Installation preserves incumbent logits bitwise on all 760 development histories. A deliberately corrupted transaction mutates a buffer, weights, optimizer and RNGs. Restoring step25 and repeating the next training update produces an identical full-state hash. Lean checks 11 audited results, including both forecast kernels, a post-break transport impossibility and an error lower bound for different-width states collapsed by remaining count.

The second-break candidate is preserved for the next controlled sprint. State 25 is the last completed canonical update. The candidate still fails incumbent competence, same-remaining stability and the direct-fit superiority comparison.

## Resource accounting

- 4,800 training histories of 30 observation tokens (144,000 tokens), plus 760 evaluation histories. Timed training, checkpoint and dev run: 0.71 CPU s. The model has 10,878 coefficients, 30 buffer values and 64 recurrent hidden floats per sample. The candidate adds 32 coefficients.
- Geometry uses 1,220 recurrent histories, four SVDs, eight probes and two subspace comparisons. Readout controls use 1,792 recurrent fit histories, 760 shared dev encodings, 109,440 cached dev predictions, 60 solves and 600 cached readout updates (44,800 example-updates). Independent native installation verification adds 3,040 histories.
- Causal work uses 2,080 full histories, 1,040 suffix replays and 5,200 forecast readouts. Rollback uses three trial optimizer updates with 576 examples. Lean logs kernel time. Source review, researcher interpretation and environment provisioning are outside instrumented timings. These are measured machine costs, not a lifecycle-cost claim.

## Reproduce

Python 3.12, NumPy 2.3.5, PyTorch 2.9.1 CPU, one Torch and BLAS thread. In a clean copy of the experiment directory:

    export OPENBLAS_NUM_THREADS=1
    python run.py init
    python run.py sprint step000 step025
    python geometry.py step025
    python intervention.py arms
    python intervention.py causal update025_derived
    python intervention.py rollback step025
    lean lean/PredictiveGeometry.lean

Use sha256sum -c SHA256SUMS on the checked-in artifacts. Compare full-state content digests and arrays on replay because serialized containers and measured times may differ.
