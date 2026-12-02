# Update 150 | Aggregate recurrent evidence before phase transport

## Prospective registration

Parent is update-125 probe_prototype from PR #191, commit 0a073beab15a428ecc00cb6a591171d4eb915037. The failed gate is remaining-count modulo three. Stage 125 supplies the exact coordinate to the phase consumer with 100% oracle accuracy. A fit-only diagnostic using the 168 archived histories and development seed 149002 found remaining-count MAE 0.483 from upper endpoints, 0.295 from upper means, 0.146 from lower means and 0.569 from lower absolute-increment means, with approximate residue accuracy before the consumer of 60.0%, 83.0%, 99.4% and 56.8%. This is a development finding. None of the new challenge seeds were evaluated.

Stop after 25 updates from the full parent state, with matched sampler, AdamW state, labels and update count. Compare the retained endpoint affine readers with same-size refits on lower endpoint vectors, upper trace means and lower trace means. Each refit uses only the same 168 archived histories and two affine solves. Each mean reads the 14 lower or upper states inside each fixed window and applies the same affine coordinate architecture. During training, update only the existing phase adapter and residual consumer. All estimators are frozen. Only the existing forecast path uses the original upper endpoints for both incumbent outputs. No symbolic token count, inference-time label, new coefficients or new learned memory are introduced. Reading and reducing two traces is additional compute.

Development choice uses seeds 150010 and 150011. Prefer the highest average current/remaining development accuracy among arms that reach at least 60% in both contexts and 70% +1 rotation on both. Require a five-point mean development advantage over the retained endpoint control. Selection happens before the held challenge. Held qualification repeats the 60%, 70% and five-point gates, checks bitwise incumbent retention and deterministic replay, and requires at least 60% in both contexts on the separately reported widths 13–14 and 4. Compare separately against the strongest refitted control. The held and width splits use fresh renderings of already established state families (seeds 150051–150053). As a nuisance stress test use packed windows with matched early/late layout plus randomized content (seed 150054). Stress generalization is reported separately and requires at least 60% in both contexts for any broader nuisance-robustness claim. Encode paired same-count and same-remaining histories from the registered held split and exchange only the pooled width readout; compare measured phase response and unchanged forecast logits. Distinguish readout arithmetic from perception of delimiter location, which remains given by the fixed framing.

If a candidate qualifies, advance one state in the same lineage. If it only qualifies on standard renderings, record narrow scope and intervene on the demonstrated nuisance failure in the next separately monitored sprint. Keep the original gate history intact.

## Update-150 supervision and recorded selection

Select lower trace means before the challenge. On the two development panels, current-count accuracy is 100.00% in both, remaining-count accuracy is 98.95% and 98.50%, and remaining +1 rotation is 98.95% and 98.65%. The strongest refitted control, upper trace means, reaches 77.74% and 75.19% remaining accuracy. The lower endpoint control is worse than the retained upper endpoints, so the improvement is specific to using information across the lower trajectory. The run stopped after exactly 25 updates on each arm. The accumulator is a readout of recurrent states fitted from window totals only.

## Qualification and disposition

| Readout | Held current / remaining | Widths 13–14 | Width 4 | Packed renderings |
|---|---:|---:|---:|---:|
| Retained upper endpoints | 75.05% / 35.43% | 52.61% / 25.81% | 60.00% / 27.60% | 39.17% / 28.75% |
| Lower endpoints | 54.86% / 18.86% | 42.66% / 29.75% | 59.20% / 36.00% | 20.00% / 18.33% |
| Upper trace means | 97.90% / 70.48% | 92.91% / 85.91% | 92.40% / 85.60% | 90.21% / 88.33% |
| Lower trace means | **100.00% / 95.24%** | **100.00% / 98.52%** | **100.00% / 99.60%** | **100.00% / 100.00%** |

The lower-mean arm qualifies within the registered fixed-window task family. It beats upper means by 13.43 points on the two-context held mean. Held +1 rotation is 100.00% / 95.05%; +3 invariance is 100% in both contexts. Incumbent forecast hashes match the full update-125 parent across all four panels. This is a phase capability promotion. It leaves the earlier forecast qualification failure as previously recorded.

A substitution of only the width readout predicts the expected nonzero modular contrast in 43/48 same-count and 375/396 same-remaining pairs, leaving both forecast tensors bitwise unchanged. Remaining-count MAE is 0.146 events on the held panel. The predictor still relies on fixed framing and supervisor-supplied pooling, affine readers and periodic geometry. Neither arbitrary sequence length nor autonomous discovery is tested.

The learner still stores 14,825 coefficients. Each pooled inference adds two means over 14 by 32 coordinates (832 pairwise additions and 64 divisions or equivalent scaling) using already-computed recurrent traces. The sprint charges 19,200 optimizer histories across four arms, 168 calibration histories with 336 historical labels and six solves, and 15,960 development forward examples. Held and packed evaluation uses 22,700 forwards and 90,800 classifier rows, plus 1,128 of each for width substitutions. Rollback charges 576 optimizer histories and exactly restores the snapshot and continuation after perturbing a reader, consumer and learning rate. Instrumented CPU costs are 2.72 seconds for calibration and matched development, 2.24 seconds for the challenge, and 0.73 seconds for rollback. These are scoped machine costs. Lean checks affine accumulation and the error bound that makes the remaining coordinate uniquely nearest on a separated lattice.

Replay with python trace_transport.py investigate, python trace_transport.py challenge --arm lower_mean, and python trace_transport.py rollback --arm lower_mean. Audit lean/TraceTransport.lean with LEAN_PATH=lean after compiling PredictiveGeometry.lean to its local .olean.
