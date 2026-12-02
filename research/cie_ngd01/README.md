# CIE-NGD01 — Neural Geometric Development

One canonical seed and a single persistent, learned recurrent backbone. Temporary controls branch from full snapshots, including model, optimizer, scheduler, random and sample-stream state. Eight 25-update developmental boundaries were reviewed. All capability gates are recorded prospectively at the stage where they apply. Update 150 qualifies for fixed-window modulo and update 175 qualifies for two-register episodic lookup. Update 200 qualifies for addressed overwrite with two fixed source roles.

## Research record

| Update | Experiment | Result |
|---:|---|---|
| 0 | [Registration](REGISTRATION.md) and immutable initialization | 10,878 neural coefficients. |
| 25 | [Forecast sufficiency and width transport](UPDATE025.md) | Width is decodable at the delimiter and much weaker at the terminal state. A causal repair enables a new forecast. The strongest architecture-matched direct fit outperforms the derived formula. |
| 50 | [Conditioning and exact dependency-local retention](UPDATE050.md) | First forecast improves after Gram conditioning, with second logits bitwise identical. A same-remaining contrast gate narrowly fails. |
| 75 | [Paired causal alignment](UPDATE075.md) | Fresh-history invariance improves from the earlier 0.5015 events to 0.3475. Second exact forecast misses the fixed 40% bar on the fresh draws. |
| 100 | [Contextual modular acquisition](UPDATE100.md) | A periodic input prior alone fails. Oracle and causal controls distinguish transport from consumer weaknesses. |
| 125 | [Geometric phase reader and matched controls](UPDATE125.md) | Held current and remaining modulo accuracy reach 72.4% and 50.5%. Both incumbent forecasts are preserved. Remaining context fails the 60% criterion. |
| 150 | [Lower recurrent trace evidence](UPDATE150.md) | Held current and remaining modulo accuracy reach 100.0% and 95.2%. Both forecast incumbents are preserved bitwise. |
| 175 | [Episodic named binding](UPDATE175.md) | 100% row selection with held and fresh names. Shared initialization already has this result at zero updates. |
| 200 | [Mutable episodic binding](UPDATE200.md) | 100% role accuracy through 11 commands with a learned write gate and supplied overwrite transition. |

[Sourced historical foundations](SOURCES.md) and the [external history control](HISTORY.md) accompany the experiments. The current lineage is artifacts/step200_overwrite.pt, which includes the qualified phase state and router. The controls are siblings of the relevant parent state; they are not parallel canonical lineages. The exact earlier snapshots remain available for restoring any research boundary.

## Knowledge retained

- **Computational.** In the exact oracle, the first forecast determines remaining count. The second restores width and thus count. First and second forecast heads and a contextual modulo reader use the same learned past context.
- **Structural.** Conditional and single-cell probes locate the useful learned representations. The interventions expose terminal transport weakness, then confirm causal use through selective prefix substitution, frozen-suffix rerun and periodic steering.
- **Developmental.** Direct affine repair and a covariance-conditioned first-head optimizer are reproducible interventions with matched conventional, random and data controls. Neither a good probe nor a strong visual projection certifies native use. Paired residual loss specifically helps invariance while worsening aggregate accuracy.
- **Meta-developmental.** Scope observation to a predicted dependency before performing larger analyses. Genuine archived coordinate associations outperform shuffled and association-free stores and match fresh fitting broadly. The selection of observations and interventions remains external supervision. Endogenous selection and full lifecycle advantage remain open.

## Reproduce and inspect

Use CPU PyTorch 2.9.1, Python 3.12, NumPy 2.3.5, and Lean 4.24.0. Set OPENBLAS_NUM_THREADS=1. Each update note gives replay commands. Run training in a copy with an empty artifacts directory. Measured times and container metadata can change. Compare semantic state and array bytes rather than serialized file bytes across replays.

To verify the delivered artifacts, use sha256sum -c SHA256SUMS from this directory. The manifest includes the experiment source and every committed data, proof and verification artifact. Load these local PyTorch research artifacts only from a trusted checkout; the snapshots also contain Python and NumPy RNG state.

The evaluation lineage uses fixed observation framing, two synthetic content token types, supervised labels, single-seed frozen recurrent features, and reviewer-supplied phase geometry. Semantic cells in later fresh panels were previously exposed, while nuisance realizations were newly generated. Long-horizon linguistic grounding, arbitrary value assignment, broad computational reuse, native developmental mechanisms and general resource-bounded expressivity are outside the demonstrated results.

A clean execution reproduced all 20 full checkpoint states and the byte contents of 66 raw array files. Earlier snapshot schemas lack fields introduced in later updates. The replay comparison projects modern snapshots onto the recorded schema before hashing. Serialization-container bytes and run timings are reported separately. artifacts/clean_replay.json contains the comparison results. artifacts/state_ledger.json enumerates model coefficients, recurrent buffers, optimizer tensors, preconditioner and checkpoint sizes at each boundary. The seven Lean source modules audit 33 distinct results with no custom axioms or unresolved placeholders.

A separate clean replay from update-125 assets exactly reproduces ten new snapshots, arrays in 37 raw files, and both new rollback records. The matched arms use fresh renderings of the same established state families, and update 175 adds disjoint name codes and fresh independent episode vectors.
