# NRI: Neural Representation Interface and typed-prior interpretability experiments

An isolated research directory. It is self-contained and touches nothing else in the repo.

**Question:** can neural networks be made more understandable and programmable by designing their
representation geometry, specifically ANLU-style typed token embeddings `e = c + t_τ + p`, and can
an LLM's interpretation of a network be made *executable and refutable*?

## Deliverables

| # | Document | Contents |
|---|---|---|
| 1 | [`docs/01_literature_review.md`](docs/01_literature_review.md) | Sourced review of WSP (Sparks, WeightCode, ERT, and 30+ Nov-2026 follow-ups and audits), LLM-assisted interpretability (HyVE), the mech-interp toolkit, model editing, representation geometry, and Muon/mHC/gated attention. Every source is tagged by how far it was verified. |
| 2 | [`docs/02_anlu_comparison.md`](docs/02_anlu_comparison.md) | ANLU split into hypotheses H1–H6; where the literature supports, contradicts or is silent; the revised hypothesis |
| 3 | [`docs/03_nri_spec.md`](docs/03_nri_spec.md) + [`schema/nri-0.1.schema.json`](schema/nri-0.1.schema.json) | The NRI: a typed, executable interpretation format; every claim is checked by intervention |
| 4 | [`docs/04_roadmap.md`](docs/04_roadmap.md) | Prioritized experiments R0–R7 with kill criteria |
| 5 | [`docs/06_prototype_results.md`](docs/06_prototype_results.md) | **The prototype**: 50 trained networks, causal metrics, a transfer test, instrument-validity controls, and a blinded LLM-interpreter pilot |
| 6 | [`docs/05_publication_pathway.md`](docs/05_publication_pathway.md) | What would be original rather than a replication, and where to publish it |
| 7 | [`docs/07_review_of_research_program.md`](docs/07_review_of_research_program.md) | Review of the five ANLU-program papers: citation fixes (the scaling-law citation is misattributed), internal contradictions, the symmetry argument, missing prior art (Syntactic Scaffolds 2018), recommended design changes |
| 8 | [`docs/08_untyped_inference_results.md`](docs/08_untyped_inference_results.md) | **ANLU as specified**: typed training, untyped inference, 40 networks. No speed-up; removal needs a mechanism; **types as an auxiliary target make internals ~2.7× more editable**, specifically |
| 9 | [`docs/09_r6_interchange_training.md`](docs/09_r6_interchange_training.md) | **R6**: interchange intervention training at the computation site → every variable perfectly localizable (DAS 1.00), op-swap edit 0.96, **held-out operand-shift edit 0.80 vs 0.04**, no accuracy cost |
| 10 | [`docs/10_r1_white_vs_black_box.md`](docs/10_r1_white_vs_black_box.md) | **R1**: blinded LLM interpreters, white-box vs black-box × baseline vs role-supervised networks, plus cross-evaluation of their edit programs on unseen networks (incl. IIT) |
| 11 | [`docs/11_preregistration.md`](docs/11_preregistration.md) | **Pre-registration** (committed before the run) of the dimensional-reasoning study: hypotheses, Holm-corrected primary family, decision rules |
| 12 | [`docs/12_dimensional_results.md`](docs/12_dimensional_results.md) | **Results**: P1 (editability) supported but small (0.36 vs 0.17); P2 (OOD unit generalization) not supported; IIT unstable (sign-ambiguity trap); partial specs give the best edits; compute-matched control null |
| 13 | [`docs/13_next_registration_plan.md`](docs/13_next_registration_plan.md) | Plan (not a registration) for the next study: variable-discriminating edits with a specificity metric, a designed-block positive control, reliable IIT training |
| 14 | [`docs/14_registration_role_swap.md`](docs/14_registration_role_swap.md) | **Registration** (committed before the run) of the role-swap study |
| 15 | [`docs/15_role_swap_results.md`](docs/15_role_swap_results.md) | **Role-swap result**: the edit advantage follows the declared variable in 12/12 seeds (primary Δ +0.37, p = 0.0005); copying real patterns works (0.8–0.9) but the fitted edit doesn't (0.2–0.3), so edit construction is the bottleneck |
| 16 | [`docs/16_registration_editors.md`](docs/16_registration_editors.md) | **Registration** (committed before scoring the fresh sample) of the editor comparison on the fixed role-swap networks: pooled vs route-aware editors in three tiers (weight edit / stored table / per-question), copy as benchmark |
| 17 | [`docs/17_editor_results.md`](docs/17_editor_results.md) | **Editor result**: the same value leaves a different pattern per unit; a unit-aware editor reaches 0.76 / 0.89 (copy 0.80 / 0.91; current editor 0.18 / 0.31), 0.97–0.98 on converged networks, with no rise in wrong-variable changes; but only as a per-question lookup. A single linear weight edit gains just +0.05–0.07 |
| 18 | [`docs/18_registration_permanent_edit.md`](docs/18_registration_permanent_edit.md) | **Registration** (committed before any editor touched the new networks): can the unit-aware edit be installed once (added layer) or within the existing weights (distillation)? New networks (seeds 400–411), 30% of questions reserved from the editors |
| 19 | [`docs/19_permanent_edit_results.md`](docs/19_permanent_edit_results.md) | **Permanent-edit result**: on new networks and reserved questions, the unit-aware edit installed once, as an added ~70-unit layer or by re-fitting the existing post-site weights, matches the stored table (0.90 mass / 0.87 acceleration vs 0.27 / 0.34 for the linear edit), with fewer wrong-variable changes; the existing-weights version is a large re-fit (35–59% weight change) |
| 20 | [`docs/20_design_unit_calculus.md`](docs/20_design_unit_calculus.md) | **Design** (not a registration): map every quantity in the computation (values, labels, label meanings, converted quantities, the calculator) and test whether label↔value relationships correspond to calculations. Feasibility probe: the calculator multiplies in discrete-log space (≈ 0.93 multiplicative-character concentration; additive flat) |
| 21 | [`docs/21_unit_calculus_pilot_findings.md`](docs/21_unit_calculus_pilot_findings.md) | **Pilot findings** (exploratory, n = 1–2): the 6-label design does not learn (4 labels does, unevenly); calculation type shows in answer geometry (scaled → discrete-log circles after the MLP; offsets → value-order circles already in attention); no converted quantity is ever a separable variable: value fuses early, the label stays separable through layer 1; the declared control failed |
| 22 | [`docs/22_registration_checkpoint_correction.md`](docs/22_registration_checkpoint_correction.md) | **Registration** (Issue #20; committed before training): checkpoint-guided correction pilot. 3 fresh `mass_only` networks, checkpoints 0/600/1,500/3,000/4,500/6,000, bitwise-matched control vs downstream-readout-correction branches from step 3,000 |
| 23 | [`docs/23_checkpoint_correction_results.md`](docs/23_checkpoint_correction_results.md) | **Checkpoint-correction result** (exploratory, n = 3): mass representations form between steps 600 and 1,500 in three distinct regimes (canonical-like / intermediate / route-dependent); the registered readout correction passed in 1 of 3 networks and met the 'improved' criterion narrowly (+0.055), but the same fold applied after training did as well (0.722 vs 0.705); no upstream reorganization; canonicalization destroys the calculation in the route-dependent network |
| 24 | [`docs/24_registration_atlas_continuous_edit.md`](docs/24_registration_atlas_continuous_edit.md) | **Registration** (Issue #22; committed before training): two-trajectory concept-formation atlas (61 checkpoints each, every 100 steps) and a continuous, validated **upstream** edit loop on `attn2.o` rows 0–15 that shrinks the mass × route interaction while keeping unit information; one control and one supervised network from the same seed |
| 25 | [`docs/25_atlas_continuous_edit_results.md`](docs/25_atlas_continuous_edit_results.md) | **Atlas result** (exploratory, one matched pair): mass becomes decodable at step 400, causal at 1,000, verified at 1,200, inside the declared block; layer 1 fuses unit into the value token; a discrete-log circle forms just before causal use; unit routes **split** at formation (no coalescence); the registered upstream edit was rejected at all 51 eligible checkpoints (E1), so the two networks stayed bitwise identical and the central claim is **not tested**; full interaction removal needs 4–13× the producer's norm and destroys accuracy |
| 26 | [`docs/26_registration_llm_in_the_loop.md`](docs/26_registration_llm_in_the_loop.md) | **Registration** (owner-directed follow-up to #22; committed before the loop network advanced): the research agent inspects one network every 100 steps and designs bespoke read-out and edit methods for any weights; every edit passes a fixed deterministic gate; the matched control is the pilot's control (bitwise identical until the first edit) |
| 27 | [`docs/27_llm_loop_precursor_findings.md`](docs/27_llm_loop_precursor_findings.md) | **Precursor findings** (doc-26 loop, stopped at step 2,000 when spec v1.0 superseded it): the agent's head inspection located the unit split (layer-2 head 0 copies a unit-split value-token code); joint upstream+readout interaction removal is cheap at steps 1,000–1,100 but later costs generalization; an editability / generalization / unit-information frontier, with guards under which a small editability gain is free; **edits during training were twice followed by optimizer divergence 60–90 steps later**, invisible to static checks; the control's organization is an attractor |
| 28 | [`docs/28_registration_adaptive_lineage.md`](docs/28_registration_adaptive_lineage.md) | **Registration** (spec v1.0, committed before training): two networks (seed 701), a Concept Lineage Engine (token/gradient tracer, feature lineage with events, concept records), a mandatory per-checkpoint supervisor review, declarative intervention primitives only, phase-aware validation with a sham check and a deterministic 100-step stability lookahead, budgets and a sealed-split guard |
| 29 | [`docs/29_adaptive_lineage_results.md`](docs/29_adaptive_lineage_results.md) | **Adaptive lineage result** (one matched pair, seed 701): a 61-checkpoint evidence-linked history (zero-plus-constant plateau; hidden equivalence structure; discrete-log circle at 1,100; formation with two balanced mass writers; spike and attractor; near-margin held-out jitter); 60 supervisor reviews, 2 dry-run interventions, **no edit justified**, so the outcome is not tested; sealed: inversion edit 0.96 but held-out add-one 0.09 (**editability follows the representation's algebra**); held-out failure is upstream; OOD_FINAL 0.35 vs development 0.65; 35% of lineage events were instrument artifacts |
| 30 | [`docs/30_registration_toolsmith_curriculum.md`](docs/30_registration_toolsmith_curriculum.md) | **Registration** (Issue #25, committed before study training): semantic toy (paraphrase, polysemy, conversion/equivalence/inverse) with an independent truth-contract validator and five split axes; one common pretrained student (seed 2501, stabilisation trigger) then matched continuations A fixed vs B LLM-adaptive (1,500 steps, mandatory reviews, bounded lessons, training pools only); sandboxed Toolsmith (static check, audit hook, nonmutation, controls gate, provenance registry); sealed sets never on disk, evaluated once; primary endpoint with paired bootstrap and retention guard; post-training feature programming (exploratory) |
| 31 | [`docs/31_toolsmith_curriculum_results.md`](docs/31_toolsmith_curriculum_results.md) | **Toolsmith + adaptive curriculum result** (one matched pair, seed 2501): **no adaptive advantage** — sealed primary B−A = −0.023 [−0.035, −0.011] (A better by the registered rule; CI anti-conservative for one pair); dev-selected sense gains reversed on sealed; 15 reviews (2 confirmed, 5 partly, 8 falsified); lessons moved output priors, not representations; 6 validated sandboxed instruments (unbound surface forms, curved mass code, readout-limited convert); feature programming: lexical query types installable (adapters best, bounded edit interferes), M±A mod 13 not installable by any method |
| 35 | [`docs/35_birth_of_concept_stage1.md`](docs/35_birth_of_concept_stage1.md) | **Birth of a Concept, Stage 1** — report-level re-analysis of the PR #27 conversion trainee (single held-out item; below-constant held-out; quantised swap metric; number causally usable after layer 1, not layer 2) |
| 36 | [`docs/36_birth_of_concept_pilot.md`](docs/36_birth_of_concept_pilot.md) | **Qualification pilot** (24 networks): canonical supervision at weight decay 1.0 composes in 3/3 seeds, entropy-matched control does not; representation precedes use; patch_semantics instrument; instrument defects fixed |
| 37 | [`docs/37_registration_concept_factorial.md`](docs/37_registration_concept_factorial.md) | **Registration** of the 4 × 2 factorial (96 networks, seeds 2001-2012 paired), reserved test, H1-H5, onset definitions, M1-M4, preservation and audit protocol — committed before training |
| 38 | [`docs/38_concept_factorial_results.md`](docs/38_concept_factorial_results.md) | **Factorial result**: C − D +0.55 and interaction +0.48 (all five contrasts significant, Holm); 12/12 C wd 1.0 networks compose, 0/84 elsewhere during training (B wd 1.0 partly on the reserved test); weight decay changes how the code is read (M3); collapses ride on instability episodes (19/21) and mostly recover; the episode-as-mechanism idea fails its population test |
| 39 | [`docs/39_plan_heldout_causal.md`](docs/39_plan_heldout_causal.md) | Held-out causal test of the canonical code (plan committed first; retrospective) |
| 40 | [`docs/40_independent_verification.md`](docs/40_independent_verification.md) | Independent re-derivation of every registered factorial result from archived weights: no discrepancy |
| 41 | [`docs/41_protocol_phase2_phase3.md`](docs/41_protocol_phase2_phase3.md) | Protocol + results: validated causal instruments (planted mechanisms), weight-decay mechanism, exact replay of 36 historical networks |
| 42 | [`docs/42_generalization_standard_and_proposal.md`](docs/42_generalization_standard_and_proposal.md) | Generalisation qualification standard (rev. 1: near-perfect ≥ 95% + causal; corrected sample size); prospective proposals (not run) |
| 43 | [`docs/43_supervision_audit_ledger.md`](docs/43_supervision_audit_ledger.md) | Supervision audit and scientific decision ledger |
| 44 | [`docs/44_literature_novelty_review.md`](docs/44_literature_novelty_review.md) | Literature and novelty review |
| 45 | [`docs/45_registration_window_replay.md`](docs/45_registration_window_replay.md) | Registration: 10-step exact replay of the critical window |
| 46 | [`docs/46_mechanistic_origins.md`](docs/46_mechanistic_origins.md) | **Mechanistic origins**: generalisers keep the declared block factorised (value + unit); failures lock in an interaction; per-part edits make the best generaliser perfectly editable; candidate mechanisms and reciprocal interventions |
| 47 | [`docs/47_registry_proposals_and_implications.md`](docs/47_registry_proposals_and_implications.md) | Proposed Issue #31 registry updates; implications for NRI, Paper Three, Paper Five, Genesis, Chess Vision (v1 adds Phase IV/V revisions, §47.5) |
| 48 | [`docs/48_registration_phase4_causal_engineering.md`](docs/48_registration_phase4_causal_engineering.md) | Registration: Phase IV causal engineering (P1–P3 training interventions, rescue, reverse, programming) + addendum A |
| 49 | [`docs/49_phase4_results.md`](docs/49_phase4_results.md) | **Phase IV results**: 46 training interventions (factorisation necessary during development, not after; prevention partial), training-free repair of 302, exact token programming |
| 50 | [`docs/50_handoff.md`](docs/50_handoff.md) | Handoff snapshot after Phase IV |
| 51 | [`docs/51_registration_phase5_decoder.md`](docs/51_registration_phase5_decoder.md) | Registration: Phase V, the decoder (D1–D7) |
| 52 | [`docs/52_phase5_results.md`](docs/52_phase5_results.md) | **Phase V results**: decoder classes, gradual birth of composition, discrete-log phase addition, failed programs and transplants, exact output operators |
| 53 | [`docs/53_registration_phase6_compilation.md`](docs/53_registration_phase6_compilation.md) | Registration: Phase VI, neural compilation (derivations, Designs C/L, qualification, instruction set, residual, comparison, hybrids, compiler) |
| 54 | [`docs/54_phase6_results.md`](docs/54_phase6_results.md) | **Phase VI results**: an exact, training-free constructed network in the existing architecture; internal-operator programming; the residual is pairwise token interactions; learned generalisers share the construction's causal variables but store them as a circle; hybrids fail; a general compiler |
| 55 | [`docs/55_registration_phase6_addendum_neuron_lens.md`](docs/55_registration_phase6_addendum_neuron_lens.md) | Registration: bidirectional neuron-level interpretability (neuron-lens adapted, exact Jacobians, validation first) |
| 56 | [`docs/56_phase6_addendum_results.md`](docs/56_phase6_addendum_results.md) | **Neuron atlas results**: averaged lenses fail validation (dark sector explained); the essential residual is lens-dark; single-frequency writers; direct path blocks output-only programming; escape purifies writes in all networks, generalisers then restore additive input |
| 57 | [`docs/57_registration_phase7.md`](docs/57_registration_phase7.md) | Registration: Phase VII (instruments, robustness, graph and Fourier compilers, direct path, hybrid learning, protection) + addendum A |
| 58 | [`docs/58_phase7_results.md`](docs/58_phase7_results.md) | **Phase VII results**: exact graph compiler; Fourier construction; corrected S-lens; fragility traced to saturated routing; compiled + learned coexist under residual-subspace protection |
| 59 | [`docs/59_registration_phase8.md`](docs/59_registration_phase8.md) | Registration: Phase VIII (audit, ablation, permissions, reusable operators, progressive acquisition, data efficiency, distributed routing, recompilation) |
| 60 | [`docs/60_phase8_results.md`](docs/60_phase8_results.md) | **Phase VIII results**: Phase VII reproduced bitwise, trainable count corrected; advantage from canonical semantic variables; output ownership guarantees compiled correctness for any parameters; bitwise retention across stages; compositions generalise, unknown rules memorise; routing and extraction targets not met |
| 61 | [`docs/61_track_b_cpu01.md`](docs/61_track_b_cpu01.md) | **Track B (CPU-01)**: role-swap trainer profile, qualified speed candidates (exact vs numeric tiers), workers × threads calibration; historical zoo reproduces bitwise but per-seed outcomes are not stable under rounding-level changes |
| 62 | [`docs/62_registration_phase9.md`](docs/62_registration_phase9.md) | Registration (draft, awaiting approval): Phase IX — matched 2×2×2×2 factorial of canonical variables × rendering read access × compiled registers × protection; availability vs accessibility vs causal sensitivity vs reuse; unfamiliar rules; Track C verification protocol |
| 63 | [`docs/63_registration_R2_consequence_prediction.md`](docs/63_registration_R2_consequence_prediction.md) | Registration: R2 — developmental consequence prediction across trained, programmed, hybrid and released networks (24 matched learners; programmed, trained and hybrid predictors; cross-type transfer) |
| 64 | [`docs/64_R2_results.md`](docs/64_R2_results.md) | **R2 results**: calibration rollout (p3) predicts exam consequence in every type (median ρ T 0.83, P 0.97, H 0.975, H→T 0.97); Taylor within-panel validity fails outside trained-network acquisition; loss-based predictors anti-aligned with acquisition + retention; T-fitted learned predictors transfer poorly; P > T confounded by unequal functional step size (reverses for acquisition at r = 0.1); releasing a hybrid erodes unseen exactness |
| 65 | [`docs/65_registration_universal02.md`](docs/65_registration_universal02.md) | Registration: CIE Universal-02, TinyTyped arm — active developmental supervision on historical T/P/H/HT learners and optimizer endpoints; 22 arms (protection, expansion, replay, EWC, projection, readout refit, transport, temporal controls, ADS); supplied vs observed structure; method selection; sealed exam |
| 66 | [`docs/66_universal02_results.md`](docs/66_universal02_results.md) | **Universal-02 results (TinyTyped arm)**: unrestricted development destroys the old function in 18/18 learners of every type; joint preservation + plasticity only by structural expansion into null(W_U) (10/384 runs: 7 static + 3 progressive, corrected in §66.7; only 3 also generalise the new task to unseen inputs), never by active supervision (replay, EWC, GPM, refit, transport, ADS); supplied structure reduces to freezing; degradation precedes detection; historical optimizer moments hurt H; Universal-01 row-space theorem verified on fresh instances; refit-schedule and probe design flaws reported |
| 67 | [`docs/67_registration_universal03.md`](docs/67_registration_universal03.md) | Registration: Universal-03 Stage 1 — preventive supervision with dense early monitoring, validated diagnostics, optimizer-state intelligence, within-run trained/hybrid supervisors, functional matching (R2b) |
| 68 | [`docs/68_universal03_stage1_results.md`](docs/68_universal03_stage1_results.md) | **Universal-03 Stage 1 results**: 0/422 joint successes at 500 updates; one ordinary update destroys P/H old skills; functional diagnostics validated (AUC 0.99–1.00, no false alarms on exact reorganisations; h drift false-alarms on every rotation); preventive gating preserves by rejecting nearly every AdamW proposal and does no better than a constant lr reduction; gate blind to unseen-rendering and chain damage; preview is the best consequence predictor, first-order Taylor anti-correlated; functional matching lowers predictability |
| 69 | [`docs/69_registration_universal10.md`](docs/69_registration_universal10.md) | Registration: Universal-10 — constructive supervision (kernel-projected updates, retraction, observation design), diagnosis before intervention, complete-domain self-distillation (1b), seed replication (1b-R), persistent lineages (Stage 2) |
| 70 | [`docs/70_universal10_results.md`](docs/70_universal10_results.md) | **Universal-10 results**: native in-place acquisition with exactly preserved computation on all 9,126 inputs via complete-domain self-distillation (H 4/3/4 of 4 across seeds; T ≈ 0.99, exact at one seed); bitwise-exact reclamation of certified-dead units without growth (P_C 0.97/0.95, stronger criterion); kernel-projected constructive supervision is exact on observations but gamed elsewhere; persistent lineages preserve all functions exactly over 4 stages while capacity is consumed (13 null dims per head); no self-improvement claim |

## Layout

```
nri/            package: tasks.py (typed task, 5 conditions), model.py (LayerNorm-free transformer),
                train.py (deterministic), analysis.py (IIA, DAS, head patching, role purity,
                edit programs, transfer), nri_exec.py (NRI executor), safe_expr.py (sandboxed
                expression evaluator, no eval), reference_nri.py
programs/       NRI weight programs (op_swap.py)
schema/         NRI JSON schema
pilot/          blinded-LLM-interpreter packaging and scoring
tests/          unit tests (determinism, exact rank-one-fold equivalence, executor, safe
                evaluator vs Python on every stored NRI document, rejection of unsafe input)
runs/zoo_*/     checkpoints + config + training log for every model (never overwritten)
results/        metrics.json, summary.md, executed NRI documents, figures, validity.json, pilot/
```

## Reproduce (CPU only)

```bash
pip install torch matplotlib pytest
python -m pytest -q tests/                                    # 140 tests, ~2 min
python validity_check.py                                      # instrument positive/negative controls
python run_experiment.py --seeds 5 --steps 3000 --wd 0.01     # ~15-30 min on 4 cores
python run_experiment.py --seeds 5 --steps 3000 --wd 1
python run_untyped_inference.py --seeds 5 --steps 3000   # doc 08, ~1 CPU-hour
python run_iit.py --seeds 5 --steps 3000                 # doc 09 (R6), ~1 CPU-hour
python run_dimensional.py --seeds 10 --steps 6000        # docs 11-12 (pre-registered), ~3 CPU-hours
python edit_specificity.py                               # doc 12 §12.8 (post hoc), ~15 min
python run_swap.py train --schedule warmup --seeds 300 301 302 303 304 305 306 307 308 309 310 311   # docs 14-15
python run_swap.py analyse --seeds 300 301 302 303 304 305 306 307 308 309 310 311
python run_swap.py report  --seeds 300 301 302 303 304 305 306 307 308 309 310 311
python run_editors.py --split test && python run_editors.py --report   # docs 16-17 (fixed networks)
python train_perm.py && python run_perm.py analyse && python run_perm.py report   # docs 18-19
python run_correction.py run && python run_correction.py report                   # docs 22-23 (Issue #20)
python run_atlas.py train && python run_atlas.py analyse && python run_atlas.py final && python run_atlas.py report   # docs 24-25 (Issue #22)
python run_lineage.py init; then per checkpoint: advance / inspect / propose / review; finally final && report  # docs 28-29
python run_sem.py freeze && python run_sem.py pretrain && python run_sem.py cont-init; then per block: review / lesson / advance; finally final  # docs 30-31
python -m toolsmith.runner validate|run <tool_id> name=ckpt_dir ...   # sandboxed supervisor-authored instruments
python make_figures.py
```

Training is bitwise deterministic (a test enforces it). Existing checkpoints are reused, not retrained.

## Security: NRI documents are untrusted input

NRI documents are written by interpreters, including LLMs, so the executor treats them as untrusted:
- **Expressions** (`binding`, `output_fn`, `scope`, `edit_fn`) are never passed to `eval`.
  `nri/safe_expr.py` interprets a small whitelisted subset of Python:
  - arithmetic, comparisons and conditionals;
  - indexing, list comprehensions and lambdas;
  - a few builtins: `range`, `len`, `min`, `max`, `abs`, `sum`, `any`, `all`, `int`, `list` and `enumerate`.

  There is no attribute access and there are no imports. Loops, lengths, nesting depth and
  integer sizes are bounded.
- **Edit programs** are Python files, which means running code. `execute(..., allow_programs=True)`
  and the pilot scripts' `--allow-programs` flag are required to run them. Use them only for
  reviewed programs or inside an isolated environment. Without the opt-in, an edit claim is
  recorded as an error, never as evidence.

