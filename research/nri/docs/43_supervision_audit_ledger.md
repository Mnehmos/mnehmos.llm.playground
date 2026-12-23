# 43 — Supervision audit ledger (Birth of a Concept, docs 35–42)

Every methodological decision, deviation, defect and correction in the program, with:
- **who** made it: O = owner, A = supervising agent;
- **when**, relative to the data it concerns: **pre** = before the data were seen, **post** = after;
- its **effect** on the claims.

**Provenance.** The supervising agent is Claude Code running in a cloud container. No specific model version is
inferred from attribution metadata.

**Purpose.** To let a reader check that no registered hypothesis, threshold or endpoint was changed after its data
were seen, and that every post-hoc change is labelled.

| # | date (2026) | item | by | pre/post | effect on claims | where |
|---|---|---|---|---|---|---|
| 1 | Nov | Pilot scorecard defect: held-out patch used trained combinations → `novel_combo_patch` | A | post (pilot) | pilot only; fixed before registration | doc 36 |
| 2 | Nov | Pilot: patch assumed number semantics → `patch_semantics` (number vs canonical) | A | post (pilot) | pilot only | doc 36 |
| 3 | Nov | Pilot: A's practiced score measured on others' combinations → `own_practiced` | A | post (pilot) | pilot only | doc 36 |
| 4 | Nov | Checkpoint requirement: full state every 100 steps (weights, optimizer, RNG, update decomposition) | O | pre (factorial) | enabled all retrospective work | doc 37 |
| 5 | Nov | `aux.*` parameter-name collision corrupted resume → `auxhead.*` names + uniqueness assert; name-sorted digest | A | pre (factorial) | none (caught by resume test) | doc 37 |
| 6 | Nov | Registration of populations, endpoints, H1–H5, M1–M4, onset thresholds (commit 1b54b0b) | A, O-approved | pre | defines confirmatory scope | doc 37 |
| 7 | Nov | Wrong `.gitignore` path committed 68 checkpoint files (37829c5); untracked in fa8ec10 (still in history) | A | — | none on results; repository size | git |
| 8 | Nov | Cohort-600 review written before reading output; corrected; rule: never write commentary before reading the data | A | during | review text only | reviews/ |
| 9 | Nov | Truncated output hid seed 2012's onset; onsets now recomputed directly | A | during | corrected | doc 38 |
| 10 | Nov | Doc-38 number errors corrected: new-frame 0.44→0.37; C ≥ 0.5 on 15/18 (not 16); 11/257 audits (not 10) | A | post | corrected before PR review | doc 38 |
| 11 | Nov | Owner review: `patch_semantics` uses trained contexts only; M2 ignores clustering | O | post | causal claim was limited to trained contexts; M2's precision overstated | doc 39 |
| 12 | Nov | Plan for held-out causal test + clustered M2 committed before running (51c546e) | A | pre (doc 39) | — | doc 39 |
| 13 | Nov | Doc-39 step-0 control failed (0.13–0.18) → excess over the no-intervention baseline | A | post (control) | reported as a deviation; all doc-39 rates are excess | doc 39 |
| 14 | Nov | "Archive preservation is the highest priority; do not launch training" | O | — | training paused; 96 archives delivered; owner verification pending | PRESERVATION.md |
| 15 | Nov | Independent re-derivation of all registered results from archived weights (separate code) | A | post | no discrepancy | doc 40 |
| 16 | Nov 25 | Phases II–III authorised with owner-side verification still pending; originals untouched | O | — | scope of this work | doc 41 |
| 17 | Nov 25 | Protocol doc 41 (instruments, H-A–H-E, replay ladder) committed before running (0b7c6b1) | A | pre | — | doc 41 |
| 18 | Nov 25 | Planted P3 failed the excess criterion (0.88): excess is bounded by 1 − baseline → switch rate added; P3 criterion re-stated on the switch rate | A | post (validation) | validation-driven instrument change, before any real-network result was read | doc 41R |
| 19 | Nov 25 | Probes fitted on ID inputs read 0.00 on OOD for networks whose block causally carries OOD values (0.99) → probes flagged invalid for OOD; causal OOD-source IIA used instead | A | post (validation) | probes not used as evidence about OOD | doc 41R |
| 20 | Nov 25 | Replay ladder Q1–Q3: EXACT before any reconstruction was launched | A | pre (Q4) | reconstruction claims carry the EXACT label | qualification.json |
| 21 | Nov 25 | Prospective experiments (doc 42 §42.2) written as proposals only; none run | A | — | requires owner approval | doc 42 |

## Invariants checked

* No registered hypothesis, threshold, endpoint or analysis in doc 37 was changed after training began. The
  reserved test was evaluated once (doc 38). Doc 40 re-derived it from weights with no discrepancy.
* No seed was excluded in any analysis.
* Exploratory results stay labelled: docs 39 and 41R are retrospective and exploratory.
* No original trajectory, checkpoint or measurement was modified. Archives and extracted weights are read-only.
  Their SHA-256 values are re-verified at the end of Phases II–III (doc 41R).

## Additions (2026-11-25, second session block)

| # | item | by | pre/post | effect | where |
|---|---|---|---|---|---|
| 22 | Owner corrections to the generalisation standard: partial vs near-perfect (≥ 95% exhaustive + causal ≥ 90%); n = 12 cannot give a 0.80 lower bound | O | — | doc 42 rev. 1; 108-network design withdrawn; about 50 per certified condition | doc 42 |
| 23 | Critical-window replay registered before running (doc 45); bitwise qualification at steps 1,000 and 2,000 passed for all 5 | A | pre | 705 states at 10-step resolution | doc 45 |
| 24 | Mechanism battery: attention route and computation-first ordering contradicted as explanations | A | post | reported as contradicted candidates C4/C5 | doc 46 |
| 25 | Class-mean edit construction erased context (minimum-norm least squares) → in-span edit used; the original construction is documented | A | post (method) | edit ladder uses in-span maps | doc 46 §46.3, `sci/edit_ladder.py` |
| 26 | Subspace edits: full 13-point fit is uninformative (R² = 1 by construction) → held-out-class fit | A | post (method), before reading results | geometry-linearity measure | `sci/subspace_math.py` |
| 27 | P4 per-part edit: prediction stated in doc 46 §46.5 before the measurement | A | pre | supported for factorised networks; "reverse in failures" not supported | doc 46R.2 |
| 28 | H-C cosine absent for A/B: bug fix, not a definition change | A | post | — | doc 41R.6 |
| 29 | H-E knee degenerate (max norm at step 0): reported as is, not redefined | A | post | — | doc 41R.6 |
| 30 | Step-0 control fails in the n = 33 descriptive stratum (24/2,304 cells; \|excess\| 0.061) | A | post | reported; stratum not used for claims | doc 41R.7 |

## Scientific decision ledger: observed / inferred / demonstrated

| claim | status |
|---|---|
| Registered factorial effects H1–H5 | **demonstrated** (registered, reserved test, independently re-derived) |
| Historical networks replay bitwise (36/36; window; resume) | **demonstrated** (exact reproduction) |
| Canonical code converted along never-trained combinations (C1.0) | observed (validated instrument; retrospective) |
| Present / readable / controlling separation | observed |
| Factorisation kept vs lost during the escape separates generalisers from failures | observed (24 networks); **causal necessity during development demonstrated** by registered interventions in 307 and 311 (superseded row below) |
| Strong decay prunes route-specific structure; the reader becomes reusable | observed (condition level); in role-swap, P3 (decay → 1.0 from step 2,000) helped only marginally (304: 0.25) — the factorial mechanism does not transfer as a rescue |
| Per-part edit succeeds in factorised networks | observed (single-pass interventions on fixed networks) |
| Head composition is a second requirement (C2) | inferred from observed partial cases (300, 305) |
| Cross-network transplant of the canonical code | observed |

## Additions (Phase IV and Phase V)

| # | item | by | pre/post | effect | where |
|---|---|---|---|---|---|
| 31 | Phase IV registration (P1–P3, rescue, reverse, programming) committed before any run | A | pre | doc 48 | doc 48 |
| 32 | P3 planted-mechanism criterion failed on excess (bounded by 1 − baseline) → switch rate added | A | post (method) | deviation 1 of doc 48; both measures reported | doc 49 |
| 33 | Addendum A (earlier starts for 304/310; extra break variants) registered before its runs | A | pre | 6 runs added; prediction "earlier rescues more" supported for 310 | doc 48 addendum A |
| 34 | All 17 matched controls bitwise identical at 20/20 checks | A | — | interventions are the only difference from history | doc 49 §49.4 |
| 35 | Registered rescues R1–R5 failed → R6, R7, R7L, R7A added **after** registration | A | post | labelled post-registration; 302 repair (0.93) is a post-registration result | doc 49 §49.1 |
| 36 | `compiled_value_edit` failed (≤ 0.44); a mathematical impossibility for a one-step linear form was shown | A | post | kept as a negative result | doc 49 §49.6 |
| 37 | Phase V registration (D1–D7) committed before any run | A | pre | doc 51 | doc 51 (664a6c7) |
| 38 | D1 registered synthetic construction failed its fidelity check (trained cells 0.33–0.89 except 307) → exact-context variant used; logged **before** interpreting classes | A | post (method) | doc 52 deviation 1; both outputs kept | doc 52 §52.1 |
| 39 | D4 explicit programs (single-frequency, additive, pair, per-order) all failed full-domain validation | A | post | negative result; no compact program claimed | doc 52 §52.3 |
| 40 | D5 transplants all at chance; no qualifying repair | A | post | negative result | doc 52 §52.5 |
| 41 | D6 constructed decoder not built (its precondition, an identified program, failed) | A | — | recorded as open | doc 52 §52.7 |
| 42 | D2/D3/D5 run as inline drivers, later recovered into `sci/phase5_drivers.py`; D5 re-run byte-identical | A | post | reproducibility | doc 52 §52.8 |
| 43 | Archive manifests for reconstruction (36) and window (5) committed; delivered copies; owner check **pending** | A | — | not marked complete | `runs/swap_recon/archives/PRESERVATION.md` |

## Ledger after Phase V: observed / inferred / demonstrated

| claim | status |
|---|---|
| Rewarding the interaction during the window destroys generalisation (307, 311) | **demonstrated** (registered causal intervention, bitwise controls; one run per network) |
| After consolidation factorisation is not necessary (311 keeps 0.92 at factorisation 0.15) | **demonstrated** for 311; 307 not testable (the interaction did not form) |
| Preventing the interaction before lock-in partly rescues failures (0.52–0.61), later does not | **demonstrated** (registered); rescue criterion not met |
| Failures' decoders are intact for canonical inputs; representation missing for unseen pairings | observed (oracle diagnostic) |
| Training-free repair of 302 (0.19 → 0.93) | observed, post-registration method, no oracle |
| Token-level and output-level programs compile exactly, compose and invert | **demonstrated** (mathematical identities, verified over the full domain) |
| Execution of programs on unseen inputs is bounded by generalisation (ρ = 0.96) | observed (7 networks) |
| 307's decoder is algorithmic; 300's interpolates | observed (deviation-1 construction) |
| The composing decoder forms gradually, together with fitting (307) | observed |
| Generalisers multiply by adding per-token discrete-log phases at one frequency coprime to 12 | observed structure (R² 0.90/0.92); the algorithmic reading is **proposed**; no exact program |
| Decoder transplant or construction | not achieved |

## Additions (Phase VI)

| # | item | by | pre/post | effect | where |
|---|---|---|---|---|---|
| 44 | Phase VI registration (derivations, designs, Q-criteria, predictions) committed before any evaluation | A | pre | doc 53 | doc 53 (446bbeb) |
| 45 | Designs C and L passed every Q-criterion on first build; float32 activations bitwise symbolic | A | — | "exactly programmed" claimed on Q-exact, not accuracy | doc 54 §54.2 |
| 46 | `unit()` contained a dead destination computation; removed and re-run, identical results | A | post (code) | — | `sci/instructions.py` |
| 47 | Residual prediction partly unsupported: effect not via ReLU-boundary cells | A | post | reported as is | doc 54 §54.4 |
| 48 | Per-pair split of the pairwise residual family added after R2 (exploratory refinement) | A | post | labelled exploratory | `residual_pairs.json` |
| 49 | H2 "wrong-code" control invalid (column permutation is absorbed by the affine fit); replaced by random regrouping before interpreting H2 | A | post (method) | deviation 3 | doc 54 §54.7 |
| 50 | H1 and H2 fail the repair criterion; H1's random-encoder control beats every learned encoder | A | post | negative results kept; double dissociation only directional | doc 54 §54.7 |
| 51 | Compiler exhaustive cap lowered 3·10⁶ → 1.2·10⁶ prompts for runtime | A | post (method) | deviation 2; larger domains sampled and labelled | doc 54 §54.6 |

## Ledger after Phase VI

| claim | status |
|---|---|
| The task's computation can be compiled into the existing architecture without training, exactly | **demonstrated** (exhaustive, float32 bitwise-symbolic; real-arithmetic bound < 10⁻¹⁰⁰) |
| Internal operators (6), unit conversions (60), binding, decoding compile exactly, independently, reversibly, composably | **demonstrated** (exhaustive) |
| The compiler generalises across primes, operand counts, unit scales and expressions | **demonstrated** for the grid (exhaustive ≤ 1.2·10⁶ prompts, sampled beyond) |
| One ReLU layer cannot add phase vectors exactly; integer logs plus hats can | mathematical (D0, D1) |
| The learned decoders' residual is essential readout structure made of pairwise token interactions | observed (7 networks) |
| Generalisers' M code is factorised, 2-D and interchange-equivalent to the construction, but circular | observed |
| Constructed parts repair learned networks | **not supported** |
| Constructed networks are exact but fragile; learned ones robust | observed |

## Additions (Phase VI addendum)

| # | item | by | pre/post | effect | where |
|---|---|---|---|---|---|
| 52 | Addendum registered (doc 55) before measurement; Anthropic posts not readable (network policy), only owner's summary used | A | pre | citations flagged unverified | doc 55, CITATION_CHECKS |
| 53 | Validation: S-lens (V4) and averaged-lens sectors (V5) failed on constructed nets → not used for learned-net interpretation | A | pre-interpretation | measures reported but excluded | doc 56 §56.1 |
| 54 | V3 count criterion mis-specified (omitted competitor hats) | A | post | support criterion passes; count reported | doc 56 §56.1 |
| 55 | N6(a) failure traced post hoc to the direct residual path (margin metric hid it); extra measurement `direct_path.json` | A | post | reported as finding | doc 56 §56.5 |
| 56 | Predictions not supported: variance ordering not worst; failures also purify writes | A | post | reported | doc 56 §56.3, §56.6 |

## Additions (Phase VII)

| # | item | by | pre/post | effect | where |
|---|---|---|---|---|---|
| 57 | Phase VI dark-sector statements marked provisional before Phase VII | A | pre | doc 56 status note | doc 56 |
| 58 | Phase VII registration (doc 57) and addendum A (the exact H/K configuration) committed before runs | A | pre | — | doc 57 |
| 59 | Clarification before any training run: the constructed heads' full q/k/v rows are frozen (not only columns 0–63) | A | pre | documented in `sci/hybrid.py` | doc 58 |
| 60 | I2 failed V5′ narrowly (2.25 against ≤ 2) and I3 failed; per the rule, neither was applied to learned networks; the dark residual is unresolved | A | post | criteria not relaxed | doc 58 §58.2 |
| 61 | Background jobs were stopped at the 30-minute and 2-hour harness limits; incomplete runs were resumed with skip-completed (no completed run was rerun or replaced) | A | post (operational) | 48/48 hybrid runs and all robustness variants complete | doc 58 |
| 62 | Condition A first build had an undersized stage-2 ladder (an IndexError before any evaluation); fixed | A | pre-eval | A exact | `sci/hybrid.py` |
| 63 | Predictions not supported: D2 "partial" (it was complete); R1+R2+R3 robustness target; hybrid data-efficiency at 25% | A | post | reported | doc 58 |

## Ledger after Phase VII

| claim | status |
|---|---|
| Computational graphs compile exactly, with observable, interchangeable, programmable intermediates; cost linear in nodes | **demonstrated [E]** (4 named + 60 random expressions) |
| Fourier (periodic) construction is exact | **demonstrated** (real arithmetic; float32 argmax-exact [E]) |
| Interventional and integrated-gradient S-lenses are valid | **demonstrated** on constructed networks (V4′) |
| Exact per-prompt Jacobians predict ablations in learned networks; averaged lenses under-predict 4–8× | observed [T] |
| Constructed networks are fragile because of saturated sparse routing; balanced minimal gains help about 10×; geometry, margins and readout redundancy do not | observed [S] |
| Compiled and learned computation coexist with residual-subspace protection (full data) | **demonstrated [T]**, 3 seeds × 2 conditions, exact sub-circuit at every evaluation |
| Protection needs both write-blocking and output-level preservation when data are scarce | observed [T] (25% regime) |
| Hybrids learn the unknown operation from less data | **not supported** at 25% |

## Additions (Phase VIII)

| # | item | by | pre/post | effect | where |
|---|---|---|---|---|---|
| 64 | Phase VII effective trainable count was overstated (191,516 counted the 38,656 write-blocked entries); correct value 152,860 | A | post (audit) | corrected in doc 60 §60.1; doc 58 not altered | doc 60, `runs/phase8/accounting.json` |
| 65 | `spec_terms('lin')` bug (constant only for one force unit) found during MR verification; fixed and re-run before reporting | A | pre-report | compiled R4 exact | `sci/modular.py` |
| 66 | G2 select test with a 3-valued S operand failed; operands must be 13-valued (assert added); case changed to A; suite re-run | A | pre-report | 3/3 select cases exact | `sci/graph2.py` |
| 67 | E-modular coverage key collision (`M*100+A*10+fu`); fixed and re-run (sampler unaffected) | A | pre-report | coverage figures corrected | `sci/p8_q.py` |
| 68 | Not supported / not met: P matches K5 on OP₂; R2 robustness target (0.52 vs 0.95); MR registered extraction criterion (0.81 vs 0.99); 25% learning | A | post | reported as failures | doc 60 |
| 69 | MR trained-pairs-only extraction is post hoc; no automated-discovery claim | A | post | labelled post hoc | doc 60 §60.8 |
| 70 | Phase VII hybrid results reproduced bitwise (11/11 runs) | A | pre-analysis | audit passed | `runs/phase8/audit/comparison.json` |
| 71 | **Flag for owner review (Track B, CPU-01, outside this phase).** The historical role-swap zoo reproduces bitwise on this machine (mass_only s307 replay = historical `model.pt`). But rounding-level trainer changes (gradients equal to ~1e-7 at the same weights) altered per-seed outcomes: mass_only s307/s311 OOD 0.998/0.999 → 0.14–0.79 across fast-path variants; the neither arm was stable. The s307/s311 outcomes studied as a "critical window" (doc 46 and following) are therefore reproducible but not robust to numerics; seed-specific mechanistic claims should be read as describing rare trajectories, and arm-level claims should rest on population statistics. No historical document altered. | A | post | owner approved committing the report (25 Nov 2026); manuscript distinguishes the reproducibility tiers | doc 61, `trackb/` |
| 72 | Track C report (owner-supplied, external, package not verified) independently reproduced Phase VI/VII constructions at `f5ab660` (9,126/9,126; R1 gain 0.02371374) and reports a new negative result: three binding edits fail on top of the rebalanced R1 | external | post | cited as corroboration, unverified | doc 60 §60.7 |

| 73 | E structured-sampler cell key collides across operations (`op*10000` vs `M*1000`, M ≤ 12): 1,014 cells merged into 897; runs reported as executed, coverage measured post hoc | A | post | structured coverage 0.98–0.99 rather than 1.00 | doc 60 §60.6, `sci/p8_ecov.py` |
| 74 | E group stopped by the 2-hour background limit at 40/48 runs; resumed from checkpoints, no completed run re-run | A | post (operational) | 48/48 complete | doc 60 |
| 75 | E prediction "25% failure = canonical-coverage failure" not supported for the transformers (coverage ≥ 0.96 at 25%; training accuracy 1.00 with familiar 0.44–0.75 = memorisation); supported for E-modular. Read-restriction interpretation is post hoc | A | post | reported | doc 60 §60.6 |

| 76 | Phase VIII approved as complete by the owner (25 Nov 2026); PR #36 kept unmerged | owner | — | — | — |
| 77 | Independent-track updates recorded as reported, **unverified**: Track C decoder continuation (ternary and factored-binary decoders at 100% under 1% additive / 5% multiplicative noise, 20 seeds; factored decoder 8,125 parameters versus 33,920); Track A MM-02AC (≈ 4.39% nominal savings, slower than GEMM); longitudinal 5M-parameter reuse experiment (primitive preserved bitwise; transfer on familiar but not new states) | external | pre | manuscript robustness conclusions unchanged pending §62.V | doc 62 §62.0 |
| 78 | Phase IX registration (doc 62) drafted and committed before any Phase IX run; awaiting owner approval; Track C package not yet available to this session | A | pre | — | doc 62 |
| 79 | R2 (doc 63) executed as registered; §63.9 pre-execution correction of prediction 1 (degenerate as written) | A | pre | — | doc 63 §63.9 |
| 80 | R2 predictions: 1 (Taylor within-panel ≥ 0.9) **not supported** in P/H/HT, T only on p2; 2 P > T supported and clear, "H/HT in between" not supported; 3 supported; 4 supported; 5 **not supported** (T's o1 is a floor effect) | A | post | reported | doc 64 §64.3 |
| 81 | Post hoc (not registered): matched relative step is unmatched functionally across types; P > T reverses for acquisition at r = 0.1 (clear); pooled Taylor ρ for T inflated by pooling objectives; `rho()` scores constant inputs as 0 | A | post | labelled exploratory | doc 64 §64.5, §64.7 |
| 82 | R2 design error found after doc 64: o2 shares the output head with o1, so acc_old + acc_new ≤ 1 (0 violations in 1,152 records); 10/24 learners have zero headroom and ΔJ ≤ 0 is forced. "No action improved P/H" withdrawn; prediction 2 additionally confounded; loss anti-alignment narrowed to conflicting objectives | A | post | corrected in place, original text kept | doc 64 §64.8 |
| 83 | Universal-01 polynomial endpoints and source unavailable in this session (README only on `research/cie-universal-01`); Universal-02 run on transformer learners with actual historical learner and optimizer endpoints; no substitution | A | pre | recorded | doc 65 §65.0 |
| 84 | Universal-02 registered (doc 65) before outcomes; one validation-detail correction during the sweep (aux head, not type embedding, lacks moments), no outcome read | A | pre | corrected in place | doc 65 §65.7 |
| 85 | Universal-02 predictions: 1 partial (destruction 18/18; acquisition fails T/P); 2 substance supported, threshold crossed in 4/8 cells; 3 partial (H 4/4, P 2/4, HT 1/4, T 0/6; generalisation clear); 4 not supported (probe too weak); 5 not supported; 6 refit yes / GPM no; 7 numerically yes but `gpm_supplied` = fixed protection; 8 schedule comparison degenerate at final state, post hoc time-averaged reported; detection not supported; 9 supported at ceiling; 10 supported | A | post | reported | doc 66 §66.3 |
| 86 | Design errors found in analysis: refit schedules identical at final state by construction (learner never trains through maintained readout); one-hot LS probe below threshold at t = 0 on intact networks (invalid detection signal and upper reference) | A | post | reported, post hoc measures labelled | doc 66 §66.6 |
| 87 | Universal-02 joint count misreported as 7 (static `expand` only); actual 10 = 7 static + 3 progressive (`expand_prog`: P_C, P_C_R1, H_6301). Stronger criterion (also new unseen ≥ 0.90): 3/384. Exact (real-arithmetic) vs float32 numerical preservation distinguished; bitwise logit identity not established | A | post | corrected in place, original text kept | doc 66 §66.7 |
| 88 | Universal-03 Stage 1 registered (doc 67) before outcomes; Experiment F decision rule passed (TPR 0.99, FPR 0.012) so the registered gate was used | A | pre | — | doc 67 §67.3, doc 68 §68.2 |
| 89 | Universal-03 Stage 1: 0/422 joint; predictions B1 supported, B2 partial (HT 0/4), B3 not supported (lr-matched ≥ prevent in all types), B4 not supported, B5 supported, B6 not supported, B7 mixed, B9 U2 H effect not replicated at 500 updates, B10 not achieved; C1 not supported (matching lowers predictability), C2 supported 19/20, C3 not supported, C4 supported; F1–F3 supported, F4 not supported | A | post | reported | doc 68 |
| 90 | Deviation: dense-monitoring prediction B1 used recombination agreement (logged, F-validated) in place of buffer raw agreement (not logged per update); lr_matched/mag_matched degenerate where prevent accepted nothing; screening budget below U2 expansion's needs | A | post | reported | doc 68 §68.6 |
| 91 | Universal-10 Stage 1 registered (doc 69) before outcomes; Stage 1b (complete-domain distillation), Stage 2 (lineages) and 1b-R (seeds) registered later, each before its own runs; 1b/1b-R motivated by partial results and labelled | A | pre | — | doc 69 §69.7–69.9 |
| 92 | Universal-10 `reclaim` arm not exact: native weights masked by zero gradient remained in AdamW (weight decay + historical momentum moved them; max abs logit change 0.6-27). Corrected `reclaim_fixed` bitwise exact 18/18; original kept | A | post | corrected, both reported | doc 70 §70.7 |
| 93 | Universal-10 verdicts: diagnosis B1/B2 not supported, B3/B4 supported; construction 5/7/9/10/11/13 supported, 6 not supported, 8 partial (window rates not logged), 12 achieved by distillation and reclamation only; 1b 2/3 supported (P fails); 1b-R supported; Stage 2: preservation exact all lineages, G1 commits 2/3, accumulation mixed, capacity shrink supported, no false commits | A | post | reported | doc 70 |
| 94 | Main Universal-10 sweep stopped once by the background time limit at 172/216; resumed skipping completed runs | A | post (operational) | complete | doc 70 §70.7 |
| 95 | Recovery attempt (read only): learned developmental policies (G05 S08 433-parameter stopping policies, Gap Closure frozen developmental policies, Study05 intervention selection) not found on any branch, pull-request head, deleted history, issue, comment or release of this repository, nor in the owner's Google Drive or Gmail; only the SHA-256 hashes in `research/ARTIFACTS.md` exist. Nothing overwritten | A | post | archive-only claims remain unreplayable until the owner supplies the zips | Mnemosyne Part 11 E report (external) |
| 96 | Stitching study on the 36 role-swap networks (same task, 40 ordered pairs, resid_pre_mlp split): direct, signed permutation, permutation+scale and representation-matched affine maps reach ≥ 0.95 in 0/40 pairs; affine trained through the frozen decoder 12/40; one-hidden-layer MLP (64) 35/40; untrained-encoder control 0/40. Cross-task composition not tested | A | post (exploratory) | compatibility shown, composition not shown | Mnemosyne Part 10 report (external) |
| 97 | External Part 8 hybrid/SMDN prototype re-run with fresh seeds 100-109: headline claims hold; budget-fed memory benefit weakened to about 1.5 s.e., collective-usefulness gain fragile (appears in one variant or the other, not reliably) | A | post | those two secondary claims demoted | Mnemosyne Part 10 report §1 (external) |
| 98 | Universal-10 Stage 2 later tasks G2-G4 never qualified in place in any lineage (expansion 0.63-0.72; distillation rejected at preservation 0.93-0.98); adopted as the in-place comparator for Part 11 cross-task cooperation. Reading of doc 70 §70.4, no new runs | A | post | defines comparator; no change to doc 70 | doc 70 §70.4 |
| 99 | Part 11 B: cross-task interfaces from other encoders into frozen Universal-10 lineage decoders perform the same as fresh decoders (Δ −0.02 ± 0.05); encoders trained only on F = M·A·S fail G2-G4 for lack of factor information | A | design pre, interpretation post | no reuse benefit from frozen lineage decoders | Mnemosyne Part 11 B/C report (external) |
| 100 | Part 11 B: fine-tuning, transfer, progressive and scratch baselines all < 0.30 on G2-G4 at 1,536 prompts, 2,000 steps, one setting; fine-tuning destroys F (retention 0.09-0.39) | A | pre (settings fixed in advance) | baselines weak at this budget; one setting only | Mnemosyne Part 11 B/C report (external) |
| 101 | Part 11 C run 1: recursive library worse than flat (biased linear screen; composite outputs memorized) | A | post | recursion not supported | Mnemosyne Part 11 B/C report (external) |
| 102 | Part 11 C run 2: recursion gain equal on unrelated-task controls, so not compositional | A | controls pre, verdict post | apparent gain attributed to non-compositional effects | Mnemosyne Part 11 B/C report (external) |
| 103 | Part 11 C run 4: second-generation joins capped by the product of parent accuracies; no task ≥ 0.9; per-task cost rises with library size | A | post | cumulative development not demonstrated | Mnemosyne Part 11 B/C report (external) |
| 104 | Part 11 A/D: Part 10 §2.5 hypothesis "pairs differ by characters and that explains affine failure": **not supported as a predictor** (coverage ρ ≈ 0 with affine success); supported as a mechanism on programmed codes | A | post | Part 10 §2.5 must be read as mechanism, not predictor | Mnemosyne Part 11 A/D report (external) |
| 105 | Part 11 A/D: CKA, matched R², decoder-weighted R², LogME do not predict stitching success (AUC 0.5–0.7) | A | post | static similarity is not a valid pair screen on this benchmark | Mnemosyne Part 11 A/D report (external) |
| 106 | Part 11 A/D: Linear probe of the target as a module screen fails cross-task (ρ −0.53 to −0.75) | A | post | first selection rule sent to C was corrected within the hour | Mnemosyne Part 11 A/D report (external) |
| 107 | Part 11 A/D: Programmed product → canonical predicted impossible; it works affinely through a section | A | post | prediction rule revised (sections); counted as a failed prediction | Mnemosyne Part 11 A/D report (external) |
| 108 | Part 11 A/D: Programmed raw k1 → raw k1 affine failed from random start (0.69); 1.00 from least squares | A | post | some "affine fails" are optimisation; checked on real pairs (not the cause there) | Mnemosyne Part 11 A/D report (external) |
| 109 | Part 11 A/D: Programmed raw k5 → canonical k1: every single interface fails (best 0.50: MLP-256, two-layer MLP, degree 6); the two halves each work (0.995–0.999) | A | post | a chain of the two working halves also fails (0.26; 0.54 refitted): stitched outputs are off-manifold and do not compose | Mnemosyne Part 11 A/D report (external) |
| 110 | Part 11 A/D: Validation-passing fits that fail test: 19 of 920 sweep fits; 0–8% of sequentially selected pairs | A | — | all reported successes are test-based | Mnemosyne Part 11 A/D report (external) |
| 111 | Part 11 A/D: A draft of this report claimed the two-step chain works (about 0.99) before it was run; the run gave 0.26. Corrected before release (same failure mode as doc 43 item 8) | A | post | claim reversed | Mnemosyne Part 11 A/D report (external) |
| 112 | Part 11 A/D: Affine rank 64 scored below rank 32 (11 vs 14 of 40) with the same optimizer | A | post | optimisation noise of about ±3 pairs on affine counts | Mnemosyne Part 11 A/D report (external) |
| 113 | Part 11 A/D: One optimizer setting (Adam 3e-3) for all interfaces; no per-family tuning | A | pre | small-width results may be pessimistic | Mnemosyne Part 11 A/D report (external) |
| 114 | **Correction to item 100:** a progressive network tuned over 13 configurations reaches 0.955 on G2 (composite 0.90) at 24.4 M against 4.7 M MFLOP; the winning setting is isolated; on G4 it reaches 0.24 (composite 0.65). The sprint-1 statement that all baselines collapse no longer holds for the progressive network | A | grid pre; extensions post (after edge results) | item 100 superseded for progressive networks; composite advantage on G2 is compute, not accuracy | Mnemosyne Part 11 B/C sprint 2 report (external) |
| 115 | Part 11 B sprint 2: fine-tune, transfer and scratch stay ≤ 0.35 on G2/G4 after tuning; fine-tuning keeps F at 0.18-0.20 | A | pre | item 100 confirmed for these baselines | Mnemosyne Part 11 B/C sprint 2 report (external) |
| 116 | Part 11 C sprint 2: G4 composite capped at 0.65; factor errors compound and data is limited (five whys in report) | A | post | G4 composite not qualified | Mnemosyne Part 11 B/C sprint 2 report (external) |
| 117 | Part 11 C sprint 2: recursive joins for H1/H2 at 0.6% of flat's cost with equal or better accuracy; other accuracy differences not specific (unrelated controls gain too); G3 regression from a correlated composite shortcut | A | controls pre; interpretation post | recursion saves search cost on H1/H2 only; no compositional accuracy gain shown | Mnemosyne Part 11 B/C sprint 2 report (external) |
| 118 | Part 12 III: **Correction to item 103:** Part 11 "product-of-accuracies cap" withdrawn. Discrete chains obey an additive union bound over distinct modules; continuous chains have no bound in stage accuracies (0.999 and 0.995 → 0.26) | A | theory before; checks after | item 103 superseded | Levario Ramirez Part 12 III report (external) |
| 119 | Part 12 III: Snap to the valid codebook by decoded symbol restores the programmed chain from 0.26 to 0.9926, equal to the push-forward union bound | A | prediction before run | reported | Levario Ramirez Part 12 III report (external) |
| 120 | Part 12 III: Trained joins: exact-join accuracy beats the product in all cases, and min(p, q) through zero absorption (K2 0.43); parent errors coincide 1.4–2.9× more often than chance | A | after | reported | Levario Ramirez Part 12 III report (external) |
| 121 | Part 12 III: Exact chains stop degrading at depth 4 (0.48 = depth 3; tree product 0.18); learned-lookup chains degrade (0.24) from node error; tables match the true relation on 38–88% of cells | A | after | reported | Levario Ramirez Part 12 III report (external) |
| 122 | Part 12 III: Averaging 3 disjoint-parent replicas: G1 0.91 → 0.96, H1 0.70 → 0.83, K1 0.55 → 0.71; levels off at error ≈ 0.035; fails on unseen (61–74% all wrong) | A | after | reported | Levario Ramirez Part 12 III report (external) |
| 123 | Part 12 III: Joint latent decode (expressions supplied, reference only) is depth-flat: 0.84–0.90 at depth 2, 0.84–0.86 at depths 3–4 | A | after | reported | Levario Ramirez Part 12 III report (external) |
| 124 | Part 12 III: Negative: confidence-filtered tables, soft joins, plurality vote, weak representation matching | A | after | reported | Levario Ramirez Part 12 III report (external) |
| 125 | Part 12 I-II: Functional equivalence through the receiving module's own decoder (logit distillation; post-MLP state matching) does not make interfaces chain: 0.07-0.52 vs 0.99 for representation matching; ruled out as the weakest constraint | A | post | ruled out | Levario Ramirez Part 12 I-II report (external) |
| 126 | Part 12 I-II: Matching only the receiving code's subspace fails (0.47-0.61): consumers read null-space directions arbitrarily | A | post | ruled out | Levario Ramirez Part 12 I-II report (external) |
| 127 | Part 12 I-II: A DAgger-style consumer refit reaches 0.54 (Part 11 data), below representation matching | A | post | reported | Levario Ramirez Part 12 I-II report (external) |
| 128 | Part 12 I-II: A canonical one-hot interface (supplied factors, reference arm) fits familiar prompts but fails unseen renderings (0.27) | A | post | reference arm limited | Levario Ramirez Part 12 I-II report (external) |
| 129 | Part 12 I-II: NEGATIVE: autonomous input reconstruction (4 new nets, seeds 300-303) makes M and A readable (0.94-1.00) but lowers G2-G4 fresh-head accuracy to 0.08-0.11 (plain nets 0.19-0.24); preserving information is not sufficient, invariance is | A | post | hypothesis 'preserve information' not supported | Levario Ramirez Part 12 I-II report (external) |
| 130 | Part 12 I-II: 4 of the 8 factor-supervised zoo runs at seeds 300-303 (mass_only s301, s303; acc_only s302, s303) never converged (own F about 0.59); excluded from the reference means | A | post | exclusion disclosed | Levario Ramirez Part 12 I-II report (external) |
| 131 | Part 12 I-II: **Correction to item 99 and Part 11 B/D wording:** Part 11 called all zoo networks 'F-only'; mass_only and acc_only also had IIT factor supervision; only 'neither' is plain F training. Part 11 donor findings should read 'neither = plain, others = factor-supervised' | A | post | item 99 wording superseded | Levario Ramirez Part 12 I-II report (external) |
| 132 | Part 12 I-II: Open: the raw circle code at 6,000 examples (0.35) did not improve as the coverage law predicts | A | post | prediction failed; open | Levario Ramirez Part 12 I-II report (external) |
| 133 | Part 12 III sprint 2: Theorems 7-9: replication removes independent error at O(log n) cost; common-mode error floor; readout shift has no free extrapolation (no-free-lunch on the finite domain) | A | proofs | reported (analytical) | Levario Ramirez Part 12 III report §12 (external) |
| 134 | Part 12 III sprint 2: **Correction to item 122:** unseen G2-G4 failures are not information loss. No exact collisions (tier 1 empty); a panel-trained MLP reads 0.69-0.88, against 0.18-0.62 for familiar-trained readers | A | tiers fixed pre; result post | item 122's interpretation superseded | Levario Ramirez Part 12 III report §12 (external) |
| 135 | Part 12 III sprint 2: Cost of the unseen region: 0.22 → 0.89 (G2) and 0.27 → 0.94 (G3) with 0 → 888 unseen labels, about +0.15 per doubling | A | post | reported | Levario Ramirez Part 12 III report §12 (external) |
| 136 | Part 12 III sprint 2: Failed inference kept: 'information missing from all copies' (sprint 1) was an accessibility measurement, not an information measurement | A | post | sprint-1 inference withdrawn | Levario Ramirez Part 12 III report §12 (external) |
| 137 | Part 12 IV-V: **Correction to item 114:** the tuned progressive network on G2 reaches ≥ 0.95 in only 2 of 4 seeds (0.955, 0.959, 0.567, 0.580; mean 0.765). The matched composite reaches 0.906 at 15.5 M MFLOP, against 34.0 M for the progressive search plus seeds | A | post | item 114 superseded (single-seed result not robust) | Levario Ramirez Part 12 IV-V report §6 (external) |
| 138 | Part 12 IV-V: Frozen library without reuse beats progressive, continual-replay and scratch learners on every task family at lower compute; the advantage is static (cost has zero slope with curriculum position) | A | post | advantage is not cumulative | Levario Ramirez Part 12 IV-V report §6 (external) |
| 139 | Part 12 IV-V: NEGATIVE: in random curriculum orders, reuse through joins doubles total cost; preservation costs 30-32 M MFLOP and saves 4-5 M; 5 of 9 joins worse than the builder | A | post | cumulative reuse not supported | Levario Ramirez Part 12 IV-V report §6 (external) |
| 140 | Part 12 IV-V: Exact: in a random order a task with a single exact parent pair is joinable with probability 1/3; expected joinable tasks 9.91 of 30; break-even requires J·C_b > n_p·C_p, measured C_p/C_b = 1.43 | A | post | analytical obstruction to reuse in random orders | Levario Ramirez Part 12 IV-V report §6 (external) |
| 141 | Part 12 IV-V: Exact, failed hypothesis: all 27 zoo encoders are injective on the 9,126 prompts, so the 'new-information' tasks did not require new information | A | post | task design invalid for that arm; kept | Levario Ramirez Part 12 IV-V report §6 (external) |
| 142 | Part 12 IV-V: Curated sprint-3 order: the registered composition rule passes (0.71 at 17 vs 56 M MFLOP) but the decisive rule fails (generation-3 accuracy drops 0.09) | A | post | decisive criterion not met | Levario Ramirez Part 12 IV-V report §6 (external) |
| 143 | Part 12 IV-V: **Correction to item 138:** 16 of the frozen library's 27 networks had factor supervision (acc_only and mass_only, lambda_iit = 3). With only the 11 plain networks, accuracy on unfamiliar combinations falls from 0.80 to 0.36 (generations 2 and 3: 0.27 and 0.29). Rivals restricted to plain networks: progressive network with plain frozen column 0.34, continual learner from neither_s300 0.14, scratch 0.13. The plain library still leads on compositions at about one fifth of the progressive network's compute, but loses to scratch on new-information tasks (0.72 vs 1.00). Obstruction and join-reach results unaffected | A | post | item 138's library advantage largely due to supplied factor supervision | Levario Ramirez Part 12 IV-V report §3b (external) |
| 144 | Five-design comparison sprint 1: Designs 1, 2, 4 (autonomous): no held-out gain over 12 tasks (≤ +0.03); gen-1 accuracy 0.07–0.71 | A | registered | **negative**: no autonomous cumulative development on F13 | Levario Ramirez five-design report §8 (external) |
| 145 | Five-design comparison sprint 1: Curriculum labels are injective on the 507 canonical classes; pool covers 503 | A | post | invariant partition is identifiable from task supervision alone | Levario Ramirez five-design report §8 (external) |
| 146 | Five-design comparison sprint 1: Coverage law for composition: K2 at 256 examples 0.86 (stored symbols) vs 0.48 (canonical base); prediction 0.83 vs 0.44 | A | post | composition saves ≤ K/q examples, only when sample-limited | Levario Ramirez five-design report §8 (external) |
| 147 | Five-design comparison sprint 1: Proposition: in a closed finite task world, marginal cost falls once (canonical code) then floors | A | post | "sustained decline" unattainable on F13 as posed | Levario Ramirez five-design report §8 (external) |
| 148 | Five-design comparison sprint 1: Design 5 on supplied canonical code: held-out at 256 examples 0.38 → 0.57; zero-training lookup acquisitions; 0 evictions | A | registered (addendum A) | **reference only** (supplied factors) | Levario Ramirez five-design report §8 (external) |
| 149 | Five-design comparison sprint 1: Design 4 matched memory evicts 7/12; cross-fitting inexact modules triples storage | A | registered | preservation cost tied to module exactness | Levario Ramirez five-design report §8 (external) |
| 150 | Five-design comparison sprint 1: Design 5 on plain base worse than flat (0.27 → 0.19) | A | registered | negative; noisy discrete contracts harm | Levario Ramirez five-design report §8 (external) |
| 151 | Five-design comparison sprint 1: Continual + 50% replay: F 1.00 → 0.79 ± 0.08 | A | registered | baseline forgetting recorded | Levario Ramirez five-design report §8 (external) |
| 152 | Part 13 learner: NEGATIVE: trained Gumbel bottleneck with usage-entropy penalty collapsed to one code at step 250 (fact_min_s300, accuracy 0.17) | A | post | negative | Levario Ramirez Part 13 learner report §8 (external) |
| 153 | Part 13 learner: NEGATIVE: slot-factorised learner recovered the 26 invariant classes on seen slot contents (ARI 1.0, 3 seeds) but was at chance on the 8 never-seen contents (0-2 of 8); bilinear unit action at D 2-16 alone did not help; D 2 did not learn F (0.73-0.74) | A | post | negative for unseen contents | Levario Ramirez Part 13 learner report §8 (external) |
| 154 | Part 13 learner: PARTIAL: self-consistency with self-derived classes plus bilinear unit action got 1-7 of 8 never-seen contents, best at D 8; errors explained by residual spread × ill-conditioned seen embeddings | A | post | partial | Levario Ramirez Part 13 learner report §8 (external) |
| 155 | Part 13 learner: POSITIVE: label-free substitution test (token swaps across all 234 contexts, merge at largest-gap threshold) on archive plain F nets recovers the 26 classes exactly over all 78 contents, including never-seen ones, on 11 of 11 converged 'neither' nets (s304, not converged, fails); cost 11.4 GFLOP, 0.2% of training | A | post | invariant classes are behaviourally present and readable without labels | Levario Ramirez Part 13 learner report §8 (external) |
| 156 | Part 13 learner: **Correction to the Part 12 II probe reading (not to any single row):** the 'faint' factors in plain F nets are fully present behaviourally; probe results understated them | A | post | Part 12 II probe-based reading superseded | Levario Ramirez Part 13 learner report §8 (external) |
| 157 | Part 13 learner: Theory: seen-content classes are identifiable from F labels given slot boundaries; never-seen contents are not identifiable in the worst case (two-world counterexample) | A | proof | analytical limit | Levario Ramirez Part 13 learner report §8 (external) |
| 158 | Five-design comparison sprint 2: Design 3 on the autonomously learned invariant code (Part 13 learner_sub_neither): held-out @2,048 0.80 vs 0.35 continual, 87 vs 729 GFLOP per task; unseen renderings 0.80 | A | registered (base delivered later) | **positive**: invariance discovered without supplied factors makes unfamiliar tasks cheap | Levario Ramirez five-design report §8 (external) |
| 159 | Five-design comparison sprint 2: Design 5 on the learned code: held-out @256 0.21 → 0.36 ± 0.08, 9.7 vs 6.3 tasks ≥ 0.9; no gain at 2,048; 2.2× design 3's cost; lookup joins are a hybrid symbolic step | A | registered | only autonomous accumulation observed; sample-limited regime only | Levario Ramirez five-design report §8 (external) |
| 160 | Five-design comparison sprint 2: NEGATIVE: design 4 on the learned code worse than design 3 (0.80 → 0.68) | A | registered | inexact intermediate codes hurt | Levario Ramirez five-design report §8 (external) |
| 161 | Five-design comparison sprint 2: Decisive criterion: reliable autonomous composition and lower cost than matched conventional learner met; sustained decline not met, and impossible on F13 (closed task world; proposition is not a new principle) | A | post | status of the Part 12 decisive criterion | Levario Ramirez five-design report §8 (external) |
| 162 | Five-design comparison review: **Correction to item 158:** design 3 on the learned invariant code: held-out @2,048 0.80 (unseen 0.80) at 87 GFLOP per task, vs slot-informed conventional 0.53 (unseen 0.23) at 724, tuned progressive 0.34 at 3,262 (+24,400 tuning), continual 0.35 at 729 | A | registered (base delivered later); review baselines post | **positive, constant advantage** (not a declining cost) | Levario Ramirez five-design report §8, post-review (external) |
| 163 | Five-design comparison review: **Correction to item 161:** decisive criterion **not met**: no sustained reduction in acquisition cost (impossible on F13, closed task world). Holding: autonomous invariant code, reliable composition through it, constant advantage over all conventional learners tested incl. slot-informed, small accumulation for design 5 at 256 examples; composition shown to generation 2 only | A | post | status of the Part 12 decisive criterion | Levario Ramirez five-design report §8, post-review (external) |
| 164 | Five-design comparison review: Review baselines: slot-informed conventional learners (scratch 0.35, F-pretrained fine-tune 0.53, frozen 0.31 at 2,048); tuned progressive network with plain column 0.34 | A | post | stronger comparators for items 158/162 | Levario Ramirez five-design report §8, post-review (external) |
| 170 | Part 14 refinement: internal reproduction (same team, not independent): reimplemented extraction with inferred unit groups exact incl. never-seen contents on 3/5 fresh converged p=13 nets, 1 content unclassified (none wrong) on 2/5; exact on 11/11 archive nets and 6/6 nets at p=11, p=17 | A | post | supports item 155; independent reproduction still needed | Part 14 refinement report §8 (external project files, part14-refine) |
| 171 | Part 14 refinement: NEGATIVE: composite p=12 exact on 1/4 converged nets; 3/4 silently merge c and c+6, as predicted by the smallest-prime-factor condition | A | post | extraction exactness depends on modulus | Part 14 refinement report §8 (external project files, part14-refine) |
| 172 | Part 14 refinement: NEGATIVE: M+AS nets do not extrapolate to never-seen renderings (0.04-0.06, 3 seeds) | A | post | never-seen recovery is task-dependent | Part 14 refinement report §8 (external project files, part14-refine) |
| 173 | Part 14 refinement: POSITIVE: meet of extracted classes over F, m+a and M+AS equals the exact joint congruence on all classified contents (3 seeds) | A | post | refinement by meet works on extracted classes | Part 14 refinement report §8 (external project files, part14-refine) |
| 174 | Part 14 refinement: NEGATIVE: refined meet used as the code drops later tasks 0.99 → 0.31-0.40 at 4,096 examples | A | post | finest partition is a poor interface | Part 14 refinement report §8 (external project files, part14-refine) |
| 175 | Part 14 refinement: POSITIVE: coarsest stored partition the new task respects restores 0.99 familiar and 0.95-1.00 never-seen on 4 later tasks (3 seeds) | A | post | partition selection, not refinement alone, carries reuse | Part 14 refinement report §8 (external project files, part14-refine) |
| 176 | Part 14 refinement: Method: K=20 sampled contexts exact on 4/4 nets at 1/6 of the cost | A | post | cheaper extraction | Part 14 refinement report §8 (external project files, part14-refine) |
| 177 | Expanding world: 28 tasks over 3 moduli: congruence learner solved 26.7/28 at 102k examples, 7.4 TFLOP; scratch 15 at 268k (capped), 11.3 TFLOP; extraction 1.1-1.2% of cost; purity 1.000 | A | registered | congruence-based development acquires more tasks at lower cost | Expanding-world report §8 (external project files, expanding-world) |
| 178 | Expanding world: NEGATIVE: vs capped cheapest conventional learner R_n < 1 (n ≥ 3) but flat ≈ 0.38 in examples, 0.62-0.70 in FLOPs after stage 2 | A | registered | decisive criterion (sustained fall) not met on this comparison | Expanding-world report §8 (external project files, expanding-world) |
| 179 | Expanding world: vs scratch with 8x cap R_n falls every stage after stage 3 (0.10 examples, 0.45 FLOPs at n = 28); matched new-rendering stages 0.11, 0.25, 0.08, 0.06; new-modulus stages hold 0.38-0.47 | A | registered | sustained fall only against weaker baseline and on new renderings | Expanding-world report §8 (external project files, expanding-world) |
| 180 | Expanding world: NEGATIVE: frozen library (6.0 solved, 52 TFLOP) and stitching (7.7) worse than scratch (15); non-invariant codes go off-distribution on new units | A | registered | library/stitching do not scale to an expanding world | Expanding-world report §8 (external project files, expanding-world) |
| 181 | Expanding world: All 18 non-joined composites explained: 15 by unclassified new contents (0/19 joined in that position), 3 by failed parents; information floor ≈ p labels per new unit vs 1k-16k paid | A | post | five whys on joins; large headroom in new-unit cost | Expanding-world report §8 (external project files, expanding-world) |
| 182 | Expanding world: Exact (conditional on coverage law): joinable-task ratio falls as U^-3 within a kind; new moduli give ratio ≈ 1; sustained fall requires renderings to outpace new kinds | A | proof | consistent with fixed-vocabulary refinement bound | Expanding-world report §8 (external project files, expanding-world) |
| 183 | Expanding world: Failed attempts kept: stage-1 cap bug, extraction from failed nets, double-counted cost, raw-module symbol errors fixed by re-keying, non-deterministic first run | A | post | superseded runs preserved | Expanding-world report §8 (external project files, expanding-world) |
| 184 | Expanding world, Addendum B: label-driven placement (registered as Addendum B before running): 145 placements over 3 seeds, all correct; examples 102k → 62k, FLOPs 7.4 → 5.8 TFLOP; 27.0/28 tasks solved | A | registered | placement of new contents removes most new-unit cost | Expanding-world report §9.4 (external project files, expanding-world) |
| 185 | Expanding world, Addendum B: with placement, R_n vs capped cheapest conventional learner after stages 1-7: 0.59, 0.26, 0.36, 0.21, 0.29, 0.26, 0.23; marginal ratio 0.08-0.19 on rendering/operation/depth stages, ≈ 0.5 on new-modulus stages; vs scratch at 131k R_n 0.06 at n = 28 | A | registered | lower R_n than item 178 (0.38) | Expanding-world report §9.4 (external project files, expanding-world) |
| 186 | Expanding world, Addendum B: NEGATIVE: even with placement R_n is not monotone; rises at each new modulus as item 182 predicts | A | registered | decisive criterion (sustained fall) still not met | Expanding-world report §9.4 (external project files, expanding-world) |
| 187 | Expanding world, Addendum B: NEGATIVE (root cause): depth-3 joins with parents at 0.95-0.97 reach only 0.93-0.94, the product of parent accuracies; B.l1 trained at 8,192 examples in every seed; proposed fix refinement on demand | A | post | error accumulation limits third-generation composition | Expanding-world report §9.4 (external project files, expanding-world) |
| 188 | Expanding world, Addendum B: Disclosure: pre-training respect check read up to 4,096 uncharged labels in all congruence runs; 0 conflicts, no decision changed | A | post | uncharged cost recorded | Expanding-world report §9.4 (external project files, expanding-world) |
| 189 | Expanding world, Addenda C-D: Disclosure, quantified: charging the free respect-check labels in full gives R_n 1.25 at stage 1 and 0.58 (main) or 0.46 (placement) at n = 28 vs capped scratch | A | post | quantifies item 188 | Expanding-world report §10.4 (external project files, expanding-world) |
| 190 | Expanding world, Addenda C-D: Paid-only respect check reproduces the placement run exactly, task by task; R_n 0.23 vs capped scratch and 0.06 vs scratch at 131k stand with honest accounting | A | registered | item 185 stands | Expanding-world report §10.4 (external project files, expanding-world) |
| 191 | Expanding world, Addenda C-D: NEGATIVE: refinement on demand triggered by join score (Addendum C) raises cost 62k → 77k examples; fires while joins are still coverage-limited | A | registered | fix proposed in item 187 fails | Expanding-world report §10.4 (external project files, expanding-world) |
| 192 | Expanding world, Addenda C-D: NEGATIVE: bound-triggered refinement (Addendum D) breaks even (62.5k ± 11.5k vs 62.3k); joins B.l1 in 2/3 seeds but parent labels cost about what they save | A | registered | error compounding real but not cheaply removable here | Expanding-world report §10.4 (external project files, expanding-world) |
| 193 | Expanding world, §11: Exact (Proposition 2): any learner guaranteeing 0.95 on all arity-a tasks of a new modulus q needs n ≥ ln(1 − C*)/ln(1 − q^-a) ≈ 2.9·q^a labels even with classes known (491 and 6,404 for q = 13); beating it needs a hypothesis class encoding modulus structure | A | proof | standard Bayes/minimax coverage argument on a new label alphabet; not a new principle | Expanding-world report §11.4 (external project files, expanding-world) |
| 194 | Expanding world, §11: IMPOSSIBILITY (this curriculum): at the floor the new-modulus marginal ratio is ≈ 0.25-0.27 vs capped scratch, above the 0.16-0.21 R_n already reached; R_n must rise at stage 5 for any learner without factor or modulus structure | A | proof | sustained fall unattainable on this curriculum without modulus structure | Expanding-world report §11.4 (external project files, expanding-world) |
| 195 | Expanding world, §11: NEGATIVE: second-order regularity 'units are bijective renderings' checked on the learner's own partitions gives no gain as a bottleneck network: 70.5k vs 62.3k examples, more first-task failures | A | registered | higher-order structure not exploited | Expanding-world report §11.4 (external project files, expanding-world) |
| 196 | Expanding world, §11: Remaining new-modulus excess over the floor is optimisation-limited: plain raw net solves B.mul_xyz at n = 4,096 (floor) with 6,000 steps vs 8,148 under registered schedule; applies to all learners, not cumulative | A | post | excess not attributable to the developmental mechanism | Expanding-world report §11.4 (external project files, expanding-world) |
| 197 | Expanding world, §11: **Correction to items 193 and 194:** the impossibility holds only for learners whose hypothesis class on a new kind is all functions of the class tuple (every learner in this study); it does not exclude a learner that learns operation structure on earlier kinds (e.g. a prior over operation tables from its own mod 7 and mod 11 tables, ≈ log_q(q!) ≈ 9 labels per Latin-square table vs 491). 'Any learner without factor or modulus structure' is withdrawn; item 193's last clause should read 'needs a restricted hypothesis class, supplied or learned from earlier kinds' | A | post | item 194 narrowed to the study's hypothesis classes; item 193 floor stands | Expanding-world report §11.4, EW-21 (external project files, expanding-world) |
| 198 | Expanding world, §12: matched larger step budget (clip(1.5n, 300, 6,000), ≈ 384 epochs, both learners): scratch 17/28 at 237k examples, 57.8 TFLOP; placement 27.0 at 50k, 18.7 TFLOP; R_n at n = 28 0.21 (examples), 0.32 (FLOPs) vs 0.23 and 0.51 under registered schedule; same sawtooth | A | registered | item 185 holds at matched larger budget | Expanding-world report §12.4 (external project files, expanding-world) |
| 199 | Expanding world, §12: NEGATIVE (adequacy): no step budget clearly adequate for scratch on composite tasks; A.k2 at cap reaches 0.95 at ≈ 6,000 to > 12,000 steps depending on initialisation, B.k2 still rising at 12,000 | A | post | R_n vs unbounded-compute scratch not established | Expanding-world report §12.4 (external project files, expanding-world) |
| 200 | Expanding world, §12: Disclosure: first network of each run initialised before seeding; continual, library, stitching and 131k-cap scratch not rerun at the larger budget | A | post | limits comparability of items 177-183 baselines at the new budget | Expanding-world report §12.4 (external project files, expanding-world) |
| 201 | Part 16 observation limits: Exact: counting floors ⌈log_q |H|⌉ at q = 13: binary operations 169, semigroups ≥ 43.8, Latin squares 59.6-72.3, groups 7.8, fields 8.8 | A | proof | standard counting (KRS 1976, van Lint-Wilson); not new | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 202 | Part 16 observation limits: Exact (Proposition 3, zero-semigroup construction): associativity alone leaves ≥ (q − 2)² chosen cells and ≥ 349 random labels for 0.95 at q = 13 (491 without it); exact minimax at q = 3, 4: 8/9, 12/16 | A | proof | associativity is a weak constraint; elementary corollary of 3-nilpotent constructions | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 203 | Part 16 observation limits: Exact (small q): chosen-cell minimax for groups of order 4-8 is 3, 3, 5, 5, 7; prime cyclic q − 2 for q = 5, 7 (conjecture for all primes) | A | proof | group constraint gives near-linear identification | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 204 | Part 16 observation limits: Measured: random cells to identify relabelled Z_13 under constraints: group 12.1 (arity 3: 9.8), associative 15.2, Latin 148; multiplication mod 13 (associative) 18.4; multiplication mod 12 (composite) 68 | A | post | consistent with Balister's (n/3) ln n estimate | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 205 | Part 16 observation limits: NEGATIVE for Latin-ness; **correction to item 197:** a Latin-square prior needs 148 random cells at q = 13; 'about q labels' holds for a group prior, not a Latin-square prior | A | post | item 197's Latin-square estimate withdrawn | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 206 | Part 16 observation limits: Measured: false structural constraints rejected after 3-21 random cells in every run; a learner choosing cells under a wrong theory can miss refuting cells | A | post | abandoning abstractions is cheap with random checks | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 207 | Part 16 observation limits: Exact (Proposition 4): 59 random hold-out labels certify 0.95 accuracy at confidence 0.95 for any target; a rejected abstraction costs no labels (fallback reuses them); with chosen cells pays only when n_id + 59 < q² | A | proof | standard hold-out (binomial) certificate; not new | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 208 | Part 16 observation limits: Measured: expanding-world network needs 200-400 labels (arity 2) and 800-3,200 (arity 3) for 0.95 on relabelled Z_13 at 6,000 steps; never generalises at arity 2 at the registered 1,500 steps; 30-300x the group-constraint information limit | A | post | gap is optimisation and inductive bias, not information | Part 16 §3 minimum-observations report §11 (external project files, part16-minobs) |
| 209 | Part 16 structure learner: POSITIVE (benchmark-exact): prior learned name-free from 2-6 earlier tables cuts exact identification of relabelled unfamiliar tables to 0.15 of tabular labels (7 domains × 5 seeds, 100% success); equals textbook axioms at 1/50 of the CPU; matched non-structural controls 0.42-0.99 | A | registered | structural transfer reduces label cost (cf. Baxter 2000; not a new principle) | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 210 | Part 16 structure learner: Separation: value transfer helps only on copies (0.20), useless on new structures (0.80-1.0); structural transfer within 1-3 labels on copies | A | post | structure, not values, carries transfer | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 211 | Part 16 structure learner: NEGATIVE (failure mode): version-space queries chosen under a borrowed theory do not test it; wrong ring theory survives on (Z5, +, min) in 4/5 seeds with 4 random checks | A | post | positive-test/sampling-bias failure (cf. Klayman-Ha 1987; Dasgupta 2011) | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 212 | Part 16 structure learner: Attribution: with one operation ≈ 2/3 of the label saving comes from the supplied sentence grammar inside the new domain, the learned prior gives the remaining ≈ 2x; with two operations the prior supplies nearly all | A | post | supplied hypothesis language is a major contributor; caveat on item 209 | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 213 | Part 16 structure learner: Trade-off: theory-level abandonment cheaper when a falsifier keeps little of a stored theory (Z7−, Latin square); sentence-level cheaper when it keeps most (S3) | A | post | no single abandonment rule dominates | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 214 | Part 16 structure learner: Scale/verification: 59 certified random checks cancel the label saving for tables ≤ 64 cells; identification grows slowly (10-13 labels for 36-121 cells); certification pays from n ≈ 9-11 | A | post | certified transfer pays only at larger tables | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 215 | Part 16 structure learner: Computational obstruction: above n ≈ 11 SAT uniqueness proof takes 40 s to > 10 min while ≈ 12 labels suffice information-wise | A | post | bottleneck at scale is computational, not informational | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 216 | Part 16 structure learner: Neural behaviour as source: exact discovery on exact network behaviour reproduces the prior; on nets trained on 90% of a table exact discovery collapses (1-7 of 38 laws); tolerant discovery restores one-operation transfer but floods ring priors with false near-laws | A | post | closest result to the open claim; fails under imperfect nets | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 217 | Part 16 structure learner: NEGATIVE: at equal budget (4 labels) targeted probes of borrowed sentences catch a wrong borrowed theory in 80-100% of two-operation falsifier runs vs 20% random, but final success does not improve (in-domain induction errors unchecked) | A | post | detecting wrong priors is not sufficient | Part 16 structure-learner report §9 (external project files, part16-structure) |
| 218 | Part 16 structure learner, sprint 2: Total cost: from scratch, learner acquiring its own earlier domains and storing theories of its own tables: cumulative 228 labels over 15 one-operation domains (language only 325, tabular 682) and 127 over 7 two-operation domains (295, 598); break-even immediate; with earlier tables read whole, break-even after ≈ 4 (six tables) or ≈ 1.5 (two tables) unfamiliar domains vs tabular | A | registered | total-cost advantage with all labels charged | Part 16 structure-learner report §10.4 (external project files, part16-structure) |
| 219 | Part 16 structure learner, sprint 2: Networks as source: classes extracted from expanding-world mod-7 nets at the 0.95 stopping rule exact; class-majority tables exact, so mined prior equals the true one; failed three-slot net still shows iterated-addition relation at 0.64 agreement | A | post | neural-behaviour source works on converged nets (extends item 216) | Part 16 structure-learner report §10.4 (external project files, part16-structure) |
| 220 | Part 16 structure learner, sprint 2: New modulus, binary tasks: with unknown unit renderings and random labels, mined prior identifies first binary mod-11 and mod-13 tasks exactly from 20-193 labels, below the item 193 floor (349, 491) as item 197 permits; no prior 472-1,129; placement learner 896-16,256 | A | registered | learned structural prior beats the unrestricted-class floor | Part 16 structure-learner report §10.4 (external project files, part16-structure) |
| 221 | Part 16 structure learner, sprint 2: NEGATIVE (R_n): spliced into §12 runs, prior lowers R_n after stage 2 (end 0.204 → 0.161) but the rise at both new moduli remains; blockers three-slot and two-operation tasks (B.mul_xyz, C.mulxz_y); 'iterated' hypothesis failed computationally (q^4 clauses per observation) | A | registered | sustained-fall criterion still not met | Part 16 structure-learner report §10.4 (external project files, part16-structure) |

## Ledger after Phase VIII

| claim | status |
|---|---|
| Phase VII hybrid results | **reproduced bitwise**; trainable count corrected to 152,860 |
| Hybrid advantage over parameter- and compute-matched baselines | observed [T]: 3/3 vs 1/3 competent; ~3–15× fewer training FLOPs to competence |
| The advantage comes from the canonical semantic variables (S3), not the compiled arithmetic | observed [T] (S ablation, 3 seeds) |
| Compiled correctness guaranteed for all trainable parameter values | **demonstrated [E, M]** with output ownership; fails without it (0.07) |
| Structural protection learns the new operation as well as K5 | **not supported** (1/3 vs 3/3 competent) |
| Retention of all earlier computations across stages | **demonstrated [E]** (bitwise) |
| Fast, compositional learning of combinations of compiled operators | observed [T] (registers visible) |
| Generalising an unknown (non-compositional) relationship | **not supported** (memorisation) |
| Extraction under the registered criterion | **not met**; post-hoc success labelled |
| Robust distributed routing at 1% multiplicative noise | **not met** (0.52) |
| Learning a related operation from 25% data | observed [T] with a protected register and read-restricted module (≤ 25%); protected transformers need ≥ 55% (K5s) or never qualify (P, B) |
| CSE / register allocation / shared operators / select compile exactly | **demonstrated [E]** (63 trees × 4 variants; loop n ≤ 6) |
