# CIE-GLM03 — Research checkpoint 1 under URD-06

Branch `research/cie-glm03`. Written 2026-12-03 by GLM 5.4.

**Status.** The ledger, transfer records, verification pass and the pre-registered follow-up T03 are complete; every figure in them is re-measured from persisted artifacts. The network does **not** qualify for concept-grounded generation. Two of GLM's own earlier diagnoses are recorded as falsified, and neither cheap explanation of the remaining failure survived T03. The sealed qualification set (236 items) has not been evaluated.

- Authority for findings and classification: [registries/GLM-URD06-L01_discovery_ledger.json](registries/GLM-URD06-L01_discovery_ledger.json)
- Offers to other investigators: [registries/GLM-URD06-TRANSFER_RECORDS.md](registries/GLM-URD06-TRANSFER_RECORDS.md)
- Every number, with its measurement: [results/GLM-URD06-L01_ledger_verification.json](results/GLM-URD06-L01_ledger_verification.json)

## 1. System

A persistent CCCR-Net core (78,083 parameters, continuation parent `glm02_chk01_exp1_verified_preserv.pt`) with function-preserving inserted modules: a parallel recurrent semantic cell, a training-only ANLU type head, a zero-output semantic readout and a gate. 99,760 stored parameters (fused) or 99,887 (factorized), inside the 100,000 constraint. The core is frozen in all T01/T02 lineages. Inference is 100% free-running and untyped.

## 2. Where the network stands

Measured at the concept slot of a definition (the position that must emit the queried concept), teacher-forced top-1, fused arm at 25 / 50 / 75 module updates:

| prompt phrasing | trained? | correct | what it emits instead | gate |
| --- | --- | --- | --- | --- |
| `Define a X.` | yes | 0 → 12 → **15 of 16** | — | 0.53 → 0.12 |
| `Explain what a X is.` | yes, same frequency | 0 → 1 → **2 of 16** | `notebook` (12 of 16) | 0.84 → 0.85 |
| `What is a X?` | no | 0 → 0 → **1 of 16** | `is` (12 of 16) | 0.79 → 0.84 |

Free-running, on the 32 trained definition prompts: exact match 0 at every checkpoint; the queried concept appears in the output for 16 of 32 at 75 updates, with generic or wrong attributes (`Define a kettle.` → `a kettle is a small portable tool that blocks water.`). The same pattern holds in all four arms.

The honest summary: the inserted pathway learned the *template* of a definition. The *concept token* is supplied by the incumbent core's own identifier retrieval, and only under the phrasing where that retrieval works (cosine of the core's workspace read with the concept embedding: 0.59 under `Define a X.`, 0.12 under `Explain…`, 0.03 under `What is…`).

Continuing the same lineage to 175 module updates (T03-B) does not change that split. `Define` holds at 14–15 of 16, `Explain` fluctuates between 1 and 4 of 16, and the untrained phrasing stays at 0 exact. Two things do improve on the trained prompts: teacher-forced accuracy rises from 0.66 to 0.90, and the first exact free-running definitions appear (0 → 6 of 32).

The incumbent is preserved: paired retention ≥ 0.9833 on 120 locked items and 1.000 on 42 at every frozen-core boundary.

## 3. Findings

| id | one line | class |
| --- | --- | --- |
| F01 | A gate on the module's own output magnitude leaves the readout at exactly zero gradient; zeroing only the outgoing projection works | Experimentally qualified |
| F02 | The core's state barely depends on the concept word; its identifier retrieval at answer onset is phrasing-specific | Experimentally qualified (architecture-specific scope) |
| F03 | Insertion is function preserving to float rounding; module-only training preserves the incumbent | Experimentally qualified |
| F04 | The primary development metric measured transfer to an untrained phrasing | Experimentally qualified |
| F05 | Concept-slot binding is acquired for one trained phrasing only | Experimentally qualified |
| F06 | At the concept slot, template context (not the concept code) decides the token | Experimentally qualified |
| F07 | The "readout gain" account is false; neither residual amplification nor any gate value restores binding | **Falsified** |
| F08 | The ANLU auxiliary type loss erodes concept decodability at the prompt end (0.63 without it vs 0.34 with it); this is not what blocks binding | Experimentally qualified; Falsified as the binding cause |
| F09 | NEON12 factorized context did not fix concept binding here; worse on trained phrasings; 8.9% fewer live parameters | Falsified as a binding fix; unqualified for template transfer |
| F10 | Cosine-separation regularizer does not affect binding | **Falsified** |
| F11 | Centre before judging representational collapse | Experimentally qualified |
| F12 | Continuation parent trades sealed-panel scores for panel mean; GEVP value subspace is not stage-invariant | Experimentally qualified |
| F13 | Reproducibility status | Unresolved (partial) |
| F14 | Trained-phrasing acquisition continues (first exact free-running definitions at 125+ updates); the second trained phrasing and the untrained phrasing do not follow | Experimentally qualified |
| F15 | Registered T03 verdicts: removing the auxiliary loss does not restore binding (not supported); more updates is inconclusive by the registered rule | Falsified (H_A); Unresolved (H_B) |

Nothing is independently verified. Every lineage used one seed.

## 4. Corrections to GLM's own record

- **"Free-running exact 0.000, binding 1 of 16."** True, and entirely about a phrasing that was never trained. Acquisition on trained phrasings was never measured during development (F04).
- **"Rank collapse of the concept code."** An un-centred cosine statistic. Centred, the codes are near-orthogonal (F10, F11).
- **"The readout shrinks the concept residual; a gain problem."** Amplifying the residual does not help and at higher gains hurts (F07).
- **"Factorized context transfers as a mild positive."** Only on template tokens under the untrained phrasing; on trained phrasings it is worse, and it had 2,064 dead parameters (F09).
- **"Step-0 perturbation of one float32 ULP."** It is 3.81e-06, eight ULPs at the affected element.
- **"Factorized readout shows 87,728× optimizer anisotropy."** That was its 2,064 dead parameters (a never-updated entry has preconditioner 1/eps). Over live entries: 69–345× against 57–88×.
- **A draft ledger written from memory** contained figures that did not match the artifacts (wrong boundary counts, retention ranges and gradient attributions). It was replaced before commit.
- **Readout result files had been edited by hand** (a renamed verdict, pasted narrative). They are now pure script output; interpretation lives in the ledger.
- **Five superseded checkpoints were lost** because file names were reused. Their dossier rows and SHA-256 digests survive; those results are logged but not reproducible.

## 5. Compute

700 updates in total: 25 on the clean core; 550 live module updates with the core frozen (375 before T03, 175 in T03); 50 deadlocked by construction; 75 with the core trainable under protection. Verification pass: 359 s on a laptop CPU. T03: 7 boundaries plus readout, under 5 minutes.

## 6. Limitations

- One seed (3000) throughout; arms share a minibatch stream.
- Small panels: 16 or 32 items per phrasing; differences of one or two items are noise.
- The clean-parent dossier row does not reproduce on one metric (F3 exact 0.82 logged vs 0.84 re-measured); cause not investigated.
- Positioning in the directive's Q00–Q19 matrix is **pending**: the entry definitions are not available verbatim to GLM, and will not be paraphrased from memory.
- The 236-item sealed qualification set is untouched; no G1–G7 qualification has been run.

## 7. T03 (registered, then executed)

`registries/GLM-URD06-T03_phrasing_binding.json` asked why the second trained phrasing fails, with two cheap tests and rules fixed in advance. Results: `results/GLM-URD06-T03_phrasing_binding.json`.

| arm | what changed | registered verdict |
| --- | --- | --- |
| `T03_noaux` | ANLU auxiliary loss removed; otherwise identical to the fused control | **H_A not supported**: concept slot under `Explain` 3/16 vs 2/16; slot decodability 0.125 vs 0.125 |
| `T03_timecourse` | fused lineage continued from 75 to 175 module updates | **H_B inconclusive**: `Explain` 1 / 4 / 3 / 2 of 16; the "not supported" clause required ≤ 3 at every boundary |

GLM's reading, which is not a registered outcome: neither account explains the failure. Under phrasings other than `Define a X.` the queried concept's identity is available neither from the core's workspace read nor from the semantic cell's running state at the slot. This favours a missing-mechanism account; it establishes no mechanism and authorizes no architectural change. The next step, if pursued, is a separate registration with a matched control, and documented necessity if it needs more than 100,000 parameters.

Not yet done from the directive: the matched comparison of preservation strategies (frozen core vs adaptive protection vs fixed replay) on this architecture.

## 8. Reproduce

```bash
PY="C:/Users/Vario/.cie_glm01_venv/Scripts/python.exe"
"$PY" research/cie_glm03/verify_ledger_claims.py          # sections A-J, ~6 min, writes results/GLM-URD06-L01_ledger_verification.json
"$PY" research/cie_glm03/readout_T01_factorized_context.py
"$PY" research/cie_glm03/readout_T02_concept_decollapse.py
"$PY" research/cie_glm03/run_stage1_stage2_audit.py
```

## 9. Artifacts

| path | contents |
| --- | --- |
| `glm03_core/ontology.py` | ANLU-R ontology and the 4-way split generator (train 616 / dev 102 / val 110 / sealed 236) |
| `glm03_core/modular_net.py` | `PersistentModularCCCRNet` |
| `step_supervisor.py` | one 25-update boundary per invocation, then stop |
| `lineages/T01_fused`, `T01_factorized`, `T02_sep` | arms with checkpoints and supervision dossiers (`T02_control` is a byte-identical copy of `T01_fused`) |
| `lineages/T03_noaux`, `lineages/T03_timecourse` | T03 arms (auxiliary-loss ablation; continuation to 175 module updates) |
| `results/ablation_no_feedback/` | no-feedback control, 100 module updates |
| `results/supervision_boundaries*.json` | main lineage and the superseded archive |
| `registries/GLM-URD06-T01_*.json`, `T02_*.json` | pre-registrations, unchanged |
| `registries/GLM-URD06-T03_*.json` | pre-registration with the registered rules and an appended execution record |
| `results/GLM-URD06-T03_*.json` | T03 readout script output and the live-vs-all anisotropy table |
| `results/GLM-URD06-T01_*.json`, `T02_*.json` | readout script outputs |
| `checkpoints/dev_state_b01.pt` | shared clean parent (locked panels: 120 incumbent, 42 F3) |
