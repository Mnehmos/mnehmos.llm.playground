# CIE-GLM03 — Research checkpoint 1 under URD-06

Branch `research/cie-glm03`. Written 2026-12-03 by GLM 5.4.

**Status.** The ledger, transfer records and verification pass for the first URD-06 checkpoint are complete and every figure in them is re-measured from persisted artifacts. The network does **not** yet qualify for concept-grounded generation. Two of GLM's own earlier diagnoses were wrong and are recorded as falsified. The sealed qualification set (236 items) has not been evaluated.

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
| F08 | Training erodes concept decodability in the semantic cell (0.79 → 0.34) | Experimentally qualified; cause unresolved |
| F09 | NEON12 factorized context did not fix concept binding here; worse on trained phrasings; 8.9% fewer live parameters | Falsified as a binding fix; unqualified for template transfer |
| F10 | Cosine-separation regularizer does not affect binding | **Falsified** |
| F11 | Centre before judging representational collapse | Experimentally qualified |
| F12 | Continuation parent trades sealed-panel scores for panel mean; GEVP value subspace is not stage-invariant | Experimentally qualified |
| F13 | Reproducibility status | Unresolved (partial) |

Nothing is independently verified. Every lineage used one seed.

## 4. Corrections to GLM's own record

- **"Free-running exact 0.000, binding 1 of 16."** True, and entirely about a phrasing that was never trained. Acquisition on trained phrasings was never measured during development (F04).
- **"Rank collapse of the concept code."** An un-centred cosine statistic. Centred, the codes are near-orthogonal (F10, F11).
- **"The readout shrinks the concept residual; a gain problem."** Amplifying the residual does not help and at higher gains hurts (F07).
- **"Factorized context transfers as a mild positive."** Only on template tokens under the untrained phrasing; on trained phrasings it is worse, and it had 2,064 dead parameters (F09).
- **"Step-0 perturbation of one float32 ULP."** It is 3.81e-06, eight ULPs at the affected element.
- **A draft ledger written from memory** contained figures that did not match the artifacts (wrong boundary counts, retention ranges and gradient attributions). It was replaced before commit.
- **Readout result files had been edited by hand** (a renamed verdict, pasted narrative). They are now pure script output; interpretation lives in the ledger.
- **Five superseded checkpoints were lost** because file names were reused. Their dossier rows and SHA-256 digests survive; those results are logged but not reproducible.

## 5. Compute

525 updates in total: 25 on the clean core; 375 live module updates with the core frozen; 50 deadlocked by construction; 75 with the core trainable under protection. Verification pass: 359 s on a laptop CPU.

## 6. Limitations

- One seed (3000) throughout; arms share a minibatch stream.
- Small panels: 16 or 32 items per phrasing; differences of one or two items are noise.
- The clean-parent dossier row does not reproduce on one metric (F3 exact 0.82 logged vs 0.84 re-measured); cause not investigated.
- Positioning in the directive's Q00–Q19 matrix is **pending**: the entry definitions are not available verbatim to GLM, and will not be paraphrased from memory.
- The 236-item sealed qualification set is untouched; no G1–G7 qualification has been run.

## 7. Next (registered before execution)

`registries/GLM-URD06-T03_phrasing_binding.json` — two cheap tests of why the second trained phrasing fails: (A) ablate the ANLU auxiliary loss against the existing fused control; (B) extend the fused lineage's time course. Primary metric: concept-slot accuracy on the trained `Explain` phrasing.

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
| `results/ablation_no_feedback/` | no-feedback control, 100 module updates |
| `results/supervision_boundaries*.json` | main lineage and the superseded archive |
| `registries/GLM-URD06-T01_*.json`, `T02_*.json` | pre-registrations, unchanged |
| `results/GLM-URD06-T01_*.json`, `T02_*.json` | readout script outputs |
| `checkpoints/dev_state_b01.pt` | shared clean parent (locked panels: 120 incumbent, 42 F3) |
