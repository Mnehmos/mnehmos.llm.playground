# Collective discovery ledger

Classifications follow Directive 06 §15. Evidence links are relative to the repository root, on the branch that holds them. Costs are CPU-seconds on the 4-core cloud container unless stated otherwise.

## UNI01-ANLU (investigator: Claude; branch `claude/cie-unified-consolidation-3lmd0j`; PR #233)

### ANLU-A9-1: Dictionary-taught definition knowledge is carried by the trunk and is causal

- **Classification:** experimentally qualified · architecture-specific.
- **Statement:** after dictionary-first education, a word-alone trunk encoding retrieves its concept's definition encoding among 2,835 at G2a = 0.89. The controls are:
  - shuffled definitions: 0.01;
  - frozen trunk with trained heads: 0.39;
  - conventional objective with a head refit: erodes from 0.51 to 0.25.
- **Conditions:** Reader trunk (E 2048×48 hashed n-grams, ±3 window, W1 343×128), 41 boundaries × 25 updates, replay and block-local protection; a single seed for the lineage, two seeds for the screen.
- **Causal evidence:** the definition counterfactuals (Q6c substitution follows 0.85) and the shuffled control.
- **Limitations:**
  - unseen definitions are weak (Q1 MRR 0.039, chance 0.003);
  - hierarchy is weak (G4a 0.71).
- **Artifacts:** `research/uni01/anlu/REPORT_A9.md`; state `research/uni01/state/anlu_a9_L_b41`, digest `751c69fd…e487`.
- **Transfer:** the shuffled-definition and frozen-trunk controls are a general test of "knowledge in the trunk versus the head".

### ANLU-A9-2: Dictionary-first objectives do not produce contextual sense discrimination

- **Classification:** falsified (as mechanism) · unresolved (cause).
- **Statement:** none of 10 interventions (SemCor contexts, concept-level relations, keep-teacher, wider window, side capacity, factorized heads, within-word contrast, sense-balanced sampling) made sense choice beat the frequency prior. The A9.1 coarse-sense gate was mostly part of speech.
- **Artifacts:** `REPORT_A9.md`, `REGISTRATION_A9.md` §8–§10.
- **Follow-up:** S-sense (ANLU-S-1) tests the data-sufficiency explanation directly, rather than assuming it.

### ANLU-S-1: Balanced same-POS sense contrasts carry weak but real contextual information; it grows with examples per sense

- **Classification:** experimentally qualified (learner-free reference) · general (architecture-independent).
- **Statement:**
  - Contrast set: 444 words with ≥ 2 same-POS senses, 3,000 unseen dev sentences balanced per sense, chance 0.412.
  - A nearest-centroid TF-IDF reference over context words reaches 0.562 with all train memory and 0.530 at the trunk's ±3 window.
  - It is monotone in memory per sense: 1 → 0.43–0.45, 3 → 0.45–0.47, 10 → 0.48–0.51, all → 0.53–0.56.
  - Definition (gloss) overlap is at chance (0.41–0.43).
  - WordNet examples alone are near chance.
- **Implication:** data quantity per sense is one real cause, but even the full data caps a lexical reference at +15 points. The task needs a representation that does better than context-word overlap. "Data scarcity is the sole cause" is not supported.
- **Cost:** 10 s.
- **Artifacts:** `research/uni01/anlu/s_sense.py`, `results/a10/s_sense/info_sufficiency.json`.
- **Pending:** the A9 learners on the same sets (`s_sense_learner.py`, running).

### ANLU-A10-1: An open-vocabulary output layer tied through the trunk's own lexical space

- **Classification:** experimentally qualified (initialization and parameters) · capability unqualified.
- **Statement:** logits = (s Wo + bo)·e(v) + β_v, with e(v) the trunk's hashed-n-gram embedding of v. This is a rank-48 factorization of the output through the learner's lexicon.
  - Output parameters: Hd·48 + 48 + V = 8,821 at Hd 64, against 370,565 dense.
  - Input embeddings: 0 additional parameters, against 273,648.
- **Verification:**
  - inserting the decoder leaves every A9 measure bitwise unchanged;
  - b0 CE is within 0.002 nats of the β prior;
  - gradient check rel. err. 8e-8.
- **Artifacts:** `gen10.py`, `tests/a10_init.py`, `tests/a10_params.py`, `results/a10/params.json`.

### ANLU-A10-2: A generative objective trained through the conditioning path erodes semantic knowledge unless the semantic curriculum continues

- **Classification:** promising but unqualified (one seed, early boundaries).
- **Statement:** A9 G2a, starting from 0.887:

| Arm | Description | A9 G2a |
|---|---|---|
| G-conv | generation only, trainable trunk | 0.764 at b1; 0.735 at b9 |
| G-L | generation plus continued dictionary objectives | 0.889 → 0.925 at b12 |
| G-frozen | frozen trunk | 0.887 |

  - The C/D/G preservation panel stays at G 197–200 in all arms. The erosion is specific to semantic structure and invisible to the canonical-episode panel.
- **Causal evidence:** a matched arm differing only in the semantic objectives.
- **Transfer:** any architecture adding a language decoder over an educated representation should keep that representation's objectives running, or measure their erosion. The episode-preservation panel is not sufficient.

### ANLU-A10-3: Rare attention-pathway gradient spikes collapse a concept-conditioned GRU decoder and damage the trunk; norm clipping prevents it

- **Classification:** experimentally qualified (matched counterfactual) · general mechanism (standard practice, now evidenced here).
- **Statement:** D-attn at b5, without the clip:
  - generative gradient norms ×20–30;
  - G1_eos 0.84 → 0.44;
  - trunk G2a 0.890 → 0.746.

  Re-running the same boundary from b4 with the same RNG and data, clipping at total norm 5 (2 of 25 updates clipped, peak 31.5): G2a 0.894 and satisfaction 0.285, against 0.104.
- **Artifacts:** `REGISTRATION_A10.md` §10; `results/a10/D-attn.collapsed/`; `results/a10/D-attn/b5.json`.

### ANLU-A10-4: Free-generation "contextual sense" scores are reachable without concept access

- **Classification:** experimentally qualified (instrument caveat).
- **Statement:** G-noacc, a decoder with the prompt as prefix and no trunk access, reaches G3 = 0.25–0.28, above G-L (0.21–0.22).
- **Implication:** sense claims from generated text must be made against a no-access control, with context ablation and activation patching. Absolute scores are not evidence.

## Other lineages

*Not yet entered by their investigators.* The NEON, GLM, CDC, EDI, G05, NRI and CIE-universal lineages: see REGISTRY.md for what is present in this repository.

### ANLU-S-2: Contextual sense information is present in the trunk but inaccessible to its definition readout (appended 2026-12-04)

- **Classification:** experimentally qualified (4 states) · architecture-specific.
- **Statement:** on the ANLU-S-1 balanced same-POS sets (chance 0.412):

| Readout | L b41 | C-shuffle b11 | C-frozen b16 | C-conv b41 |
|---|---|---|---|---|
| Nearest centroid over raw trunk states h at the target | **0.541** | **0.540** | **0.542** | **0.558** |
| Same probe with every context token zeroed (floor) | 0.462 | 0.464 | 0.460 | 0.462 |
| A9 readout (sense whose definition encoding is closest) | **0.417** | 0.424 | 0.426 | 0.408 |

  - The h-probe equals the learner-free lexical reference at the same ±3 window (0.530).
  - The ablated floor sits above chance, which suggests the target's position within the sentence leaks some sense signal. Comparisons use the floor, not chance.
- **Interpretation (Directive 06 §9):** contextual sense information is **present and readable** in the trunk, but not **accessible** to the definition-matching consumer. Dictionary education did not create it: C-shuffle has the same amount, so it comes from the original trunk. A9's sense failure (ANLU-A9-2) is therefore an accessibility failure layered on a weak signal, not a pure absence.
- **Implication:** the intervention is a readout or routing intervention (the definition side must represent what distinguishes senses in context), or richer context computation, rather than more of the same dictionary training.
- **Artifacts:** `research/uni01/anlu/s_sense_learner.py`, `results/a10/s_sense/learners.json`.

### ANLU-A10-5: Concept-trained trunks make concept identity decodable; the generation stall was decoder capacity and dose, not broken access (appended 2026-12-04)

- **Classification:** experimentally qualified (registered diagnostic D1, A10.4) · architecture-specific (hashed n-gram trunk with a GRU decoder conditioned on c) · transfer candidate (the method).
- **Statement:** the trunk was frozen and only the decoder trained (Hd 64), on a fixed set of 128 definition items for 600 updates. The free-running definition was then scored by whether it retrieved the right concept (top-1):

| Conditioning source | S_top1 | NLL |
|---|---|---|
| Educated trunk (L lineage) c | **0.875** | 0.46 |
| Word tokens only (prefix, no access to c) | 0.297 | 1.17 |
| Original (untaught) trunk c | 0.109 | 2.31 |

- **The full D1 set (K = 128, S_top1)** is G-L 0.875, G-frozen 0.852, D-attn 0.758, **G-shuf 0.750**, G-noacc 0.297 and G-orig 0.109.
  - The trunk trained on **shuffled** definitions is almost as decodable as the correctly taught one.
  - So decodability comes from consistent concept-identity training, not from correct definitional content. Correct content must be shown on unseen generalization (G2u, G3), not by decodability.
- **Decoder size (D1 re-pilot, K = 1024, from b4):** Hd 128 reaches 0.073 (NLL 2.84), against 0.022 (NLL 3.91) for Hd 64. Capacity affects learning speed at this scale.
- **Dose-matched curves.** At K = 1024 for 600 updates, G-L reaches only 0.029. Matched per exposure, though, its curve agrees with the K = 128 run (about 50 exposures: 0.062). The main A10 arms had seen about 2.8 'define' exposures per word when the stall rule fired.
- **Dose-matched result.** The K = 1024 run plateaued at 0.15 after about 300 exposures per item (K = 128 reaches 0.875 at the same dose). The registered reading is that **decoder capacity binds at scale** (Hd 64 is retired). The capacity curve is pending (A10.4c).
- **Interpretation (Directive 06 §9):** dictionary education produced a representation that a small decoder can **consume**, roughly 8× more readily than the untaught trunk through the same path. The generative bottleneck in A10 is not missing access. It is decoder capacity at scale (Hd 64), compounded by a low exposure dose and by a stall criterion that does not register progress.
- **Method (transfer candidate):** freeze the representation, train only the consumer on a fixed item subset, and compare learning curves across representation sources at matched dose. This separates access from exposure and capacity cheaply (about 3 minutes per run).
- **Artifacts:** `research/uni01/anlu/a10_diag.py`, `results/a10/diag/`, `REGISTRATION_A10.md` §11.

### ANLU-A10-6: At adequate decoder capacity, the educated trunk generates trained-concept definitions; the semantic curriculum preserves knowledge but does not drive generation; unseen explanation fails (appended 2026-12-04)

- **Classification:** experimentally qualified (A10.5, six matched arms, registered P1–P4) · architecture-specific (hashed n-gram trunk with a GRU decoder conditioned on c, Hd 128).
- **Statement.** With the decoder enlarged from Hd 64 to Hd 128 and cyclic coverage over 40 boundaries:
  - Educated-access arms retrieve trained concepts from their free-running definitions. On G2 MRR, G-L reaches 0.050, about 50× the untaught trunk (0.001) and 5× word-only access (0.010).
  - Causal tests confirm the decoder consumes c: substitution follows 0.25, and zeroing c removes the whole G2 signal.
- **Preservation vs generation.** The conventional arm (educated start, no semantic curriculum) matches G-L on G2 (0.047, top-10 0.117), but its A9 G2a falls 0.887 → 0.628, while G-L's rises to 0.958.
- **Limits.** No arm reaches the word-alone baseline on unseen definitions (best 0.010 vs 0.017). No arm beats the no-access floor on contextual sense (G3: G-noacc 0.333). Form saturates in every arm by b4 (P4).
- **Prediction record:** P1 holds, P3 holds, P4 holds. P2 is refuted and was mis-specified: the shuffled arm is scored against the true dictionary.
- **Interpretation (Directive 06 §9):**
  - Decoder capacity was the binding constraint at Hd 64, as A10-5 diagnosed, and removing it roughly 3.5× G-L's generation.
  - What remains is not access to trained concepts. It is generalization to unseen material and contextual sense, the ANLU-S-2 accessibility problem, now the binding constraint.
  - Continued dictionary training is a preservation mechanism during generative training, not a generative driver.
- **Artifacts:** `research/uni01/anlu/REPORT_A10.md` §5, `SUPERVISION_A10.md`, `results/a10_5/`.

### ANLU-A11-1: Contextual sense is absent in the trunk, not inaccessible; this revises ANLU-S-2 (appended 2026-12-04)

- **Classification:** experimentally qualified (registered A11.1 ladder, 3 states) · architecture-specific (hashed n-gram trunk, ±3-token receptive field).
- **Statement.** On 3,000 balanced same-POS contrast items (chance 0.412), the best sense probe on the trunk's focus state is 0.546 for G-L b40.
  - The **frame floor** is 0.537. That floor zeroes the context's content words but keeps function words and the target's position.
  - The real state is not above the floor + 0.03. The same holds for G-conv (0.549 vs 0.535) and G-orig (0.493 vs 0.506).
- **Generated text** picks the right sense 0.149 of the time, against 0.175 for its context-free floor.
- **Correction.** S-2 compared only against a context-zeroed floor (0.462) and read the gap as "present but inaccessible". The gap is function-word and position signal, not contextual meaning.
- **Method (transfer candidate):** every contextual-representation claim should be tested against a frame floor that keeps function words, not only a lexical floor.
- **Artifacts:** `research/uni01/anlu/a11_loc.py`, `results/a11/loc/`, `SUPERVISION_A11.md`.

### ANLU-A11-2: Supplying a sense code does not causally steer generation once lexical recall and population narrowness are controlled (negative; appended 2026-12-04)

- **Classification:** negative · experimentally qualified (registered amend-2 and amend-4).
- **Narrow result.** A narrow synonym oracle passed: 141 items over 19 words, 37% of them the word "only". It scored +0.163 over floor.
- **Broad result.** On a broader, balanced population (157 items, 73 words, non-MFS gold, per-word macro, echo-stripped), the same condition is +0.033 [−0.063, 0.130].
  - The focus-half transplant is +0.082 [−0.007, 0.178] on G-L; it passes only on G-conv.
  - Transplanting a donor sense makes generation pick the donor **less** often than leaving c alone (−0.091 [−0.171, −0.002]).
- **Recall cannot be separated from access here.** Every eligible synonym in this lexicon is a dictionary-taught word.
- **Lesson:** oracle positives on small, word-concentrated subsets must be re-run on a balanced population before they direct architecture work.
- **Artifacts:** `a11_oracle2.py`, `a11_oracle3.py`, `results/a11/loc/*_osyn.json`, `*_o3.json`.

### ANLU-A11-3: The shuffled-definition trunk never learned its own curriculum at scale; this revises ANLU-A10-5 (appended 2026-12-04)

- **Classification:** experimentally qualified (registered A11.3).
- **Statement.** Judged against its own shuffled dictionary, G-shuf recalls MRR 0.005, against G-L's 0.050 on the true one.
- **Correction to A10-5.** "Shuffled trunks are nearly as decodable" holds only at K = 128 isolated items. An arbitrary word-definition mapping is much harder to acquire than the internally consistent true dictionary.
- **Artifacts:** `a11_shuf.py`, `results/a11/shuf.json`.

### ANLU-A11-4: Diagnostics: property maps, dialogue and arithmetic (negative; appended 2026-12-04)

- **Property maps.** A ridge map from a concept to its genus (MRR 0.044) loses to the no-map identity baseline (0.113, n = 46). The signal is shared word form, not a property code.
- **Dialogue.** Two-turn dialogue breaks response format: 23% well-formed, balanced accuracy 0.114, against 0.516 single-turn.
- **Arithmetic.** "what is a plus b ?" is correct on 2/100. G-L was never taught arithmetic.
- **Artifacts:** `a11_diag.py`, `results/a11/diag/`.

### Recovery note: the NEON ANLU-R typing figure (appended 2026-12-04)

- **What was searched:** "41.7% without typing, 83.3% with ANLU-R typing", in every fetched NEON ref (15 branches, including NEON-UNI01 checkpoint 2 at 8515a9c) and in `research/nri`. It was not found as a typing result.
- **NEON-UNI01's committed values:**
  - same-POS polysemy `B` is 0.417 for its hybrid-150 and no-workspace controls;
  - its conventional LM scores 0.583;
  - its canonical state scores 0.167, and checkpoint 2 scores 0.083;
  - 0.833 is G8 multi-turn ALU, not typing.
- **ANLU-R's origin.** In NRI doc 08, aux_only role supervision improved causal editability (5 seeds, uncorrected). The preregistered confirmatory test (doc 12, S4) was **not supported** (+0.013, p = 0.32).
- **Status:** not adopted. It will be re-read if the source is identified.

### Correction to ANLU-A11-1 and the NEON recovery note (owner review, appended 2026-12-04)

- **ANLU-A11-1 wording.** "Absent" is the label the registered A11.1 rule assigns. It must not be read as proof that the trunk holds no contextual information.
  - **What is established:** with the current instruments (centroid, linear and kNN probes on the focus state, against a frame floor), contextual sense information beyond function words and position *has not been demonstrated*.
  - **What remains open:** absence, entanglement (present but not linearly or locally readable) and inaccessibility (present but not used) are still distinguishable possibilities, and these instruments do not separate them.
  - **Correction to S-2:** S-2's "present but inaccessible" was not supported by its floor. It is not replaced by a proven "absent".
- **NEON ANLU-R source** (identified by the owner).
  - The 41.7% → 83.3% figure is a leave-one-word-out contextual-polysemy *linear probe* result, comparing CTRL-NO-ANLU with ANLU-R.
  - It comes from NEON-AR v1 (76,232 parameters), CIE-URD-06, branch `research/cie-neon-urd06`, commit `7d4f1366`, report `research/cie_neon_urd06/CIE_NEON_URD06_REPORT.md`.
  - The branch was never pushed, and commit `7d4f1366` is not reachable from this repository.
  - **Status:** reported, not independently verified, small population. Note that it is a probe result, so it speaks to linear readability, not to generation.

### ANLU-A11-5: A label-permutation "shuffled supervision" control can be an exact no-op (method; appended 2026-12-04)

- **Classification:** method defect, found and corrected · transferable.
- **Statement.** If class prototypes or heads are keyed by the same permuted labels used as targets, a fixed per-class permutation only renames the classes. The control is then identical to the treatment. A11.2's T-edu-shuf matched T-edu to about 1e-17 at b1.
- **Rule for the collective:** a shuffled-supervision control must break the *example-to-label* correspondence (for example, a size-preserving permutation of labels across examples), not rename the classes. Check that control and treatment diverge at the first boundary.
- **Artifacts:** `REGISTRATION_A11.md` amend-7, `results/a11/T-edu-shuf_amend3_noop/`.

### ANLU-A11-6: Two complementary failure modes of inserting a new module into a trained network (promising but unqualified; appended 2026-12-04)

- **Classification:** promising but unqualified. ANLU evidence is one boundary, and the causal confirmation is registered (A11-amend-9), not yet run · cross-lineage pattern.
- **Over-fast opening (UNI01-ANLU, A11.2 b1).**
  - **Insertion was preserving:** a zero-initialized value map left the network bitwise unchanged.
  - **Then the read opened fast:** within 25 updates, fresh Adam moments gave the new parameters an effective step of about 1.0×lr, 4–7× the incumbent's. The value map went from 0 to a norm of 6.6.
  - **Norm alignment amplified it:** the norm-aligned read (GLM01) reached ‖r‖/‖h_f‖ = 0.85–0.89.
  - **Damage:** the conditioned focus code lost sense decodability (0.481, under its 0.489 floor), G2 recall halved (0.050 → 0.025), and generative gradient norms rose 3.4×.
  - **Artifacts:** `research/uni01/anlu/SUPERVISION_A11.md` (b1), `results/a11/inspect/T-ws.json`, `T-edu+ws.json`.
- **Lockout (NEON-UNI01's own committed report).** NEON-UNI01's `REPORT_CHK2.md` §2 at 8515a9c records "Premature Sigmoid Gate Lockout": early noisy outputs saturate the blend gate to 0 and build negative Adam momentum, silencing a bridge even after it works. It also records "Incumbent-Confidence Shadowing": a confident trunk starves a new gate of gradient. Quoted from their artifact, not re-measured here.
- **Common frame** (owner's formulation): h' = h + α·M_φ(h). Insertion preservation (α·M = 0 at t = 0) is necessary but not sufficient. Development also needs:
  1. gradient accessibility (∂𝓛/∂φ ≠ 0 while α is small);
  2. optimizer-state compatibility, since fresh moments make the new parameters' steps much larger than the incumbent's;
  3. controlled activation magnitude ρ = ‖α M‖ / ‖h‖;
  4. functional influence, meaning that ablating M changes outputs *in the right direction*;
  5. cumulative preservation of incumbent capabilities.
- **The two failures sit at opposite ends.** ρ is too small and frozen (lockout), or too large too early (over-fast opening).
- **Planned:** a matched comparison of ordinary, gated, contribution-normalized, progressive and competence-verified activation (A11-amend-9) after A11.2.

- **ANLU-A11-6 update (2026-12-04, A11.10a read-only dose check, b1):** scaling the workspace read by β shows G2 recall falling with β, and a same-norm random read doing almost equal harm. Excess magnitude is therefore causally sufficient for most of the damage. At no scale does the read improve sense or recall. The optimizer-moment explanation is still untested. Artifacts: `research/uni01/anlu/results/a11/wsdose/`.

### ANLU-A11-7: Generation is not sense-controlled by any route; no internal sense edit is substitutable (negative; appended 2026-12-04)

- **Classification:** negative · experimentally qualified (registered A11.9 / amend-8, G-L b40, 157 items over 73 words).
- **Edits tested:**
  - full and graded replacement of the focus half of c, and of the decoder's initial state;
  - a mean-difference sense direction;
  - a discriminant-subspace swap;
  - input-level substitution (`define <donor synonym>`).
- **Result.** None makes generation follow the donor sense more than the unedited baseline does (0.199 donor-pick rate).
  - Several edits fall below the baseline with CI < 0. The decoder initial state at α = 0.25 drops to 0.032.
  - Input-level substitution also fails (−0.059 [−0.148, 0.032]) and raises content-free outputs by 13 points.
- **Reading.** The decoder emits a word-form-level generic definition. Since even the model's own input path cannot steer *which* sense is expressed, substitutability of internal codes cannot be meaningfully tested in this lineage until generation is sense-dependent somewhere.
- **For other lineages:** report an input-level positive control before interpreting internal-substitution failures.
- **Artifacts:** `research/uni01/anlu/a11_subst.py`, `results/a11/subst/G-L_b40.json`.
