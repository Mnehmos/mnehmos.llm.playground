# UNI01-ANLU Amendment 11: semantic computational accessibility and generative integration

**Registered 2026-12-04, before any A11 measurement is taken.** Owner directive: "CIE — Semantic Computational Accessibility and Generative Integration".
- A10.5 is accepted as a completed checkpoint (REPORT_A10.md §5; ledger ANLU-A10-6).
- **Lineage:** this amendment continues the **G-L** lineage, from G-L b40 at Hd 128.
- **Preserved states:** every qualified canonical state is preserved and read only (q1_b100, the A9 states, all A10/A10.5 boundary states). New states are written only under `.tmp/a11/`.
- **Changes:** made as dated sub-amendments (§A11.x-amend), never as edits.
- **Sealed splits:** never generated or read.

## 1. Central problem

The problem is the functional integration of conceptual knowledge, native computation and autoregressive generation. Three findings set it up:
- **ANLU-A10-6:** trained concepts can be generated, while unseen definitions and contextual sense fail.
- **ANLU-S-2:** sense information is present in trunk states but unused by the definition readout.
- **ANLU-A10-4:** G3 is reachable without trunk access.

## 2. Studies, in execution order

| Study | Directive requirements | Status at registration |
|---|---|---|
| A11.1 Localization ladder with oracle and causal-transfer controls | 1, 2, 3, 7 | executes first |
| A11.2 Directed sense transport into the decoder | 4, 5, 7, 9 | design fixed by A11.1's verdict (§4) |
| A11.3 Corrected shuffled-definition protocol | 11 | executes on the existing G-shuf state |
| A11.4 Matched curricula: concentrated / mixed / dependency-aware | 8, 9 | registered; executes after A11.2 |
| A11.5 Early protection of emerging relationships | 10 | registered; executes with A11.4 |
| A11.6 Property-and-relation concept representation | 6 | registered diagnostic (§8) |
| A11.7 Elementary dialogue and native computation as diagnostics | 12 | registered (§9); not deferred behind A11.1 |
| Collective recovery | 13 | §10, recorded before execution |

Every training run uses:
- supervision every 25 updates, with sample reading;
- transactional checkpoints at every boundary, written to new paths only;
- the norm clip at 5 (ANLU-A10-3) and the rollback rule from A10.3;
- matched controls with equal updates, items and parameters, varied in one factor only;
- the causal tests of §5.

## 3. A11.1: where is contextual sense lost?

**State under test:** G-L b40.
- **Controls:** G-orig b40 (untaught trunk, same decoder recipe) and G-conv b40 (eroded semantics).
- **Reference:** G-noacc b40, generated-text level only.

**Contrast set (requirement 2).** The ANLU-S-1 balanced same-POS sets (444 words with ≥ 2 same-POS senses, unseen dev sentences, equal test items per sense).
- **Lexical identity:** the word is the same within a set by construction.
- **Frequency:** test counts are equal per sense, so a most-frequent-sense guess scores chance (0.412).
- **Grammar:** the same POS by construction.

Every number is reported against the shortcut floors, measured with the same readout on the same items:
- **F-lex:** every context token zeroed, so only the target's identity and position remain (the S-2 floor).
- **F-frame:** context content words zeroed, keeping function words and punctuation. This measures grammatical-frame shortcuts. The stop-word list is fixed here: NLTK English stop words plus punctuation.
- **F-ref:** the learner-free TF-IDF reference at ±3 (0.530, ANLU-S-1).

The binding floor is **F = max(F-lex, F-frame)**.

**Ladder of read points** (representation probes use memory = train sentences per sense; tests are the dev sentences):

| Read point | Object |
|---|---|
| R1 | trunk state at the target, h_f |
| R2 | prompt-mean trunk state, mean M |
| R3 | conditioning vector c = [mean M; h_f] |
| R4 | decoder initial state s0 = tanh(c Wc0 + b0) |
| R5 | decoder state after the first generated token, s1 |
| R6 | generated text: the contrast sense whose definition is most TF-IDF-similar to the free-running output (the G3 pick restricted to the set's senses; no content counts as a miss) |

- **Prompts for R2–R6:** the trained contextual-definition prompt `define <w> in : <sentence>`, with focus at the target.
- **R1 prompt:** the sentence alone, as in S-2. R1 is also reported under the define prompt.
- **Probes at R1–R5:**
  - **centroid:** nearest centroid, cosine, unit-normalized (as S-2);
  - **lin:** a linear logistic probe trained on the memory states (one-vs-rest per set; L2 = 1.0; at most 200 L-BFGS iterations);
  - **knn:** k = 5 cosine nearest neighbours, as the nonlinear probe.

**Registered verdict rule.** Here a = accuracy and F = the binding floor at that read point. "Above floor" means ≥ F + 0.03, a margin set above the ±0.015 standard error at n ≈ 3,000.
- **Absent:** R1 is not above floor under any probe.
- **Entangled:** knn at R1 exceeds lin at R1 by ≥ 0.03, and centroid at R1 is not above floor.
- **Inaccessible (lost in transport):** R1 is above floor, but R4 is not above floor under the best probe, or R4's best probe is < R1's best − 0.03.
- **Incompatible (downstream consumer):** R4 or R5 is above floor, but R6 is not above the F-lex generated-text floor. That floor is the same prompt with the sentence's context tokens zeroed in the trunk.
- **Expressed:** R6 is above floor. In that case sense is reaching the text, and the A10 G3 failure is a calibration or MFS-bias issue.
- More than one verdict can hold. Each is recorded.

**Oracle controls (requirement 3).** These separate upstream from downstream failure. The focus half of c, and the focus row of M, are replaced by:
- **O-cent:** the gold sense's centroid of G-L's own R1 states over its training sentences, rescaled to the norm of the replaced state;
- **O-ex:** the focus state of one random training sentence of the gold sense, under the define prompt.
- **Readings:**
  - oracle R6 ≫ actual R6, with oracle R6 above floor: the decoder can express sense when given a sense-specific state, so the failure is **upstream**.
  - oracle R6 not above floor: the decoder cannot consume the sense distinction, so the failure is **downstream**.

**Causal semantic transfer (requirement 7).** For each test item, the oracle state is set to a *different* sense of the same word (the donor).
- **changed:** the output differs.
- **follows:** the R6 pick equals the donor sense.
- **follows_meaningful:** follows, and the TF-IDF similarity to the donor definition rises by ≥ 0.05 over the unpatched output.
- The registered success statistic is follows_meaningful. "Changed" alone is never reported as transfer.
- **Controls:** O-real, a real state from the same sense (should keep the pick), and O-rand, the centroid of a random unrelated concept of the same POS (should not follow either sense).

**Cost bound:** inference only; under 30 minutes per state.

## 4. A11.2: directed sense transport (design fixed by the A11.1 verdict)

All arms continue G-L b40 for ≤ 20 boundaries of 25 updates, with the A10.5 objective mix and coverage. They add contextual-definition items `define w in : sentence` from the train contexts, at a fixed 25% share in every arm.

| Verdict | Intervention arm | Matched controls |
|---|---|---|
| Inaccessible | **T-ws:** a focus-queried associative read over the prompt's trunk states, a = softmax((h_f Wq)·(M Wk)ᵀ/√d), added as a third conditioning part r = a M Wv. It uses GLM01 norm-aligned readout: r is unit-normalized and scaled to ‖h_f‖. Wv is initialized at zero (function preserving at insertion, verified bitwise as in ANLU-A10-1). The query is directed by the focus state (NEON directed transport). | **T-ctl:** same items and updates, no new pathway. **T-shufctx:** T-ws trained with each item's sentence replaced by a random sentence containing the same word. |
| Absent or entangled | **T-edu:** a same-POS sense-contrast objective on the trunk (centroid-margin loss between senses of the same word, train sentences only), with continued A9 objectives. | T-ctl; T-edu with shuffled sense labels |
| Incompatible | **T-dec:** decoder-side training on contextual definitions with oracle-to-real annealing (oracle share 1 → 0 over 10 boundaries) | T-ctl; T-dec without oracle |

**Primary endpoint:** R6 on the A11.1 contrast set, above its floor, together with follows_meaningful.
- **Secondary endpoints:** G3_samepos_minor_acc against the G-noacc floor; G2, G2u and A9 G2a (preservation: G2a must not fall more than 0.02 below G-L b40's 0.958, else rollback per A10.3).
- **Success rule:** the intervention beats every control on the primary endpoint by ≥ 0.03, at the same or last boundary, and passes preservation.

## 5. Causal verification (all trained arms, every 4th boundary)

The A10 causal battery (substitution, focus patching, zero-c, focus ablation) is extended with the §3 sense-transfer test on 400 contrast items. Every arm is also measured with its new pathway ablated: zero Wv, or c restored to [mean M; h_f]. That shows whether any gain flows through the pathway.

## 6. A11.3: the corrected shuffled-definition protocol (requirement 11)

A10.5's P2 conflated recall with correctness (REPORT_A10 §5). The registered replacement scores the shuffled-curriculum state (G-shuf b20, and any future shuffled arm) on three separate measures:
1. **Assigned-association recall:** the G2 protocol, with the judge built on the *shuffled* dictionary the arm was taught. This asks whether it recalls what it was told.
2. **Correct semantic generalization:** G2u against the *true* dictionary, using only words whose shuffled assignment was never trained. This asks whether anything true survived.
3. **Unfamiliar composition:** G4 against the true heads.

G-L b40 is scored on the same three measures, with its own (true) dictionary for measure 1. The pre-stated expectation is that G-shuf's recall reaches at least the G-L G2 order of magnitude (≥ 0.02), while measures 2–3 sit at floor. A recall below 0.01 would mean the shuffled arm failed to learn even its own curriculum. That would change ANLU-A10-5's decodability reading at full scale.

## 7. A11.4 and A11.5: curricula and early protection (registered; execution after A11.2)

**Curricula (requirement 8).** Each arm starts from the same G-L state and gets the same items (multiset), updates and floating-point operations. Only the order and mixture differ.
- **CONC:** concentrated blocks (one task family per boundary, cycling).
- **MIX:** uniform mixing.
- **DEP:** dependency-aware: a family is introduced only after its prerequisites' dev metrics plateau. The dependencies are define → contextual define → relation → composition → dialogue.
- **Endpoints:** G2, G2u, R6, A9 G2a and the dialogue diagnostic of §9, at matched exposures.

**Early protection (requirement 10).** A protected arm adds PreservingAdamW-style displacement constraints (NEON-UNI01, CIE-FV02) on the parameters whose gradient alignment with an emerging capability is positive. The capability counts as emerging once its dev metric first rises ≥ 0.02 above its floor; protection applies from that boundary, not after qualification. Its control is the same arm without protection. The endpoint is the retention of that capability at the end against its peak.

## 8. A11.6: property-and-relation concept representation (requirement 6)

This is a diagnostic first, with no training. A linear map from the trunk's concept state for a concept (define prompt, focus) to its relational properties is fit on train concepts and evaluated on G2u (unseen-definition) concepts. The properties are its WordNet genus, its sister set and its lexicographer domain.
- **Reading:** if properties are decodable for unseen concepts above a shuffled-property control, the representation already carries reusable properties. Generation can then be conditioned on them, as a later amendment.
- **Otherwise:** concepts are stored as independent identities, which is consistent with G2u failing.

## 9. A11.7: elementary dialogue and native computation (requirement 12)

These are diagnostic instruments, measured on G-L and on any A11.2 winner. Nothing is trained on them in this amendment.
- **Two-turn dialogue:** turn 1 `define w`; turn 2 `is it a kind of <x> ?`. Turn 2's c is computed from the concatenated history. Endpoint: yes/no balanced accuracy against chance, against the single-turn G5 (0.50–0.54), and against a history-ablated control.
- **Native computation:** `what is a plus b ?` for single digits, generated free-running. G-L has never been taught arithmetic, so the pre-stated expectation is at floor. It sets the baseline that NEON-UNI01's compiled ALU result (G1 0.438) would be compared against if a transport bridge is adopted later.

## 10. Collective recovery (requirement 13), recorded before execution

Inspected read-only from the remote branches, without checking any out (2026-12-04):

| Lineage | Finding used here | Use |
|---|---|---|
| GLM01 (`research/cie-glm01`) | Readout-norm collapse (50×) drowned the workspace read; the zero-parameter repair was a norm-aligned readout. Asymmetric free-slot allocation. | T-ws normalizes its read to ‖h_f‖ |
| GLM03 (`research/cie-glm03`) F05–F07 | Concept-slot binding is acquired only under the trained phrasing; template context, not the concept code, decides the emitted token. The "readout gain" account was falsified. | Same pattern as A10 frame babble; supports measuring R4–R6 separately rather than tuning gain |
| GLM03 F01 | A gate on the module's own output magnitude yields zero gradient; zero only the outgoing projection | T-ws initializes Wv = 0, not a gate |
| NEON-UNI01 (`research/cie-neon-uni01`) | A directed transport bridge W_tr is causal (ablation 0.229 → 0.000). Same-POS polysemy contrast supervision. PreservingAdamW with transactional rollback held G0 under new training. | T-ws query direction; T-edu objective; A11.5 protection |
| EDI05–08 (`research/cie-edi08`) | Formal (Lean) ledger of transactional editing and preservation; no neural-language results | Background for checkpoint and rollback semantics only |

These are other investigators' claims. They are used as design priors, not as verified results. None has been re-run here.

## §A11.1-amend-1 (2026-12-04, before any A11.1 measurement)

Two tools named in §3 are not available in this environment, so they are replaced. Nothing about the measurements changes.
- **Logistic probe:** scikit-learn is not installed. The lin probe is a NumPy multinomial logistic regression per set: mean cross-entropy + (1/2n)‖W‖² (the sklearn C = 1 objective scaled by 1/n), 200 full-batch gradient steps at lr 0.5, on unit-normalized features.
- **Stop words:** NLTK's stop-word corpus is not installed. The F-frame stop list is the project's fixed `a10tasks.STOP` (41 function words) plus every token with no alphanumeric character.

## §A11.1-amend-2 (2026-12-04): a strong oracle, registered after the G-L ladder and before measuring it

**Why.** In G-L b40 the sense centroids of h_f differ only by the frame-level signal (R1 0.546 against the F-frame floor of 0.537). So O-cent is a weak oracle. Its failure (pick 0.190, against the floor + 0.03 = 0.205) cannot by itself separate "the decoder cannot consume a sense distinction" from "the oracle carried none".

**O-syn.** For a test item with gold sense s, the oracle is the full conditioning vector c of the prompt `define <v>`.
- v is a lemma of s, other than the polysemous word itself, whose most frequent sense is s (T.mfs[v] = s).
- This is the identity code the decoder was trained to express as s's definition.
- O-syn replaces the whole c, not only the focus half.
- **Donor (causal transfer):** the O-syn c of the donor sense, built the same way.
- **Subset:** items whose gold sense and donor sense both have such a v. The subset size is reported.
- **On the same subset:** the real R6 and the F-lex floor (generated text with the context zeroed), for comparison.

**Reading.**
- If O-syn pick_gold is above floor (≥ F-lex + 0.03), and O-syn donor follows_meaningful is ≥ 0.10 above the real-c rate of picking the donor, the decoder **can** consume a sense code. The failure is then upstream (absent, as A11.1 found), and A11.2 runs **T-edu** with T-ws.
- If not, the decoder cannot express sense distinctions even from codes it was trained on, and A11.2 runs **T-dec**.

## §A11.2-amend-3 (2026-12-04): A11.2 arms as executed, fixed before any training

**Verdict.** A11.1 on G-L b40, together with amend-2, gives:
- upstream **absent**: R1 is not above the F-frame floor;
- the decoder **can consume** a sense code: O-syn passes both thresholds.

The registered arm is therefore **T-edu** (with T-ws, per amend-2). One extra finding bears on the design: the trunk's receptive field is ±3 tokens (cfg K = 3), so content words further from the target are invisible to h_f. That is a mechanistic reason for T-ws, whose read spans the whole prompt.

**Arms** (all from G-L b40, `run_a11.py`; 20 boundaries of 25 updates; fixed length, no stall rule):

| Arm | Addition |
|---|---|
| T-ctl | none; the A10.5 G-L recipe with the contextual-definition share at 0.25 |
| T-edu | sense-contrast objective (below) |
| T-edu-shuf | T-edu with each word's sense labels permuted by a fixed derangement (seed 31338) |
| T-ws | workspace read (below) |
| T-edu+ws | both |

- **T-edu objective.** Groups are (word, POS) pairs with ≥ 2 senses having ≥ 3 *train* sentences each (s_sense.pool train; dev sentences never used).
  - 64 items per update: a uniform group, then a uniform sense, then a uniform example.
  - Prompt: `define w in : sentence`, focus on the target.
  - Loss: cross-entropy over the group's senses of cos(h_f, prototype)/0.1.
  - Prototypes: EMA 0.9 of unit h_f (no gradient), initialized from ≤ 20 train examples per sense.
  - Gradient: separately clipped at total norm 5.
- **T-ws.** r = s · (a M Wv), where a = softmax((M Wk)(h_f Wq)/√32) over the prompt and s = ‖h_f‖/‖a M‖. The scale s is detached; gradient check rel. err. 1.4e-7 (`tests/a11_ws_grad.py`). r is added to c's focus half.
  - Initialization: Wq, Wk ~ N(0, 1/128), Wv = 0.
  - 24,576 added parameters.
  - Insertion is asserted bitwise function preserving on 64 prompts.
  - Its gradient joins the generative group (clip 5).
- **Per-boundary measures:** the full A10 Qual (causal battery every 4th boundary), A9 qualification and the C/D/G panel. The A11 sense endpoint is R6 on all 3,000 contrast items, with its F-lex floor, plus R6 with the WS read ablated in ws arms.
- **Preservation:** an arm stops at the first boundary with A9 G2a < 0.938. Its result is its last passing boundary.
- **Final:** the full A11.1 ladder (`a11_loc.py`) and O-syn on each arm's final state.
- **Success rule (§4):**
  - The intervention's R6 beats T-ctl and its shuffled control by ≥ 0.03.
  - R6 is above its own F-lex floor + 0.03.
  - follows_meaningful on the final ladder exceeds T-ctl's.
  - For T-edu, the final ladder's R1 must also rise above the F-frame floor, which shows the upstream deficit is repaired.

## §A11-amend-4 (2026-12-04): a broad, balanced oracle that separates conceptual access from lexical recall

Registered after the owner's guidance, before any measurement with it. It changes no A11.2 arm.

**Why.** O-syn (amend-2) conditions on the whole c of `define v`, where v is a synonym whose most frequent sense is the gold sense. When v is a dictionary-taught word, that is recall of v's taught definition, not access to the concept. The subset was also narrow (19 words; "only" was 37% of items).

**Population.**
- **P-wide:** every lexicon word w with ≥ 2 same-POS senses (WordNet POS from the synset name; held-out-definition concepts excluded) such that ≥ 2 of those senses have a single-word or compound synonym v ≠ w whose most frequent sense is that sense.
- Items are (w, gold sense g). There is at most one item per (w, g), and at most 4 senses per word, chosen with seed 1108.
- Context is the define prompt alone, so no sentences are needed.
- **Primary scoring:** a macro average per word, restricted to items whose gold is **not** w's most frequent sense. On those items, w's default definition cannot score by itself. All-items scores are also reported.

**Conditions.** Each source's focus half replaces the focus half of c(`define w`), rescaled to its norm; the mean half stays w's own.

| Code | Focus-half source | Purpose |
|---|---|---|
| BASE | none (c of `define w`) | floor |
| SYN-full | the whole c of `define v` (as amend-2) | recall reference |
| SYN-focus | `define v` | concept code transplanted into w |
| HYP-focus | `define u`, u a lemma of a hypernym of g whose MFS is that hypernym | related concept, different identity |
| RAND-focus | `define z`, z a random same-POS taught word whose MFS is not a sense of w | specificity control |

**Lexical-shortcut controls.**
1. **Echo strip.** Before judging, remove every output token equal to w, to v, or to a part of v (split on `_`). The stripped score is primary. The echo rate (the output contains v) is reported.
2. **String-alone judge.** The rate at which the judge, given only v's tokens, already picks g. This is a property of the judge and the synonym, not of the model, so it bounds how much an echo can earn.
3. **Taught and untaught split.** v ∈ the dictionary define-words (`GenTasks.def_words`) versus v never taught. Untaught synonyms cannot be recalled, so they reach the gold sense only through what the trunk computes from v's form and the decoder's use of it.

**Causal transfer.**
- For each item, a donor sense d ≠ g of w (one that also has a synonym) is chosen with seed 1109.
- The donor's SYN-focus is transplanted into c(`define w`).
- follows_meaningful: the output picks d, and judge sim(output, d) − sim(BASE output, d) ≥ 0.05, on stripped tokens.

**Decision rule** (stripped, non-MFS gold, per-word macro; 95% CIs from 1,000 bootstrap resamples over words, seed 1110):
- **Conceptually accessible** if SYN-focus − BASE ≥ 0.05 and SYN-focus − RAND-focus ≥ 0.05, both with CI lower bound > 0, **and** the same holds on the untaught-synonym subset. If that subset has < 30 words, the result is reported as "taught only, untaught undetermined".
- **Lexical recall only** if SYN-full or taught SYN-focus passes but untaught SYN-focus does not (n ≥ 30 words).
- **Graded access** is reported if HYP-focus > RAND-focus with CI > 0: related concepts move generation toward g without being g.
- **Causal transfer passes** if donor follows_meaningful exceeds BASE's donor pick rate by ≥ 0.05 with CI > 0.

**States.** G-L b40, G-orig b40 and G-conv b40 now; each A11.2 arm's final state at completion. Script `a11_oracle3.py`; output `results/a11/loc/<label>_o3.json`.

## §A11-amend-5 (2026-12-04): per-boundary inspection protocol (owner request: every 25-update boundary)

This is read-only on the boundary pickles and never changes a run. Script `a11_inspect.py <arm>`; output `results/a11/inspect/<arm>.json`, plus a section in `SUPERVISION_A11.md` per boundary batch. For each available boundary bN it records:

- **Generated responses:** the 12 fixed probes (define, polysemous define-in-context, related word, kind-of, two-turn), read and noted by the supervisor.
- **Contextual representations:** on a fixed 600-item subsample of the S-1 dev contrast set (seed 1111), the centroid R1 probe real, F-lex and F-frame. The full ladder runs only at the end.
- **Workspace activity** (ws arms): mean attention entropy over the prompt (in nats, vs log length), ‖r‖/‖h_f‖ after Wv, ‖Wv‖_F, the share of attention mass on the target word, on content context words and on frame tokens, and the top-attended tokens for 6 probes.
- **Parameters and optimizer:** per parameter group (trunk, decoder G_*, WS_*), ‖θ_bN − θ_b(N−1)‖, ‖θ‖, the Adam first-moment norm (an EMA of gradients), the mean √v, and the mean effective step |m|/(√v + ε).
- **Causal relationships** (every 4th boundary): the run's own A10 causal battery, already in `results/a11/<arm>/bN.json`, is read and quoted.

It does not alter the success rule or stop rules in amend-3.

## §A11-amend-6 (2026-12-04): A11.8, the context-dependent identity battery (registered; runs after A11.2 completes)

The owner's formulation: z = f_θ(e_w, c). The same form in different contexts must get different codes, and different forms meaning the same thing must get approximately equal codes. This is checked through downstream computation and generated output. A11.8 runs it as one battery over five domains, each item a minimal pair or triple, with the same read points (R1 h_f, R3 c), the same floors (F-lex, F-frame) and the same causal test (transplant c and judge the generation).

| Domain | Differ (same form) | Equate (different form) | Generated check |
|---|---|---|---|
| D1 word sense | S-1 contrast pairs (same word, same POS, different sense) | gold-sense sentence vs. synonym-substituted sentence | sense pick (R6) |
| D2 unfamiliar entity binding | "a wug is a bird / a wug is a tool": the same novel token bound by a preceding definition | "a wug is a bird" vs. "a dax is a bird" | `is it a kind of x ?` answer and `define wug` genus |
| D3 variable binding | "let x = 3 / let x = 5 ; what is x plus 1 ?" | "let x = 3" vs. "let y = 3" | numeric answer |
| D4 conceptual substitution | "the dog barked" vs. "the cat barked" (anomaly) | "the dog barked" vs. "the hound barked" | genus / acceptability answer |
| D5 conversational reference | "it" after two different antecedents | "it" vs. a repeated noun | `is it a kind of x ?` across turns |

**Measures per domain.**
- (a) Identity geometry: cos(z₁, z₂) for differ pairs must be below equate pairs. Report the AUC, and also on the frame floor.
- (b) Causal: swapping z between the two members of a differ pair must flip the generated check toward the donor (follows_meaningful, judged).
- (c) Floors: a word-alone input, and an attended-but-scrambled context.

**Pre-stated expectation for the current architecture** (±3-token receptive field, no binding mechanism):
- D2, D3 and D5 at floor: the definition or binding is usually more than 3 tokens from the probe position.
- D1 and D4 near the frame floor.
- A result above floor in D2, D3 or D5 would falsify the receptive-field explanation and must be investigated before any claim.

**Gating.** No architectural expansion (e.g. trunk-level attention or a binding store) is authorized by this registration. A11.8 measures only. Any mechanism proposal goes to the owner with A11.2 and A11.8 results.

## §A11.2-amend-7 (2026-12-04): the T-edu-shuf control was a no-op; corrected and relaunched

**Defect.** Amend-3 permuted each word's sense labels with one fixed derangement. Prototypes were initialized and EMA-updated under the same permuted labels, so the permutation is a consistent renaming of classes. The objective is mathematically identical to T-edu, and with the same seeds the run is identical: at b1 every loss term and every sense endpoint agrees to about 1e-17.

**Correction.** Within each word group, the *examples* are reassigned to senses by one random permutation of the label vector (seed 31339). Class sizes are preserved, the objective's form is unchanged, and the correspondence between context and sense is destroyed.
- 0.606 of examples keep their true sense, against 0.605 expected by chance under a size-preserving permutation.
- `SenseEdu.label` is now the identity for both arms. The T-edu code path is unchanged.

**Execution.** The old arm was stopped after b1, and its outputs moved to `results/a11/T-edu-shuf_amend3_noop/` as evidence. The corrected arm restarts from G-L b40 at b0 with the same 20-boundary length, preservation stop and success rule. It runs about one boundary behind the other arms. The comparison is per boundary, so this does not affect it.

## §A11-amend-8 (2026-12-04): A11.9, computational substitutability (owner request; registered before measurement)

**Question.** Can a representation's sense component be changed while its other computational relationships are preserved, so that generation follows the new sense instead of breaking? Amend-4 found that a whole focus-half transplant *disrupts* generation: the donor is picked less often than with no edit, and no-content outputs rise. "Readable by a probe" is therefore not "substitutable". A11.9 measures where, and by how much, substitution is possible.

**Population.** The amend-4 P-wide items (157 items over 73 words, donor sense d ≠ g of the same word, seeds as amend-4), plus the S-1 contrast items for the in-context read.

**Edit families**, applied at two read points: the focus half of c (R3f) and the decoder initial state s0 (R4).

| Code | Edit |
|---|---|
| E1 | Full replacement with the donor's code (the amend-4 transplant) |
| E2 | Interpolation x + α(x_d − x), α ∈ {0.25, 0.5, 0.75, 1.0}: a dose-response curve |
| E3 | Mean-difference direction x + α(μ_d − μ_g), α ∈ {0.5, 1, 2}; μ = sense centroids of R1/R3 over the S-1 memory sentences |
| E4 | Subspace swap: project x onto the top-k (k ∈ {1, 4, 16}) discriminant directions among that word's senses (from memory sentences) and replace only that projection with the donor's |
| E0 | Input-level substitution: replace the target word in the prompt with d's synonym. The network computes the substitution itself; this is the reference for what a "natural" sense change does to output |

**Measures** (per edit and level, per-word macro, echo-stripped, as amend-4):
- **Follow:** follows_meaningful (picks d, and Δsim(d) ≥ 0.05 over the unedited output).
- **Break:** the change in no-content rate, and the change in well-formedness (EOS within 24 tokens, no token repeated more than 3 times).
- **Preserve:** the generated genus stays in g's POS (the first content token's most frequent sense POS), and judge similarity to unrelated concepts (RAND) does not rise.
- **Selectivity:** follow ÷ (break + 0.01).
- **Controls:** a random-direction edit of the same norm as each E2/E3/E4 edit (seed 1113).

**Decision.**
- A level/edit is **substitutable** if follow beats both the unedited state and the norm-matched random edit by ≥ 0.05 (95% bootstrap CI over words > 0), while the no-content rate rises ≤ 0.05.
- If none qualifies but E0 does, sense change is only computable through the model's own input path: **non-substitutable internal codes**.
- If E0 also fails, the generative path does not follow sense at all.
- **Subspace reading:** if E4 at small k qualifies where E1 fails, sense lives in a low-dimensional, swappable subspace entangled with other information in the full code.

**Links to the identity battery (amend-6).** The same E0–E4 protocol is the causal arm of A11.8's domains: binding (swap the bound value's component), variable binding and arithmetic (swap an operand's component), associative memory (swap the key's or the value's component), and conversational reference. A domain counts as computationally integrated only if substitution follows there.

**States and timing.**
- G-L b40 first: read-only, cheap, and it does not compete with A11.2 for long.
- Then each A11.2 arm's final state.
- No training and no architectural change.
- Script `a11_subst.py`; output `results/a11/subst/<label>.json`.

## §A11-amend-9 (2026-12-04): A11.10, developmentally controlled modular integration (owner request; registered before any measurement)

A11.2 continues unaltered. This adds:
- (a) a read-only causal check of the b1 explanation, run now on saved boundary states;
- (b) a matched comparison of insertion regimes, run only after A11.2 completes.

**Frame.** h' = h + α·M_φ(h). Six quantities are measured separately for every regime:
1. **Insertion preservation:** max |Δoutput| at t = 0.
2. **Gradient accessibility:** ‖∂𝓛/∂φ‖ and ‖∂𝓛/∂α‖ per boundary.
3. **Optimizer compatibility:** mean |m|/(√v + ε) of the module ÷ that of the incumbent.
4. **Activation magnitude:** ρ = ‖α M‖ / ‖h‖.
5. **Functional influence:** the change from ablating the module (α → 0) in R6, G2 MRR and the focus-half sense probe, signed so that positive means the module helps.
6. **Cumulative preservation:** G2a, G2 and G3 against the matched T-ctl boundary.

**(a) A11.10a, causal check of "the read is too large, too early"** (read-only; `a11_wsdose.py`). On T-ws and T-edu+ws at every available boundary:
- the read is scaled by β ∈ {0, 0.1, 0.25, 0.5, 1}, and also replaced by a norm-matched random vector (β = 1, seed 1114);
- measures: G2 MRR on 400 fixed G2 items (seed 1115), R6 on 600 fixed contrast items (seed 1116), and the focus-half sense probe on the amend-5 subsample.

**Predictions** (stated before measurement):
- **(P-mag)** If magnitude is the damage, G2 falls monotonically in β, and the random read does about as much damage as the real one.
- **(P-dir)** If the read's *direction* is also harmful, the real read damages more than the random one at β = 1.
- **(P-use)** If the read carries useful signal at small scale, some β ∈ (0, 1) beats β = 0 on R6 or the probe by ≥ 0.01.

The optimizer explanation is confirmed only by (b), regime R5, not by (a).

**(b) A11.10 regimes.** All start from G-L b40 with the same WS module, run 8 boundaries of 25 updates, and use the same data order and seeds as T-ws. Each arm runs alone, to avoid the contention measured in amend-10.

| Code | Regime |
|---|---|
| R1 ordinary | T-ws as registered (Wv = 0, norm-aligned, joint Adam) |
| R2 gated | r ← α·r with a learnable scalar α = 0 at insertion. Wv is initialized N(0, 1/128) so ∂𝓛/∂α ≠ 0 at t = 0. α has its own lr (0.1× base). |
| R3 contribution-normalized | as R1, but r is rescaled so ρ ≤ ρ_max = 0.1 (no gradient through the cap's scale) |
| R4 progressive | as R2 with α fixed on a linear ramp 0 → 1 over the 8 boundaries |
| R5 optimizer-isolated | as R1, with the module's lr warmed up linearly over its first 100 updates, and bias-corrected moments initialized from the incumbent's mean √v |
| R6 verified functional activation | as R2, but α is changed only at boundaries: × 2 (from 0.05) when ablating the module lowers R6 or G2 by ≥ 0.005 (the module helps), halved when ablation raises either by ≥ 0.005 (it hurts), otherwise held |
| R7 isolated development | the module is trained only through an auxiliary sense head on its own read (the T-edu objective on r, with r detached from c), while α = 0 in the forward path. At b4 it opens under R6's rule. |

**Success** (per regime, at b8):
- functional influence > 0 on R6 or G2, with CI over items > 0;
- cumulative preservation within 0.01 of T-ctl on G2 and G2a.

**Reading.**
- A regime that achieves positive influence without preservation loss is the collective candidate for "controlled neural maturation".
- If none does, the module carries no usable signal, and the problem is upstream (the read sees only a ±3-token trunk).

**Cost.** 7 regimes × 8 boundaries. This is not launched before the A11.2 arms finish and the profile (amend-10) is in hand.

## §A11-amend-10 (2026-12-04): compute profile and efficiency rules (owner request)

**Profile.**
- **What was measured:** one T-ctl boundary (b1 → b2) under cProfile, as a scratch copy `P-ctl` that touches no running arm. It took 515 s, against 800–950 s per boundary for the arms (5 concurrent processes, load average ≈ 21 on 4 cores).
- **Breakdown:** the profile table is in `results/a11/profile/T-ctl_b2_cprofile.txt` and summarized in `SUPERVISION_A11.md`.
- **Threading:** each process's OpenBLAS defaults to 4 threads. Under this load a representative GEMM workload ran 2.1 s with 1 thread against 4.1 s with 4. The **results are not bit-identical across thread counts.**

**Rules.**
1. **The running A11.2 arms are not changed.** Thread count, code paths and evaluation schedule stay as they are, since the fixes below change floating-point results or measurement conditions.
2. **New runs (A11.10, A11.4/5)** use `OPENBLAS_NUM_THREADS=1` with at most one process per core. Each arm records its thread count.
3. **Exact efficiencies**, which do not change results, are applied to new runs:
   - one persistent process per arm, so the lexicon, curriculum and parent state are built once (about 60 s per boundary);
   - reuse of trunk and conditioning activations between the evaluation blocks that share prompts.
4. **Non-exact efficiencies**, which change summation order and so the rounding, are applied only with a registered note, never mid-run:
   - segment sums in place of `np.add.at` for embedding gradients (about 52 s);
   - a vectorized decoder backward.
5. **Evaluation schedule for new runs:**
   - the full A10/A9/R6 battery every 2nd boundary;
   - fixed subsamples (600 R6 items, 400 G2 items) on the others.
   - Preservation stops are always checked on the subsample, and confirmed on the full set before stopping.
6. **Determinism check:** P-ctl b2 and T-ctl b2 come from the same state and the same thread count, so they must agree. Disagreement means unseeded nondeterminism, which must be fixed before A11.10.
