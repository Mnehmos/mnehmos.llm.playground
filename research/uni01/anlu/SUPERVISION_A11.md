# UNI01-ANLU Amendment 11: supervision log

Registration: `REGISTRATION_A11.md` (§1–§10, amend-1 to amend-3). Every number below is read from a committed result file under `results/a11/`.

## A11.1 on G-L b40: where contextual sense is lost (`results/a11/loc/G-L_b40.json`)

Contrast set: 444 words, 3,000 balanced same-POS dev items, 37,382 train memory sentences, chance 0.412.

**Representation ladder** (best probe at each read point; centroid was best everywhere):

| Read point | Real | F-lex (context zeroed) | F-frame (content words zeroed) |
|---|---|---|---|
| R1 h_f, sentence alone | 0.542 | 0.463 | 0.533 |
| R1 h_f, define prompt | 0.546 | 0.465 | **0.537** |
| R2 mean M | 0.498 | 0.453 | 0.483 |
| R3 c | 0.549 | 0.469 | 0.535 |
| R4 decoder s0 | 0.534 | 0.465 | 0.522 |
| R5 decoder state, first token | 0.536 | 0.470 | 0.526 |

- **Probes:** lin is 0.45–0.48 and knn 0.48–0.50 at R1. knn − lin = 0.016, under the 0.03 needed for "entangled".
- **R6, generated text** (correct-sense pick; a no-content output counts as a miss):
  - real 0.149, with 63% no-content outputs;
  - F-lex 0.175; F-frame 0.157;
  - among content-bearing outputs, real is 0.40, against chance 0.41.

**Verdict (registered rule, §3; wording corrected after owner review, see the end of this log).**
- **Absent at R1.** The real R1, 0.546, is not above the binding floor F-frame + 0.03 = 0.567. Almost all of the sense signal in the trunk comes from function words and the target's position. Content words add +0.009.
- **This revises ANLU-S-2.** S-2 measured against F-lex only (0.462) and read the signal as "present but inaccessible". Against the frame floor, the contextual content is absent.
- **Mechanistic reason:** the trunk's receptive field is ±3 tokens (cfg K = 3).
- **Not inaccessible:** R4 is within 0.012 of R1, so what exists does reach the decoder.
- **Not incompatible, not expressed:** R4 and R6 are not above their floors.

**Oracle and transfer** (focus half of c replaced; 3,000 items):

| | pick gold | changed | no content |
|---|---|---|---|
| O-cent (gold-sense centroid of h_f) | 0.190 | 0.928 | 0.531 |
| O-ex (one real gold-sense state) | 0.161 | 0.924 | 0.607 |
| Donor centroid (another sense) | follows 0.183; follows_meaningful 0.130 | 0.934 | 0.529 |
| O-rand (unrelated same-POS concept) | 0.098 | 0.994 | 0.755 |

- The centroid oracle does not pass the floor (0.190 < 0.205).
- Swapping changes 93% of outputs but does not move them toward the donor: it is picked 0.183, against 0.191 for the original gold.
- Because the centroids differ only by the frame signal, this oracle is weak. Hence amend-2.

**O-syn, the strong synonym oracle (amend-2;** `results/a11/loc/G-L_b40_osyn.json`). The subset has 141 items, 19 words and 40 (word, sense) pairs; "only" accounts for 52 items and "have" for 16.

| | value |
|---|---|
| real c, pick gold | 0.191 |
| F-lex floor, pick gold | 0.298 |
| **O-syn, pick gold** | **0.461** (+0.163 over floor) |
| real c, picks donor | 0.248 |
| **O-syn donor, follows_meaningful** | **0.362** (+0.114 over the real donor rate) |

- **Example:** `have` with gold have.v.01 via "have_got" → "have or possess , either in a concrete or an abstract sense". The donor consume.v.02 via "consume" → "consume or".
- **Reading:** both registered thresholds pass. The decoder can express, and causally follow, a sense code it was trained on. So the failure is **upstream** (absent), and A11.2 runs T-edu with T-ws (amend-3).
- **Caution:** the subset is narrow and concentrated in a few words.

## A11.3: corrected shuffled-definition protocol (`results/a11/shuf.json`)

| State (taught dictionary) | M1 recall of the taught dictionary, MRR (top-10) | G2 judged against the other dictionary | M2 G2u true | M3 G4 head top-10 |
|---|---|---|---|---|
| G-shuf b20 (shuffled) | **0.005** (0.013) | 0.005 vs true | 0.001 | 0.002 |
| G-L b40 (true) | 0.050 (0.083) | 0.003 vs shuffled | 0.010 | 0.026 |
| G-orig b40 (true) | 0.001 (0.000) | 0.001 vs shuffled | 0.006 | 0.006 |

**Reading, per the pre-stated §6 rule:** recall below 0.01 means the shuffled arm **failed to learn even its own curriculum** at full scale.
- The judge itself discriminates the two dictionaries: G-L scores 0.050 against its own and 0.003 against the shuffled one.
- **This revises ANLU-A10-5.** "Shuffled-definition trunks are nearly as decodable" holds at K = 128 isolated items. It does not hold for the full curriculum at Hd 128.
- An arbitrary association of words to definitions is much harder to acquire than the true one. That is evidence that the true dictionary's internal consistency (shared genus words, related definitions) is what the decoder exploits.

## A11.6 and A11.7 on G-L b40 (`results/a11/diag/G-L_b40.json`)

**A11.6: properties of unseen concepts.** This is a ridge map from a concept's state to its genus's state. It was fit on 1,030 trained concepts and tested on 46 unseen-definition concepts, against 472 candidate genera.

| | MRR | top-10 |
|---|---|---|
| map, real genera | 0.044 | 0.087 |
| map, shuffled genera | 0.012 | 0.022 |
| no map (the word's own state against genus states) | **0.113** | 0.217 |

- The map beats its shuffled control, but the identity baseline beats the map.
- The genus signal for unseen concepts is mostly shared word form (hashed n-grams, e.g. compounds sharing a head), not a learned reusable property code.
- A new instrument that controls for form overlap is needed before property-based representation can be claimed. The sample (46) is small.

**A11.7a: two-turn dialogue** (718 G5 items).

| | balanced accuracy | yes rate | well-formed |
|---|---|---|---|
| single turn `is w a kind of x ?` | 0.516 | 0.24 | 1.00 |
| two turns: `define w` → output; then `… is it a kind of x ?` | **0.114** | 0.05 | **0.23** |
| history ablated `is it a kind of x ?` | 0.500 | 0.00 | 1.00 |

- History breaks the response format: 77% of answers are not yes/no.
- The decoder never saw multi-turn input, and conditioning on mean M over a long history moves c out of its training distribution.
- Dialogue is a format-integration failure before it is a reasoning failure.

**A11.7b: native computation.** `what is a plus b ?` gets the correct sum on 2 of 100 items. 25% of outputs contain any number. Samples: "what is 8 plus 5 ? -> number of number"; "what is 5 plus 1 ? -> 55 or the ) of being ; …". This is at the pre-stated floor, since G-L was never taught arithmetic.

## A11.2: launched (amend-3)

- **Arms:** T-ctl, T-edu, T-edu-shuf, T-ws and T-edu+ws, from G-L b40, 20 boundaries each.
- **b0 of T-edu+ws reproduces G-L b40 exactly:** R6 0.149, G2 0.050, G2a 0.958, and R6 with WS ablated 0.149. WS insertion is function preserving.

## A11.1 controls: G-orig b40 and G-conv b40 (`results/a11/loc/`)

| Best probe (centroid) | G-L b40 | G-conv b40 | G-orig b40 |
|---|---|---|---|
| R1 define, real | 0.546 | 0.549 | 0.493 |
| R1 F-frame floor | 0.537 | 0.535 | 0.506 |
| R1 F-lex floor | 0.465 | (in file) | (in file) |
| R6 real / F-lex | 0.149 / 0.175 | 0.169 / 0.189 | 0.100 / 0.077 |

- **Every state is "absent" by the registered rule.** The untaught trunk's real R1 is even *below* its frame floor.
- The educated states carry more frame-level signal (0.537 vs 0.506) but no content-level sense signal.
- **Dictionary education did not create contextual sense.** Removing the curriculum (G-conv) does not remove what little there is.
- On G-orig the decoder hardly follows the oracle (changed 0.39). With the educated trunks, changes are 0.91–0.93.

## amend-4: the broad, balanced oracle (`results/a11/loc/<state>_b40_o3.json`)

**Population.**
- 157 items, 73 words (previously 141 items over 19 words); 103 items have a gold sense that is not the word's MFS.
- Scores are stripped of echoed w and v tokens, restricted to non-MFS gold, and macro-averaged per word.
- Δ is given with its 95% bootstrap CI over words.

| State | BASE | SYN-full | SYN-focus | HYP-focus | RAND-focus | SYN-focus − BASE | SYN-focus − RAND | donor follows_meaningful − BASE picks donor | verdict |
|---|---|---|---|---|---|---|---|---|---|
| G-L b40 | 0.118 | 0.151 | 0.200 | 0.180 | 0.039 | +0.082 [−0.007, 0.178] | +0.161 [0.081, 0.248] | −0.091 [−0.171, −0.002] | **not accessible** |
| G-conv b40 | 0.094 | 0.143 | 0.205 | 0.112 | 0.089 | +0.112 [0.039, 0.189] | +0.116 [0.016, 0.210] | −0.030 [−0.107, 0.057] | taught only, untaught undetermined |
| G-orig b40 | 0.017 | 0.007 | 0.014 | 0.031 | 0.021 | −0.003 | −0.007 | −0.017 | not accessible |

**Lexical-shortcut controls** (G-L):
- The echo rate is low: 0.045 for SYN-full and 0.032 for SYN-focus. Stripping changes SYN-full from 0.178 to 0.151.
- The synonym string alone, judged directly, picks the gold sense on 0.184 of items. That is about as high as any model condition, so a model that merely echoed v would score at this level.

**Reading.**
1. **The amend-2 O-syn positive does not survive a broader, balanced population.**
   - On the narrow subset (19 words, dominated by "only" and "have"), the full synonym code beat the floor by +0.163.
   - Here the same SYN-full condition is +0.033 over BASE, and its CI includes 0.
   - The narrow subset overstated the decoder's ability to express a supplied sense.
2. **The focus-half transplant does slightly better than the whole synonym code**, but on G-L it misses the registered rule because the CI touches 0.
   - On G-conv it passes both comparisons. G-conv was trained without the dictionary curriculum but with the same decoder tasks.
   - So the dictionary curriculum did not make a supplied concept code more expressible.
3. **Causal transfer fails everywhere.**
   - Transplanting a donor sense's code makes the output pick the donor *less* often than the untouched BASE does (G-L −0.091, CI below 0).
   - The transplant disrupts generation rather than redirecting it.
4. **HYP vs RAND passes on G-L** (+0.317, 30 words), but it is not interpretable as graded access: RAND outputs are 83% content-free, so the RAND floor is depressed by breakage, not by specificity.
5. **The untaught split is structurally empty.** In this lexicon every word whose MFS is a non-held-out sense is a dictionary define-word, so a synonym is always taught.
   - Recall therefore cannot be separated from access by untaught synonyms. The registered verdict for that branch is "undetermined".
   - The only untaught route is held-out concepts, which A10's G2u already measures (G-L 0.010).
   - The honest summary: no state shows access to a supplied concept that exceeds what recall of a taught synonym explains.

## Collective recovery: NEON ANLU-R typing (requirement 13)

The owner's figures ("NEON without typing 41.7%, with ANLU-R typing 83.3%") were searched for in every fetched NEON ref:
- `research/cie-neon-uni01` at 8515a9c, checkpoint 2;
- the 14 other NEON audit branches;
- this repository's `research/nri`.

They were **not found as a typing result**. What the committed records do show:

- **NEON-UNI01 `REPORT.md` §3.2:**
  - 0.417 is the same-POS polysemy score `B` of `UNI01-HYBRID-150` and of `CTRL-NO-WORKSPACE`.
  - The conventional-LM control scores 0.583.
  - The canonical state scores `B` = 0.167; at checkpoint 2 (step 500) it is 0.083, against a target ≥ 0.50.
- **NEON-UNI01 checkpoint 2:** 0.833 is `G8_alu` (multi-turn workspace arithmetic), not typing.
- **ANLU-R's origin**, this repository's `research/nri` doc 08: aux_only role supervision beats no supervision on causal editability (DAS-guided edit +0.36), with 5 seeds and uncorrected p = 0.008.
  - The preregistered confirmatory test (doc 12, S4: aux_types > none on DAS M) was **not supported**: +0.013, p = 0.32.

**Conclusion for the collective:** the 41.7% → 83.3% typing effect cannot be verified from committed artifacts. NEON-UNI01's own same-POS polysemy number is below its conventional-LM control. NEON's typing claim is therefore not adopted as a qualified mechanism here. If the owner has the source (branch, file), it will be re-read.

## Owner review corrections (2026-12-04)

- **"Absent" is the registered rule's label, not a proof.** These instruments have *not demonstrated* contextual sense beyond the frame floor. Absence, entanglement and inaccessibility remain open.
- **The broad oracle (amend-4) replaces the amend-2 reading.** The decoder does *not* reliably express a supplied concept, and substituting another sense disrupts generation rather than redirecting it. The open question is now **computational substitutability**: can one semantic component be changed while the downstream computation is preserved?
- **NEON source:** `research/cie-neon-urd06` @ `7d4f1366` (not pushed). It reports a linear-probe result, so it is unverified here.
- **T-edu-shuf was a no-op (amend-7).** It has been corrected and relaunched from b0.

## A11.2 b1 (25 updates): supervisor's reading

| Arm | R6 (F-lex) | G2 MRR | G2a | gen loss | max gen grad norm | trunk drift / decoder drift (L2) | WS |
|---|---|---|---|---|---|---|---|
| T-ctl | 0.165 (0.195) | 0.048 | 0.957 | 3.403 | 0.65 | 3.81 / 8.08 | – |
| T-edu | 0.169 (0.200) | 0.055 | 0.960 | 3.439 | 0.65 (edu 0.12) | 3.85 / 8.01 | – |
| T-ws | 0.155 (0.153) | **0.025** | 0.950 | 3.776 | **2.24** | 4.29 / 10.04 | Wv 0 → 6.64; ‖r‖/‖h_f‖ 0.85; mean Adam step 1.04 |
| T-edu+ws | 0.140 (0.152) | **0.032** | 0.954 | 3.856 | **2.09** | 4.26 / 9.75 | Wv 6.62; ‖r‖/‖h_f‖ 0.89; focus half of c probe **0.481 < F-lex 0.489** |

**Generated responses.**
- All arms keep the define format ("move from a certain or an act") but stay vague. "define bank" gives "a way of the way" (T-ctl) and "a part of the spatial" (T-ws).
- Kind-of answers are templates with the wrong head ("kin is a kind of action").
- No arm shows a context-appropriate change on the G3 samples.

**Diagnosis of the WS arms** (my reading; the registered run continues unchanged):
- **The read was opened with no ramp.** Fresh WS weights have tiny Adam second moments, so their effective step is about 1.0 (full lr). That is 4–7× the trunk's and decoder's, and Wv went from 0 to a norm of 6.6 in 25 updates.
- **The norm alignment then forces the read to h_f's scale.** r is 85–89% of h_f, added to the focus half of c.
- **The read is uninformative about sense.** With it on, focus-half decodability falls below the context-free floor. Ablating it improves R6 (T-edu+ws: 0.168 vs 0.140).
- **The decoder pays for it.** Generative gradients are 3.4× larger, and G2 recall halves.
- **Mechanism-level lesson** (a candidate for the collective): GLM01's norm-aligned readout assumes a read that already carries signal. With a zero-initialized value map trained by Adam, the alignment amplifies an untrained read to full scale within one boundary.
  - The fix would be a gated or ramped insertion, e.g. a scalar gate initialized at 0 under its own small lr, or Adam bias warm-up per new group.
  - That fix is an architectural change and is **not** applied here (owner: no expansion before the registered experiments complete). It is recorded for the post-A11.2 proposal.
- **T-edu:** edu training accuracy is 0.82, but trunk R1 is unchanged (0.542 vs frame 0.532). The objective is being satisfied without moving held-out contextual sense, so far.
- **T-edu-shuf:** relaunched under amend-7.

## A11.2 b1, corrected T-edu-shuf (amend-7): reading

| b1 | T-edu | T-edu-shuf (example-level shuffle) |
|---|---|---|
| edu training accuracy | 0.820 | **0.765** |
| edu loss | 0.476 | 0.569 |
| gen / def / sense-head losses | 3.43875 / 0.53204 / 0.30303 | 3.43887 / 0.53207 / 0.30307 |
| G2 MRR / G3 | 0.0548 / 0.310 | 0.0550 / 0.310 |
| R6 (F-lex) | 0.1687 (0.1997) | 0.1683 (0.1990) |

**Reading.**
1. **The control now diverges from the treatment, as M1 requires.** The divergence is confined to the edu objective itself. Every other quantity agrees to about 1e-4.
   - The edu gradient (max norm 0.12, after its own clip at 5) is too small, relative to the generative gradient (0.65), to move the shared trunk measurably within a boundary.
   - This is a property of the registered dose (64 items, loss mean over items, τ = 0.1). It is recorded here and not changed mid-run.
2. **Training accuracy is not evidence of sense learning.** Random sense assignment reaches 0.765, so only 0.055 of T-edu's 0.820 depends on true labels.
   - Likely mechanism: EMA(0.9) prototypes track recently sampled examples. With ≥ 3 examples per sense, the scored example is often still inside its own label's prototype, which is memorization at the prototype level.
   - **Lesson:** objective satisfaction must always be read against the shuffled control at the same boundary (method note M1 applies).
3. **Implication for the success rule.** If the dose stays this small, T-edu cannot separate from T-ctl or T-edu-shuf by ≥ 0.03 on R6. The registered run continues to b20 as specified, and the dose question goes to A11.4/5 (curricula) as a registered design input, not as a mid-run change.

## A11.10a: causal dose check of the workspace read at b1 (`results/a11/wsdose/`)

Read-only. The read is scaled by β, or replaced by a norm-matched random vector. G2 MRR is on 400 fixed trained words, R6 on 600 fixed contrast items, and the probe is the focus half of c (amend-5 subsample).

| β | T-ws G2 / R6 / no-content / probe | T-edu+ws G2 / R6 / no-content / probe |
|---|---|---|
| 0 | 0.048 / 0.168 / 0.54 / 0.545 | 0.042 / 0.182 / 0.57 / 0.537 |
| 0.1 | 0.044 / 0.168 / 0.56 / 0.547 | 0.036 / 0.183 / 0.56 / 0.536 |
| 0.25 | 0.047 / 0.160 / 0.56 / 0.540 | 0.038 / 0.180 / 0.59 / 0.544 |
| 0.5 | 0.035 / 0.158 / 0.56 / 0.550 | 0.039 / 0.172 / 0.61 / 0.534 |
| 1.0 | 0.034 / 0.150 / 0.60 / 0.537 | 0.029 / 0.162 / 0.61 / **0.481** |
| random read, same norm | 0.038 / 0.148 / 0.64 / 0.508 | 0.032 / 0.155 / 0.65 / 0.515 |

**Against the registered predictions.**
- **P-mag (magnitude is the damage): supported.** G2 falls with β (about monotone; the noise at 400 items is about ±0.005), and an equal-norm random read does almost as much harm.
- **P-dir (the direction is also harmful): unresolved.**
  - On G2 the real read is about 0.004 worse than random.
  - On the probe in T-edu+ws it is 0.034 worse (0.481 vs 0.515), so the trained direction specifically overwrites sense information there.
  - No CIs were registered for this contrast, so it is not claimed.
- **P-use (useful signal at small scale): not supported.** No β ∈ (0, 1) beats β = 0 by ≥ 0.01 on R6 or the probe.
- **Not fully reversible.** At β = 0, T-edu+ws still recalls less than T-ws (0.042 vs 0.048). The incumbent has partly co-adapted to the read in 25 updates, so ablation is not a full undo.

**Status of ANLU-A11-6.**
- The magnitude half of the explanation now has causal support at one boundary.
- The optimizer half (fresh Adam moments) remains untested until A11.10 R5.
- The read carries no usable sense signal at any scale. That is consistent with the module reading only ±3-token trunk states (A11.1).

## A11.9 (amend-8): computational substitutability on G-L b40 (`results/a11/subst/G-L_b40.json`)

- **Population:** 157 items over 73 words (amend-4 P-wide).
- **Measure:** "follow" = picks the donor sense *and* raises judge similarity to it by ≥ 0.05; echo-stripped; per-word macro average.
- **Baseline:** the unedited output's donor-pick rate, 0.199.

| Edit | follow | Δ vs baseline [95% CI] | no-content rise |
|---|---|---|---|
| E0 input-level (`define <donor synonym>`) | 0.139 | −0.059 [−0.148, 0.032] | +0.134 |
| E2 focus half of c, α 0.25 / 0.5 / 0.75 / 1 | 0.089 / 0.142 / 0.128 / 0.112 | −0.11 … −0.06 (α 0.25 and 1: CI < 0) | +0.01 … +0.08 |
| E2 decoder s0, α 0.25 / 0.5 / 0.75 / 1 | 0.032 / 0.103 / 0.121 / 0.126 | −0.17 … −0.07 (all CI < 0) | 0 … +0.06 |
| E3 mean-difference direction, 49 items | 0.10–0.14 | −0.05 … −0.09 (CIs span 0) | −0.02 … +0.10 |
| E4 discriminant-subspace swap, 49 items (effective k = 1 at every k) | 0.12 | −0.073 | −0.02 |

**Registered verdict: no edit is substitutable, and E0 also fails.** The generative path does not follow a sense change by *any* route, including the model's own input computation.
- The decoder produces a generic definition shape for the word form ("the act of something"). Neither the conditioning code nor the input word's sense controls which definition comes out.
- This is stronger than "internal codes are entangled". The capability to express *which* sense is absent at the output side as well as at the trunk (A11.1).

**Caveats.**
- The baseline counts accidental donor matches, including donors that are the word's most frequent sense. That makes the comparison conservative.
- E3 and E4 cover only 49 items with S-1 centroids, so they are underpowered.
- E4's LDA subspace is rank-limited to 1 for 2–3 senses, so its k-levels are not distinct.

**Implication for the North Star work.** Substitutability cannot be studied downstream until some path makes generation sense-dependent.
- The binding, variable and reference domains of A11.8 should first establish a positive control: a case where an input-level change *is* followed, such as different words entirely. The substitution protocol is meaningful only relative to that control.
- This is added as A11.8's pre-condition. It is a measurement, not a design change.

## amend-10 determinism check: passed

T-ctl b2 (the running arm, 1,422 s under contention) and P-ctl b2 (the profiled scratch copy from the same b1 state, 515 s) agree on **every** field of the boundary result: losses, all qualification metrics, samples, probes and the causal battery. The only differences are the arm name and the CPU time. Training and evaluation are deterministic at a fixed thread count, so any future difference between arms is due to their conditions, not to unseeded randomness.

## A11.2 b2 (50 updates): supervisor's reading

| Arm | R6 (F-lex) | G2 MRR | G2a | gen | R1 trunk real / frame | notes |
|---|---|---|---|---|---|---|
| T-ctl | 0.171 (0.196) | 0.042 | 0.961 | 3.330 | 0.537 / 0.531 | determinism check passed (= P-ctl) |
| T-edu | 0.164 (0.201) | 0.052 | 0.960 | 3.309 | 0.537 / 0.531 | edu acc 0.802 |
| T-edu-shuf | 0.160 (0.201) | 0.052 | 0.961 | 3.310 | 0.539 / 0.531 | edu acc 0.756 (random labels) |
| T-ws | 0.142 (0.153) | 0.028 | 0.960 | 3.778 | 0.542 / 0.529 | ‖r‖/‖h_f‖ 0.79 (from 0.85); WS step 0.65 (from 1.04); attention entropy 0.68 (from 0.80); focus half of c 0.550 vs frame 0.531; WS-ablated R6 0.148 |
| T-edu+ws | 0.144 (0.178) | 0.036 | 0.958 | 3.730 | (inspection pending) | WS-ablated R6 0.147 |

**Reading.**
- **No arm's R6 is above its own context-free floor.** On R6 the treatment arms are at or below T-ctl. T-edu is indistinguishable from its shuffled control on every measure except its own training accuracy (+0.046).
- **The WS arms remain damaged.** G2 is 0.028–0.036 vs 0.042–0.052, and generation loss is 0.4 higher. They are not recovering yet, though ‖r‖/‖h_f‖ and the WS step size are falling.
- **One small positive sign.** In T-ws the read's attention is sharpening, and the focus half of c now sits +0.019 above its frame floor, against +0.005 at b1. That is under the 0.03 threshold, so it is noted as a trend only.
- **Preservation holds in every arm** (G2a ≥ 0.958).
- **Under the registered success rule, no arm is on track.** The run continues to b20 as specified. The amend-9 regimes test whether controlled opening changes the WS picture.

## A11.2 b3 (75 updates): supervisor's reading

T-edu-shuf runs faster (it has a core to itself) and is at b10. Its b3–b10 trajectory is summarised in the last row.

| Arm | R6 (F-lex) | G2 MRR | G2a | gen | R1 trunk real / frame | WS: R3f real / frame; r/hf; entropy; WS-ablated R6 |
|---|---|---|---|---|---|---|
| T-ctl | 0.168 (0.193) | 0.048 | 0.963 | 3.433 | 0.540 / 0.531 | — |
| T-edu | 0.191 (0.206) | 0.050 | 0.966 | 3.369 | 0.535 / 0.531 | — (edu acc 0.794) |
| T-ws | 0.140 (0.161) | 0.023 | 0.958 | 3.773 | 0.537 / 0.529 | 0.565 / 0.552; 0.80; 0.91; **0.164** |
| T-edu+ws | 0.161 (0.173) | 0.039 | 0.958 | 3.693 | 0.540 / 0.534 | 0.515 / 0.531; 0.73; 0.83; 0.154 |
| T-edu-shuf b3→b10 | 0.16–0.20, always 0.012–0.030 below F-lex | 0.050–0.073 | ≥0.957 | 3.22–3.40 | margin over frame +0.005 to +0.015 | — (edu acc 0.765 → 0.701, falling toward chance 0.605) |

**Reading.**
- **No arm's R6 is above its context-free floor.** The trunk margin over the frame floor stays at +0.004 to +0.015 in every arm and every boundary, below the 0.03 threshold. Nothing is changing in the trunk.
- **Real sense labels give T-edu only a small edge in training accuracy.** T-edu's edu accuracy (0.794) exceeds its shuffled control's at a matched stage by about 0.03–0.09. On R6 and G2 the two arms are indistinguishable. The edu signal is being fit, not transported. This is consistent with the edu gradient being too small to move the trunk.
- **In T-ws, the workspace is now measurably harmful to the generative path.** Switching it off raises R6 from 0.140 to 0.164 (+0.024; b2 +0.006). G2 is half of T-ctl's.
  - Attention entropy is rising: 0.68 at b2, 0.91 at b3, near uniform.
  - ‖r‖/‖h_f‖ stays at 0.80, so the read is a large, increasingly unselective vector added to the focus half.
  - R3f's apparent gain over R1 (0.565 vs 0.537) is matched by its frame floor (0.552 vs 0.529). It is frame information, not content.
- **In T-edu+ws the sign is opposite but small.** Switching the workspace off lowers R6 (0.161 → 0.154). R3f is still *below* its frame floor (0.515 vs 0.531), so the probe-accessible content of the focus half is not improved.
  - A single 600-item difference of 0.007 is within noise. It is recorded, not interpreted.
- **Supervisor's judgement.** The b3 pattern supports the over-fast-opening account (P-mag) and adds a second element: the workspace's attention has *diffused* while its magnitude is held by the norm-aligned scale. A diffuse read at 80% of ‖h_f‖ is close to adding a context-mean vector.
  - That predicts the R3f frame-floor rise we see.
  - It also suggests that the amend-9 R3 (contribution cap) and R6 (verified activation) regimes are the relevant tests.
  - This is a hypothesis for A11.10, not a change to A11.2. The registered conditions continue unaltered to b20.
- **Preservation holds in every arm** (G2a ≥ 0.957).

## A11.2 b4 (100 updates): supervisor's reading

| Arm | R6 (F-lex) | G2 MRR | G2a | gen | R1 trunk real / frame | WS: R3f real / frame; r/hf; WS step; entropy; WS-ablated R6 |
|---|---|---|---|---|---|---|
| T-ctl | 0.160 (0.188) | 0.060 | 0.963 | 3.357 | 0.539 / 0.531 | — |
| T-edu | 0.175 (0.207) | 0.055 | 0.961 | 3.321 | 0.532 / 0.535 | — (edu acc 0.794) |
| T-ws | 0.135 (0.181) | 0.043 | 0.956 | 3.637 | 0.540 / 0.526 | 0.539 / 0.534; 0.69; 0.42; 0.91; **0.164** |
| T-edu+ws | 0.158 (0.183) | 0.052 | 0.953 | 3.574 | (inspection pending) | WS-ablated R6 0.156 |
| T-edu-shuf b11→b14 | 0.168–0.196, 0.011–0.029 below F-lex | 0.056–0.072 | ≥0.961 | 3.14–3.30 | margin over frame +0.008 to +0.021 (peak b12) | — (edu acc ≈0.72) |

**Reading.**
- **No arm's R6 is above its context-free floor.** No trunk margin over the frame floor has reached 0.03 in any arm. The largest seen, +0.021, is in the *shuffled-label* control (T-edu-shuf b12) and fell back to +0.008 by b14. That fixes the noise band for the trunk probe at roughly ±0.02. A treatment effect would have to clear it.
- **The WS arms are recovering on G2 by turning the workspace down, not by using it.**
  - T-ws: ‖r‖/‖h_f‖ fell from 0.80 to 0.69 and the WS step from 0.57 to 0.42. Attention entropy stays near uniform (0.91), and the R3f margin over its frame floor fell to +0.005.
  - G2 recovered from 0.023 to 0.043, and generation loss from 3.77 to 3.64.
  - R6 has not recovered. Ablating the workspace still raises it by +0.029.
  - Reading: the decoder is learning to compensate for a large, unselective read, and the read is shrinking. The read is not becoming informative.
- **T-edu+ws.** Ablating the workspace now changes R6 by −0.002, i.e. no effect. The small b3 benefit (−0.007) was noise, as anticipated. G2 0.052 is close to T-ctl.
- **Preservation.** G2a is lowest in the WS arms (0.953–0.956), within 0.01 of T-ctl's 0.963 and above the 0.938 stop line. To watch.
- **T-ctl's yes/no relation samples (G5) flip polarity between boundaries.** b3: 7/8 "no". b4: 7/8 "yes". The decoder's answer follows a training-phase bias, not the question. This is relevant to the A11.7 native-computation diagnostics: yes/no accuracy at any single boundary can be a bias artifact. It must be read against the base rate of "yes" in that boundary's outputs.
- **Supervisor's judgement.** Unchanged from b3. No condition change is warranted under amend-3. The run continues to b20.

**Addendum: T-edu+ws b4 inspection.**
- **Trunk:** R1 0.539 vs frame 0.537 (+0.002).
- **R3f vs its frame floor:** R3f 0.547 vs 0.527 (+0.020). This is the first time this arm's R3f has been above its frame floor; at b3 it was −0.016.
- **Workspace:** ‖r‖/‖h_f‖ 0.72, WS step 0.43, entropy 0.84.
- **Interpretation:** the swing from −0.016 to +0.020 is within the ±0.02 noise band set by T-edu-shuf. Ablating the workspace has no effect on R6 at this boundary. It is recorded as a trend to re-check at b5–b6, not as a result.
