# UNI01-ANLU Amendment 10: concept-grounded autoregressive generation, registration

The owner authorized this amendment on 2026-12-04, after accepting Amendment 9 as a completed
negative result. It is registered here before any generative training runs. Changes to it are made
as numbered sub-amendments (A10.1, …), never as edits.

## 0. Scope, preserved states, sources

- **Preserved:**
  - `q1_b100` stays canonical: its digest is asserted at every boundary, and it is never promoted
    over.
  - `anlu_o_b068` and every Amendment 9 checkpoint are kept.
- **Continuation checkpoint, `anlu_a9_L_b41`:** the Amendment 9 phase-2 lineage L at its stall
  (b41).
  - **Why:** it is the only trunk shown to carry definition knowledge that is causal and recoverable
    by refitting its heads. Its G2a is 0.89, against 0.39 for C-frozen and 0.01 for C-shuffle, and
    its refit reaches 0.86 where C-conv's falls to 0.25.
  - **Saved** to `state/anlu_a9_L_b41`, with its digest recorded in `results/a10/sources.json`.
  - **Status:** experimental, not canonical.
- **Sealed:** the test splits (`SEALED.json`, the v2 and Stage O tests) remain sealed. No generative
  evaluation reads them.
- **Not available in this session, recorded rather than assumed:**
  - **The ANLU papers.** *ANLU Foundation Specification* and *Pedagogy as Training* were located by
    the owner but have not been placed in `research/anlu/papers/`. No search tool here reaches the
    owner's library. Design decisions below that would depend on them are marked **[papers]**, and
    will be reviewed against the originals once they are in the repository.
  - **GLM01 and GLM02.** No branch, file or artifact of either exists in the repository.
    `RECOVERY.json` records GLM01 / CCCR-Net as "local commit 0aaf75a; no remote artifact". Their
    mechanisms are therefore not copied. The one idea named by the owner, directed transport from
    concept representations to the decoder, is registered as its own intervention (D-attn, §4).

## 1. Architecture: the smallest addition that can generate

The learner is the existing Reader trunk:
- hashed character n-gram embedding E (2048 × 48);
- a ±3-token window;
- W1 (343 × 128) with tanh, giving H = 128 per token.

It is non-causal and has no generative pathway. One module is added, the **decoder D**. Nothing is
replaced.

**Reading the prompt.** The prompt is a token sequence. The *trunk* reads it unchanged, producing
memory M (T × 128). The conditioning vector is c = [mean(M); M[focus]] (256), where focus is the
prompt position of the word the question is about.

**The decoder.** A GRU with hidden size Hd:

    s0  = tanh(c Wc0 + b0)
    u_t = [e(y_{t-1}); c]                       e(·) = the trunk's own lexical embedding:
    z_t = σ(u_t Wuz + s_{t-1} Wsz + bz)               the mean of E over the token's hashed n-grams
    r_t = σ(u_t Wur + s_{t-1} Wsr + br)
    n_t = tanh(u_t Wun + (r_t ⊙ s_{t-1}) Wsn + bn)
    s_t = (1 − z_t) ⊙ n_t + z_t ⊙ s_{t-1}
    p(y_t = v) = softmax_v( (s_t Wo + bo) · e(v) + β_v )

**Native consumption of acquired knowledge, in two places:**
1. **Concept conditioning:** c is the trunk's own representation of the prompt, and the gradient
   flows back into the trunk through it (when the trunk is trainable).
2. **Tied lexical embeddings:** input and output words are embedded with the trunk's E, so the
   output vocabulary is open. Any string has an embedding, including the token `</s>`.

Inside D, E is read-only. It still changes through the trunk's own objectives and the gradient
through M.

**What D supports:**
- causal sequence processing;
- next-token prediction;
- free-running greedy and sampled generation;
- variable length;
- end-of-sequence prediction (`</s>`);
- concept conditioning.

No template, answer prefix or forced first token is supplied at qualification. Decoding starts from
`<s>` only.

**Parameter budget** (Hd = 128; V ≈ 5,100 output tokens, the bias β only):

| Block | Shape | Parameters |
|---|---|---|
| Wu* (3 gates) | 3 × (48 + 256) × 128 | 116,736 |
| Ws* (3 gates) | 3 × 128 × 128 | 49,152 |
| Gate biases, b0 | 4 × 128 | 512 |
| Wc0 | 256 × 128 | 32,768 |
| Wo, bo | 128 × 48 + 48 | 6,192 |
| β | V | ≈ 5,100 |
| **Total** | | **≈ 210,000** |

For comparison, the trunk with its heads is about 350,000 parameters.

**Sufficiency pilot, §5.0.** The smaller Hd = 64 decoder (≈ 85,000 parameters) is tried first.
The smallest Hd whose readings at b4 are within 0.02 of the larger one's is adopted for all arms.

**Initialization.**
- **Decoder weights:** Glorot-uniform with a fixed seed. Biases are 0, except the update-gate bias
  bz = +1, which favours carrying state.
- **β:** the log unigram frequency of the training targets. At b0 the decoder therefore predicts
  the training unigram distribution.
- **Verified before training (`tests/a10_init.py`):**
  - inserting D leaves every Amendment 9 measure of the continuation checkpoint bitwise unchanged;
  - b0 cross-entropy equals the unigram entropy of the training targets, within 0.05 nats;
  - every gradient path passes a finite-difference check (`tests/gradcheck_a10.py`, relative error
    < 1e-4).

## 2. The generative curriculum (train splits only)

Each item is a prompt → response pair. Responses end with `</s>`. Statement responses are simple
sentences built from dictionary facts; they are training targets only. Qualification scores the
*content* of free-running output and never forces a template.

| Task | Prompt | Response | Source (train) |
|---|---|---|---|
| define | `define w` | definition of w's MFS sense (SemCor train) | `defd_train` |
| define-in-context | `define w in : <sentence>` | definition of the gold sense | WordNet examples, SemCor train |
| synonym | `another word for w` | a co-lemma of the same concept | `synonyms` |
| kind | `what kind of thing is w ?` | `w is a kind of p` | `edges` |
| yes/no | `is w a kind of x ?` | `yes` / `no` | edges; negatives are reversed edges and random concepts of the same POS, balanced |
| opposite | `what is the opposite of w ?` | `a` | `antonyms` |
| part | `what is w part of ?` | `w is part of p` | `parts` |
| attribute | `what does w describe ?` | `w describes a` | `attributes` |
| use | `use w meaning : <definition>` | an example sentence with that sense | WordNet examples |

**Mixture per update:** 64 items, drawn by task as
- define .25, define-in-context .20, synonym .15, kind .15, yes/no .10, use .05;
- opposite, part and attribute .10 together.

The mixture is fixed. Changes to it are amendments.

**Alongside semantic education.** In arms marked *semantic*, Amendment 9's objectives continue
unchanged at L's weights: type/identity, def, syn, eq, sense, isa, ant/part/attr. So do replay (64
canonical sentences per update) and block-local protection.

## 3. Qualification instruments (`a10qual.py`, dev only, free-running greedy decoding, max 24 tokens)

A fixed **learner-free lexical judge** scores the generated text against the dictionary's gold
definitions. It is TF-IDF cosine over content words, fitted on train definitions only, and is the
same judge for every arm.

| Milestone | Reading |
|---|---|
| **G1** free-running generation | `</s>` rate; mean length; distinct-2; repetition rate (a token repeated 3 or more times); dev perplexity of gold responses (teacher-forced, reported only) |
| **G2** acquired definitions | `define w` for 300 train concepts: judge rank of the target among all 2,835 concept definitions (MRR, top-1, top-10); token F1 to gold; genus hit (a lemma of a WordNet parent appears) |
| **G2u** unseen definitions | as G2, for held-out-definition dev concepts whose word has no trained sense (definition never seen) |
| **G3** contextual concepts | `define w in : <sentence>`, SemCor and WordNet dev: the judge picks the word's sense whose gold definition is closest to the output. Accuracy against the MFS; **same-POS items reported separately (A9.3)**; context-ablation flip rate |
| **G4** unfamiliar combinations | `define m h` for 462 dev compositions: judge rank of the head concept; head-word or head-genus hit; modifier influence (output differs from `define h`) |
| **G5** inference in language | `is w a kind of x ?`, free-running first token: dev edges (direct, untrained), **2-hop transitive** (`hop2`), reversed, random negatives. Balanced accuracy. Plus `what kind of thing is w ?` for dev edges: parent-lemma hit |
| **G6** elementary interaction | a fixed probe set of 24 elementary questions across all task forms, half on train concepts and half on dev. All outputs printed and logged verbatim every boundary, and inspected |
| **G7** cumulative acquisition | the Amendment 9 measures (G1a–c, G2a, Q1, G3a_dom, G4a/b, Q6c) and the C/D/G preservation panel, against the arm's b0 |

**Causal tests of concept access, every 4th boundary:**
- **Substitution:** for `define w`, replace c with the c of another word w′, computed from its own
  prompt. Reading: fraction of outputs the judge assigns closer to w′'s definition than to w's.
- **Ablation:** c = 0. Reading: the drop in G2 MRR.
- **Trunk-state ablation:** zero M at the focus position only. Reading: the change in G2 / G3.

**Every boundary also records:**
- samples: 8 random dev items per task, plus the G6 probes;
- decoder gradient norms per block;
- the Adam state norm.

## 4. Arms (each from its registered start; matched updates and replay; 25 updates per boundary)

| Arm | Start trunk | Trunk | Semantic objectives | Decoder conditioning | Definitions | Contrast it serves |
|---|---|---|---|---|---|---|
| **G-L** (primary) | `anlu_a9_L_b41` | trainable | yes | c from trunk | correct | — |
| G-conv | `anlu_a9_L_b41` | trainable | **no** | c | correct | structured vs conventional AR |
| G-frozen | `anlu_a9_L_b41` | **frozen** | no | c | correct | frozen vs trainable (vs G-conv) |
| G-orig | **`q1_b100`** | frozen | no | c | correct | educated vs original trunk (vs G-frozen) |
| G-shuf | **A9 C-shuffle b11** | trainable | yes, shuffled | c | **shuffled** | correct vs shuffled (vs G-L) |
| G-noacc | `anlu_a9_L_b41` | unused | no | **none**: the prompt is fed as a prefix through the decoder itself | correct | concept access vs none (vs G-frozen) |
| D-attn | as G-L | trainable | yes | c **plus** additive attention over M at every step (directed transport; +≈ 49k parameters) | correct | directed transport vs pooled conditioning |

**Matching.**
- **Updates and replay:** every arm has the same number of updates and replay sentences.
- **Generative items:** every arm has 64 generative items per update.
- **Total items:** G-L and G-shuf also carry the Amendment 9 objective items. Their totals are
  recorded, and comparisons against G-conv are also made at matched *total* items (G-conv's
  boundary with the nearest cumulative item count).
- **Early stops:** an arm that stops early keeps its last checkpoint, and comparisons are made at
  matched boundaries.
- **Selected settings:** D-attn and the pilot-selected Hd apply to all arms once chosen.

## 5. Procedure

- **§5.0 Pilot:**
  - Hd ∈ {64, 128} on G-L, 4 boundaries each.
  - The Hd rule is in §1. The selection is logged in `SUPERVISION_A10.md` before the arms start.
- **§5.1 Arms:**
  - Every arm runs up to 40 boundaries in this session.
  - **Stall:** an arm stops when its generative satisfaction does not improve by 0.01 in 8
    boundaries. Generative satisfaction is the mean over G2 top-10, G3 accuracy, G4 head hit, G5
    balanced accuracy and G1 `</s>` rate.
  - **Preservation alarm:** an arm also stops on G < 190, incumbent < 0.95, a parent digest change,
    or NaN.
- **§5.2 Supervision:** every boundary is inspected before the next block of decisions, with the
  generated samples read. Curriculum or architectural changes are registered as A10.x before they
  apply.
- **§5.3 Studies registered now, run after the generative arms are under way:**
  - **S-sense (owner §3).**
    1. Build balanced same-POS contrast sets from WordNet examples and SemCor. Each word has ≥ 2
       same-POS senses, with equal items per sense.
    2. Before any learner is trained on them, establish information sufficiency: a learner-free
       reference (kNN on context overlap, and the gold gloss–context overlap), measured on
       sentences held out from the reference's memory.
    3. Separate contextual discrimination from sentence memorization: test on unseen sentences for
       seen senses.
    4. Compare sources (WordNet examples, SemCor, and synthetic examples verified against WordNet
       glosses), and data size, against context width and computation, at matched expenditure.
  - **S-hier (owner §4).** A trunk-carried hierarchy objective: the parent's definition encoding
    is predicted from the child's trunk state through the generative decoder, as `what kind of
    thing is w ?`. It is measured against the existing bilinear relation head at matched
    expenditure, on held-out is-a, 2-hop transitivity, reversal and the G5 language readings.

## 6. Gates (milestones advance on demonstrated competence; dev)

| Gate | Criterion (2 consecutive boundaries) |
|---|---|
| G1 | `</s>` rate ≥ 0.95; repetition rate ≤ 0.05; distinct-2 ≥ 0.5 |
| G2 | train-concept definitions: judge top-10 ≥ 0.60 and genus hit ≥ 0.40 |
| G2u | unseen definitions: judge MRR ≥ 2× G-noacc's, and above the lexical-overlap baseline (the judge applied to the prompt word alone) |
| G3 | same-POS contextual definitions: accuracy ≥ C-shuffle's (G-shuf) + 0.10, and context ablation flips ≥ 0.30 of correct items |
| G4 | compositions: head-concept judge top-10 ≥ 0.30 and modifier influence ≥ 0.50 |
| G5 | yes/no balanced accuracy ≥ 0.75 on dev direct edges and ≥ 0.70 on 2-hop |
| G6 | probes: ≥ 18 of 24 judged on-topic and well-formed. The judge applies the G2–G5 readings to the probe's own task; no human scoring |
| G7 | G ≥ 190 throughout; A9 G2a no more than 0.05 below the start; Q1 MRR not below the start |

## 7. Predictions

- **A10-P1.** G1 is met by every arm within 4 boundaries. Free-running fluency needs no educated
  trunk.
- **A10-P2.** G-L > G-orig and G-L > G-shuf on G2, G2u, G4 and G5 by a wide margin; G-L ≥ G-frozen.
- **A10-P3.** G-noacc reaches G2 on train concepts by memorization. It is far below G-L on G2u, G4
  and the substitution test, which it cannot pass by construction.
- **A10-P4.** G5 2-hop is the hardest gate. It is reached only if the trunk's hierarchy is reused.
- **A10-P5.** G3 on same-POS items stays near the frequency prior in every arm, the A9 result
  carried over. S-sense is needed before G3 can pass.
- **A10-P6.** D-attn improves G4 and G6 over pooled conditioning.
- **A10-P7.** Substitution moves the output toward w′ in ≥ 0.6 of cases in every conditioned arm,
  and most strongly in G-L.

## 8. Amendment 10.1 (registered 2026-12-04, before any training)

The registered initialization check (§1: b0 CE within 0.05 nats of the training-target unigram entropy) failed. On 4,000 training items, the gap was +0.16 to +0.18 nats for c/attn and +0.11 for prefix (`results/a10/init_checks.json`, first run).

The gap decomposes into two parts:

1. **≈ 0.095–0.11 nats is not the decoder's.** The empirical entropy of a 4,000-item sample is biased low by its rare tokens. Even the β prior itself scores 0.095 nats above it when β is fitted on 200,000 items.
2. **≈ 0.07 nats is the random output map.** The term (s Wo)·e(v), with a Glorot-scaled Wo, perturbs the prior.

Two corrections, applied before the pilot:

- **Wo is initialized at 0.1 × Glorot.** β is estimated from 200,000 sampled training items.
- **The check is re-specified against the prior's own CE on the same items.** "D at b0 adds no more than 0.05 nats to the β prior". This is what the check was meant to establish: D starts at the unigram prior.

Result: every Hd ∈ {64, 128} × cond ∈ {c, attn, prefix} passes, with |gap| ≤ 0.002 nats. The Amendment 9 measures are bitwise unchanged after insertion. G-orig's start (`canonical/b0`) carries `q1_b100`'s E/W1/b1 exactly. Parameter counts:

| Hd | c | attn | prefix |
|---|---|---|---|
| 64 | 96,117 | 128,885 | 30,581 |
| 128 | 211,061 | 276,597 | 79,989 |

Two further details are fixed here:

- **G-orig's start.** The registered `q1_b100` trunk is carried by `.tmp/canonical/b0.pkl` (Stage O's b0: `q1_b100` plus function-preserving heads). It is used with `onto2.insert` for the conditioning path.
- **G-shuf's curriculum.** It is built from the shuffled lexicon, so its define responses are the shuffled definitions. It is evaluated against the true dictionary, as in Amendment 9.

**A10.1 (continued; found at the pilot's b0 measurement, before any update).** At b0, D emits `</s>` first for every prompt, its prior's most frequent token. This exposed two scoring defects, now corrected:

- **G3 credited empty output with the MFS sense.** The judge's argmax fell back to the MFS when no content word appeared, so the b0 reading was G3 = 0.67. An output with no content now makes no pick and is scored wrong.
- **G1's `</s>` rate counted empty output.** G1_eos now requires a non-empty response ended by `</s>` before the cap. The G1 gate adds: empty-response rate ≤ 0.05.

## 9. Amendment 10.2 (registered 2026-12-04, during the arms; measurement and records only, no training change)

Owner checkpoint 1 asked for complete parameter accounting, early investigation of trunk-to-decoder accessibility, and a fixed developmental prompt record.

**9.1 Parameter accounting.** The full block-by-block account is in `tests/a10_params.py` and `results/a10/params.json`.

Corrections to §1:
- **The existing learner is 181,254 parameters, not ≈ 350,000.** The trunk is E 98,304 + W1 43,904 + b1 128 = 142,336. The canonical heads make up the remainder.
- **The output layer is tied.** Logits = (s Wo + bo)·e(v) + β_v, with e(v) from the trunk's E. That is a rank-48 factorization through the trunk's own lexical space.
  - Output parameters: Hd × 48 + 48 + V. That is **8,821** at Hd 64 and **11,893** at Hd 128.
  - An untied dense projection would need 370,565 and 735,429.
  - Input embeddings are also E: 0 additional parameters, against V × 48 = 273,648 untied.

| Configuration | Decoder | Largest block | System total |
|---|---|---|---|
| Hd 64, c (adopted) | 96,117 | conditioning input to the gates (256 × 3Hd = 49,152) | 277,371 |
| Hd 64, attn | 128,885 | | |
| Hd 64, prefix | 30,581 | | |
| Hd 128, c | 211,061 | | |

**Efficiency candidate.** The candidate identified is a factorized conditioning input: project c once (256 → r) before the gates. It is not applied. Under the owner's instruction it is a candidate for a registered change only if the A10 readings show it is needed.

**9.2 Focus-only activation patching (`C_patch_focus_follows`, `C_patch_focus_changed`; every 4th boundary).** This is added to the registered causal tests.
- For `define w`, only the concept word's trunk state is replaced by w′'s: c's focus half and the memory row at the focus position.
- The prompt frame stays intact.
- Reading: the fraction of outputs the judge places closer to w′'s definition, and the fraction changed.
- Validation: the identity patch reproduces the unpatched output exactly.
- First reading (G-L.h128 pilot, b4, 40 items): 90% of outputs change. The decoder already reads the focus state, although its content is not yet correct.

**9.3 Developmental record.** `dev_panel.py` → `DEVELOPMENT_A10.md`.
- The fixed 24-prompt G6 panel: 12 train and 12 unfamiliar dev prompts.
- G-L is shown verbatim across boundaries 0, 1, 2, 4, 8, 12, 16, 24, 32 and 40.
- Every arm is shown at its latest boundary.
- It is regenerated with every results commit.

**9.4 Curriculum progression (owner: meaningful sentences, definitions, contextual distinctions, simple dialogue).** No change is applied while the arms' matched comparisons are running.
- A staged extension will be registered as A10.3 before it applies, and it will apply identically to every arm.
- It will consist of multi-sentence explanations (definition + kind + example) and two-turn dialogue (the prior question and answer are kept in the prompt).

## 10. Amendment 10.3 (registered 2026-12-04, at D-attn b6; optimization only)

**Observation (D-attn b5).** This was an exploding gradient.
- The mean generative gradient norms jumped 20–30× in one boundary: G_Wu 0.59 → 12.2, G_Wc0 0.30 → 10.9, G_Wa 0.30 → 9.2.
- The spike propagated into the trunk through the conditioning and attention paths: W1 0.40 → 11.6.
- The Adam second moments rose about 30× (decoder 0.48 → 13.9, trunk 1.34 → 10.9).

Consequences:
- G1_eos fell from 0.84 to 0.44.
- The G5 first-token accuracy fell from 0.52 to 0.02.
- The A9 G2a fell from 0.890 to 0.746, with the semantic losses up (def 0.71 → 1.11 at b6).

**Diagnosis.** An optimization failure, not missing capacity, data or representation: BPTT through a GRU with unbounded additive-attention logits, and no clipping in the registered design. The other arms showed no spike, and their per-block norms stay at 0.1–1.

**Intervention.**
1. **Gradient clipping.** The generative gradient of each update is clipped to total norm 5.0, before it is combined with the semantic and replay gradients. The clip applies to every arm from its next boundary.
   - It is expected to be inert for healthy arms. Every update's pre-clip total norm (`grad_norms.gen_total_max`) and the clip count (`cost.clipped`) are logged, so inertness is verified rather than assumed.
   - If any other arm clips, the boundary at which it began is reported with every comparison.
2. **Transactional rollback of D-attn to b4.** The collapsed b5–b7 are preserved in `results/a10/D-attn.collapsed/` and `.tmp/a10/D-attn.collapsed/`, as evidence. D-attn re-runs from b5 with the clip.

The collapse itself is a finding: it is recorded in the ledger as an architecture-specific failure mode of the directed-transport arm.

## 11. Amendment 10.4 (registered 2026-12-04, before any diagnostic result; diagnosis only, no arm changes)

**Observation.** The registered stall rule has stopped six of the seven arms: G-shuf b10, G-L b14, G-noacc b14, D-attn b15, G-orig b22 and G-conv b22. G-frozen is still running. The stops are not evidence of developmental arrest, for three reasons:
- **The composite is insensitive.** `gen_satisfaction` is the mean of G2 top-10, G3, G4 hit, G5 bal_direct and G1_eos. G1_eos is saturated (about 0.95) and G5 sits at chance (about 0.5), so they dominate it. The parts that are still moving (G2 top-10 from 0.003 to 0.05) are too small to clear the +0.01 threshold.
- **Training loss is still falling** in every arm (G-L 4.78 → 3.91; G-conv → 3.81; G-frozen → 3.79). Meanwhile dev perplexity on unseen definitions (G1_ppl_G2u) is flat at about 280–295.
- **The exposure dose is tiny.** Each update has 16 'define' items drawn from 2,010 words, so by b14 each word has been seen about 2.8 times. Each update also has 12.8 'define_ctx' items drawn from 54,975 contexts.

The stops stand as recorded. No arm resumes until D1 below is read.

**Diagnostic D1 (`a10_diag.py`).** D1 reads an arm state and never writes it back.
- **Setup.** The trunk is frozen and the decoder's Adam moments are reset. Only the decoder trains, for N = 600 updates of 64 items, on a fixed set S of K 'define' items. S is drawn with seed 4104 and is disjoint from the dev G2 words. The generative clip is 5.0.
- **Measurements** on S every 100 updates: free-running judge top1, top-10 and MRR; F1; exact match; teacher-forced NLL. Also the dev G2 MRR (interference).
- **States:** G-L b14 (educated trunk, c), G-frozen b14, G-orig b22 (original trunk, c), G-shuf b10 (shuffled definitions), G-noacc b14 (prefix: the word's tokens only), D-attn b15.
- **Scales:** K = 128 and K = 1024 for each state.

**Decision rules**, fixed before any result is read:
1. **Exposure-limited.** G-L reaches S_top1 ≥ 0.5 at K = 1024 within 600 updates (about 37 exposures per item). Then the decoder and its access path can learn definitions given enough exposures, and the main runs were dose-starved.
   - Next: a registered exposure intervention (A10.5), applied identically to every arm: guaranteed cyclic coverage of definition items, and a supervision signal that does not saturate.
2. **Capacity-limited at scale.** K = 128 succeeds (S_top1 ≥ 0.5) but K = 1024 does not (< 0.2). Next: re-pilot Hd = 128 on D1 before any further run.
3. **Access failure.** G-L fails at K = 128 (< 0.5) while G-noacc succeeds. Next: the S-sense readout/routing intervention takes priority.
4. **Educated trunk vs untaught trunk.** G-L vs G-orig and G-shuf at matched K says whether the educated trunk's c carries concept identity that is easier to decode. Memorizing S needs only word identity, which the hashed n-grams carry in every trunk. So equal memorization is expected, and it would not refute education. Education must show up in generalization (G2u, G3), not in S.

**Stall signal for any resumed phase.** It is registered now and applies only after A10.5. An arm is stalled only if all three of these fail to improve within 8 boundaries:
- dev G2 MRR, by 0.005;
- teacher-forced dev NLL on trained-concept G2 definitions, by 0.02 nats;
- G1_ppl_G2u, by 2%.

The original composite is still reported.

### 11.1 D1 reading and A10.4b (registered 2026-12-04, after the K = 128 and K = 1024 results, before any run below)

**Results** (S_top1 after 600 updates; `results/a10/diag/`):

| State | K = 128 | K = 1024 |
|---|---|---|
| G-L b14 | **0.875** (NLL 0.46) | 0.029 (NLL 3.77) |
| G-noacc b14 | 0.297 (NLL 1.17) | 0.001 |
| G-orig b22 | 0.109 (NLL 2.31) | 0.002 |

**Rule 4: the educated trunk vs the untaught trunk.** This contradicts the registered expectation: memorization was not equal. From the same decoder size and the same S, the educated trunk's c makes definitions about 8× more learnable than the original trunk's c, and about 3× more than the word's own tokens (prefix). Concept identity in the educated trunk is decodable; in the original trunk, through the same conditioning path, it barely is.

**Rule 2 fires as written.** K = 128 ≥ 0.5 while K = 1024 < 0.2. The rule did not control dose, though: at 600 updates, K = 1024 gives about 37 exposures per item, against about 300 at K = 128. At matched dose the curves agree:
- K = 128 at 100 updates (about 50 exposures per item): S_top1 0.062, NLL 3.42.
- K = 1024 at 600 updates (about 37 exposures per item): S_top1 0.029, NLL 3.77.
- The K = 1024 NLL is still falling by about 0.2 per 100 updates.

Rule 2 is honoured as registered, and a dose-matched test is added so that its reading is not taken uncorrected.

**A10.4b runs:**
- (a) **Rule 2's consequence, the D1 re-pilot of decoder size.** G-L.h64 b4 vs G-L.h128 b4 (same lineage, same boundary), K = 1024, N = 600.
- (b) **Dose-matched extension.** G-L b14, K = 1024, N = 4800 (about 300 exposures per item, matching K = 128 at N = 600).

**Readings, fixed now:**
- If (b) reaches S_top1 ≥ 0.5, the K = 1024 failure was dose, not capacity, and rule 1 (exposure-limited) holds.
- If (b) is < 0.2 while (a) shows h128 ≥ 2× h64, then capacity binds at scale and Hd = 128 is adopted for any resumed phase.
- Anything else is reported as mixed, and both factors carry into A10.5.

### 11.2 Reading of A10.4b, and A10.4c (registered 2026-12-04, after A10.4b, before A10.4c runs)

**A10.4b results:**
- **(a) Decoder size:** Hd 128 reaches 0.073 (NLL 2.84) against 0.022 (NLL 3.91) for Hd 64, which is ≥ 2×.
- **(b) Dose-matched run, G-L b14, K = 1024:**

| Updates | 600 | 1200 | 2400 | 3600 | 4800 |
|---|---|---|---|---|---|
| S_top1 | 0.029 | 0.047 | 0.109 | 0.161 | **0.150** |

  - NLL falls 3.77 → 2.03.
  - At matched exposure (about 150 per item), K = 1024 reaches 0.109, against 0.406 at K = 128.
  - S_top1 plateaus from 3600 to 4800.

**Reading, under the rule fixed in §11.1:** (b) < 0.2 and (a) ≥ 2×, so **decoder capacity binds at scale.** Hd = 64 is retired for any resumed phase.
- This reverses the §5.0 pilot choice. That pilot measured the saturated composite at b4, where both sizes were at the floor. The diagnosis, not the pilot, governs.
- Dose is a real but secondary factor: the K = 128 vs K = 1024 per-exposure gap is about 4×.

**A10.4c (capacity curve; diagnosis only).** Before any arm is re-run, the adopted size is measured rather than assumed.
- **Setup.** Fresh decoders (seed 1010, the A10.1 initialization, the β prior from 200k items) at Hd ∈ {64, 128, 256} are inserted on the **G-L b14 trunk**, frozen. Each runs D1 at K = 1024, N = 4800.
- **Fresh-decoder flag.** This is `a10_diag.py --fresh-hd`. It only replaces the decoder; the trunk, S and the measurement are unchanged.

**Readings, fixed now:**
- The smallest Hd that reaches S_top1 ≥ 0.5 at N = 4800 is adopted for A10.5.
- If none does, but the curve rises with Hd, Hd 256 is adopted. The single-vector conditioning (s0 = tanh(c·Wc0)) is then flagged as the next capacity suspect.
- If the curve is flat across Hd, the limit is not decoder width. It is the conditioning bottleneck, and A10.5 instead tests conditioning at every step versus only at initialization.

The complete parameter counts of each decoder are reported with the results (owner checkpoint requirement).

## 12. Amendment 10.5 (registered 2026-12-04, before the A10.4c N = 4800 readings and before any A10.5 boundary)

**Purpose.** Re-run the registered A10 comparisons with the generative bottleneck that A10.4 diagnosed removed, so that the controls test concept-conditioned **expression** rather than an undersized decoder. The A10 results are retained unchanged, as the Hd 64 phase.

**Changes**, applied identically to every arm:
1. **Decoder width.** Hd is set by the §11.2 rule from the A10.4c readings at N = 4800: the smallest Hd ∈ {64, 128, 256} with S_top1 ≥ 0.5.
   - The runner currently carries Hd = 128 (A10.4c at u = 2400: Hd 64 0.106, Hd 128 0.800, Hd 256 0.995).
   - If the N = 4800 reading of Hd 128 is below 0.5, Hd = 256 replaces it **before** b1 of any arm, and the change is recorded here.
2. **Cyclic define coverage.** 'define' items are drawn without replacement from a seeded permutation of the 2,010 define words (seed 5005 + epoch). Every word is seen once per about 126 updates, about 5 boundaries. The task mix is unchanged.
3. **Stall signal (§11).** An arm stops only when dev G2 MRR (+0.005), trained-concept dev G2 NLL (−0.02 nats) and G1_ppl_G2u (−2%) have **all** failed to improve for 8 boundaries. The composite is still reported.

**Arms:** G-L, G-conv, G-frozen, G-orig, G-shuf and G-noacc, from their registered A10 starts with a fresh decoder.
- D-attn is not re-run: D1 showed no access advantage (0.758 against G-L's 0.875 at K = 128), and it carries the A10.3 collapse risk. Its A10 results stand.
- Everything else is unchanged: budget (25 updates per boundary, at most 40 boundaries), gates (§6), preservation alarms, the A10.3 clip, and the causal tests every 4th boundary.
- Runs: `A10_PHASE=5 python run_a10.py <arm> <t>`, writing to `results/a10_5/` and `.tmp/a10_5/`.

**Optimization caveat (from A10.4c).** On a fixed set, both Hd 128 and Hd 256 show transient collapses at low loss, followed by recovery: Hd 256 went 0.988 → 0.322 → 0.995 within 200 updates. Any boundary-to-boundary drop of more than 50% in G2 MRR is flagged in supervision, with grad norms and Adam norms. A single flagged boundary is not treated as a developmental failure. If a flag persists for 3 boundaries, that triggers a registered optimization amendment, not a silent change.

**Predictions** (so that the result can refute them):
- (P1) The educated arms (G-L, G-frozen) exceed G-orig and G-noacc on dev G2 MRR by ≥ 3× by b20.
- (P2) G-shuf is close to G-L on trained-concept G2 (decodability, ANLU-A10-5), but below G-L on G2u (unseen definitions).
- (P3) G-conv again erodes A9 G2a relative to G-L (ANLU-A10-2).
- (P4) Grammatical form (G1, G5 well-formed) saturates early in every arm and does not discriminate arms. Semantic gates do.

**§12 Hd reading (A10.4c at N = 4800, S_top1):**
- Hd 64: 0.170.
- Hd 128: **0.981** (exact match 0.913).
- Hd 256: 0.996 at N = 4800 (with transient collapses at u = 1500 and u = 4100, both recovered).

By the §11.2 rule, the smallest qualifying width is **Hd = 128**. The runner's value stands, and A10.5 starts.
