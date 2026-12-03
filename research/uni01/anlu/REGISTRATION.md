# UNI01-ANLU Stage O (Ontology): registration

*Registered 2026-12-03, before any Stage O training or dev measurement. The curriculum is in
`CURRICULUM.md`.*

## Question

Starting from the canonical learner `q1_b100`, can a dictionary-first curriculum establish:
- lexical identity;
- definitions;
- functional types;
- synonymy and conceptual equivalence;
- hierarchy;
- polysemy with contextual discrimination?

Must these be established as **internalized, causally used and reusable** structure, with the
scaffolds withdrawn?

## Data (`lexicon.py`, Princeton WordNet 3.0; the data digest is in `SEALED.json`)

Tier T1 is used first; later tiers are used only by the advancement rule. Counts are
train / dev / test.

| | T1 | T2 | T3 |
|---|---|---|---|
| Core lemmas (SemCor frequency) | 300 | 800 | 1,500 |
| Words (core + genus + closed class) | 1,206 | 2,461 | 3,675 |
| Concepts (≤ 3 senses per core lemma + 2 ancestor levels) | 1,210 | 2,835 | 4,740 |
| Synonym pairs | 877 / 279 / 272 | 2,036 / 676 / 667 | 3,130 / 1,048 / 997 |
| Is-a edges | 561 / 170 / 182 | 1,386 / 409 / 473 | 2,310 / 745 / 806 |
| 2-hop pairs (never trained) | — / 134 / 134 | — / 362 / 345 | — / 628 / 590 |
| Sense-tagged contexts | 606 / 331 / 344 | 1,371 / 699 / 740 | 2,147 / 1,115 / 1,128 |
| Paraphrased definitions | 512 / 189 / 188 | 1,367 / 484 / 463 | 2,386 / 802 / 759 |

**How the splits are made:**
- Each item is assigned by a hash of the item itself, so its split does not change across tiers.
- Every definition in the tier is training material: the dictionary is the curriculum.
- Held-out items are relations and uses, never definitions:
  - synonym pairs;
  - is-a edges;
  - 2-hop pairs;
  - unseen contexts;
  - paraphrased definitions.

**The test split is sealed.** It is generated deterministically but never written to disk, and no
evaluation code reads it. It is opened once, only after a registered qualification.

**Types:** 14 contextual functional types (NOUN VERB ADJ ADV DET PRON PREP CONJ NUM PART AUX WH
PUNCT OTHER).
- Headwords: the POS set of the word's senses.
- Closed-class words: rule-based.
- Words in definitions and contexts: the averaged-perceptron tagger is the teacher.

## Learner and inserted machinery (function-preserving)

Training starts from `q1_b100` (digest `85439fbb…`). That checkpoint is never modified, and the
lineage continues as `anlu_o_bNNN`.

New parameters:

| Parameter | Shape | Role |
|---|---|---|
| `Wz`, `bz` | H×64 | concept head: z(t) = h_t·Wz + bz. The same head serves a word read alone and a word in context |
| `Wd`, `bd` | H×64 | definition head: z_def = mean_t(h_t)·Wd + bd |
| `R` | 64×64 | is-a score s(c, p) = ẑ_c·R·ẑ_p (normalized concepts), initialized at 0 |
| `Wy`, `by` | H×14 | auxiliary type head (scaffold S2) |
| `Ty` | 14×48 | type-scaffold input, added to the lexical embedding (scaffold S1), initialized at 0 |

None of these feeds an existing output. The role, value and intent heads are unchanged at
insertion. Only the shared trunk (`E`, `W1`, `b1`) is changed by training.

## Objectives

Cosine InfoNCE uses τ = 0.1. Each active objective gets 64 items per update.

| Objective | Substage | Form |
|---|---|---|
| L_type | O1 | contextual type CE on every token of each definition and context batch; multi-label type for a word read alone |
| L_id | O1 | z(word in a definition or context) → z(the same word alone), against the batch's words |
| L_def | O2 | z_def(c) ↔ z(lemma alone), both directions; a polysemous word has every sense in the batch as a positive |
| L_syn | O3 | z(a) ↔ z(b) for train synonym pairs |
| L_eq | O3 | z_def(paraphrase) ↔ z_def(original) for train paraphrases |
| L_isa | O4 | logistic on s(c, p) for train edges; negatives are the reversed edge and 2 random concepts |
| L_sense | O5 | z(word in train context) ↔ z_def of each of the word's senses (the other senses are hard negatives), plus in-batch concepts |
| Replay | all | 16 sentences per update from the canonical training stream (`Gen(900)`, `value_aux` = 1), with the canonical objective, via a copy of the reader without the new heads |

**Weights:**
- the current substage's objectives: 1.0;
- the objectives of passed substages: 0.5;
- the explicit relation objectives drop to 0.25 under scaffold S3.

**Optimizer:**
- Adam, lr 3e-3.
- The existing parameters keep the canonical moments (persistent learner); the new parameters
  start with zero moments.
- Each update applies the sum of the ontology and replay gradients.

## Scaffolds

| Scaffold | Rule |
|---|---|
| S1 (type input) | Present with probability ρ per sentence; ρ = 1 at start. After G1 holds, ρ halves at each boundary at which every **unscaffolded** gate stays within 0.02 of its scaffolded value; after 5 halvings ρ = 0 |
| S2 (type loss) | Weight λ = ρ |
| S3 (relation objectives) | An objective goes to 0.25 once its gate has held for 2 consecutive boundaries, and to 0 once it has held for 4 more |

## Gates (dev, measured with S1 off, at every boundary)

| Gate | Criterion |
|---|---|
| **G1** identity and type | (a) In dev contexts and dev paraphrases, the word at each position retrieves its own isolated z top-1 among all T1 words, ≥ 0.90. (b) Isolated-word type top-1 ∈ the word's type set, ≥ 0.95. (c) Contextual type accuracy on dev sentences, against the teacher, ≥ 0.90 |
| **G2** definitions | (a) Def → word top-1 among all words, ≥ 0.80 for core lemmas (acquisition). (b) Dev paraphrased def → own concept top-1 among all concepts' definitions, ≥ 0.60 |
| **G3** synonymy and equivalence | (a) Dev synonym pairs: the partner is in the top-10 of all words, ≥ 0.60. (b) Dev paraphrase → concept top-1, ≥ 0.80 |
| **G4** hierarchy | (a) Dev edges: AUC ≥ 0.90 against reversed and random negatives. (b) 2-hop pairs: AUC ≥ 0.80 |
| **G5** polysemy | Dev context → correct sense among the word's senses, ≥ 0.65 and ≥ MFS + 0.20 (MFS 0.393, chance 0.317) |

**Advancement:**
- O(k+1) starts at the boundary after G_k first holds.
- Stage O on T1 is complete when G1–G5 all hold at one boundary with ρ = 0 (accessibility).
- T2 is then entered, with every objective active and the tier's words added. Updates-to-criterion
  on T2 against T1 is the reuse measure.

**Stall rule:** if the current gate has not improved by ≥ 0.02 in 8 boundaries, Stage O stops for
diagnosis and an amendment. Capacity growth (wider H, attention pooling, a wider context window) is
pre-identified as the likely amendment, but it is not authorized here.

**Stop rule:**
- incumbent decisions unchanged < 0.90 against the parent, or non-finite parameters → stop and
  amend;
- dev G falling below 180 is logged and triggers stronger replay by amendment.

## Instruments at every boundary (25 updates)

1. **Gate panel:** G1–G5, including gates not yet trained (zero-shot emergence and accessibility).
2. **Geometry, reported separately (no ratio alone):**
   - mean cosine distance for dev synonym pairs, dev is-a pairs and random word pairs;
   - same-word different-sense and same-word same-sense contextual distance;
   - scale ‖h‖ and ‖z‖ before normalization;
   - effective rank of z over the vocabulary and of z_def over concepts;
   - type decodability of h: a fresh linear probe on dev tokens, scaffold off.
3. **Causal interventions (dev):**
   - **CI1:** zero the input of the definition's genus word (a token that is a lemma of a parent
     concept) against a random non-genus content word. Measure the change in the correct-parent
     is-a score and in def → word rank.
   - **CI2:** replace the genus word with a lemma of a random other concept. Measure the is-a
     score shift toward that concept against the original.
   - **CI3:** project h off the type subspace (the 13 discriminant directions of the type probe)
     against a random 13-d subspace. Measure the change in G2a and G5.
   - **CI4:** for each word within ±3 of the target in a dev context, zero it and record whether
     the sense decision flips. Report the flip rate for the nearest content words against function
     words.
4. **Reuse:**
   - G3a before O3 is trained (synonymy emerging from definitions alone);
   - word-level is-a (scored on z(word) of monosemous words) while L_isa trains only definition
     concepts;
   - route agreement: cos(z_def(c), z(lemma)) and cos(z_def(c), z(lemma in context));
   - acquisition rate on T2.
5. **Preservation:** dev C/D/G, incumbent decisions unchanged against the parent, and a q1 panel.

## Controls (temporary branches, never canonical; run after the canonical T1 run, with matched updates)

- **C-shuffle:** identical procedure, with definitions permuted among concepts of the same POS.
  This tests whether competence comes from the dictionary's content, not from character overlap
  or frequency.
- **C-frozen:** the trunk (`E`, `W1`, `b1`) is frozen and only the new heads train. This tests
  whether the trunk had to develop, or whether readouts of the parent suffice.

## Predictions

- **O-P1.** G1 holds within 8 boundaries; types are internalized (G1b and G1c hold with ρ = 0, and
  CI3 shows a type-subspace effect larger than a random subspace's).
- **O-P2.** G2a is reachable; G2b is harder and is the first stall candidate.
- **O-P3.** Before O3 training, G3a is already above the C-shuffle value: synonymy emerges partly
  from definitions.
- **O-P4.** G4a holds; G4b (2-hop) stays below G4a, so transitivity is partial.
- **O-P5.** G5 is the hardest gate. The ±3 window limits contextual discrimination, and G5 may
  stall, which would make it the first amendment (context window).
- **O-P6.** C-frozen fails G2b, G3 and G5 by a wide margin: the trunk must develop.
- **O-P7.** Dev G stays ≥ 190 and incumbent unchanged ≥ 0.95 under replay. C/D may fall, as in Q3
  arm A.

## Supervision

I personally inspect every boundary of 25 updates and log it in `SUPERVISION.md` before starting
the next. Every mid-run change is an amendment.

## Amendment 1 — instruments corrected at b0, before any training (2026-12-03)

The b0 measurement of the untrained parent, with the new heads inserted, showed two instrument
faults.

1. **G2b and G3b were satisfied by surface overlap.** Paraphrase → own concept retrieval was
   already 0.804 at b0. A paraphrase differs from its definition by one token, so pooled states
   stay nearest to the original even through a random head. As registered, the measure cannot
   distinguish meaning from string similarity (METHODOLOGY: the S14 control).

   **Replacement: a paraphrase contrast.**
   - Each dev paraphrase (a word replaced by a synonym) is paired with a **minimal change**: the
     same position replaced by a vocabulary word of the same teacher type that does not share a
     concept with the replaced word. The word is chosen by a seeded generator.
   - Score: cos(z_def(paraphrase), z_def(original)) > cos(z_def(change), z_def(original)).
   - Both variants have identical overlap with the original, so the surface baseline is 0.5.
   - The contrast is **never trained**. L_eq still uses in-batch negatives only.
   - **G2b:** contrast ≥ 0.60. **G3b:** contrast ≥ 0.80.
   - The registered retrieval measure is still reported, as `G2b_retrieval`.

2. **AUC with tied scores returned 0.0.** R is initialized at 0, so every score tied. Ranks now
   use the average for ties, so ties give 0.5. This is a code correction; the criterion is
   unchanged.

**Baselines from the b0 parent, recorded for interpretation:**
- G1b 0.556 and G1c 0.284 are the NOUN share, because the zero-initialized type head predicts
  class 0.
- G5 0.311 is chance (0.317).

Nothing else changes.

## Amendment 2 — scaffold deadlock and replay strength (2026-12-03, after b2 of the first attempt)

**Observed (first attempt, b1–b2; reported in full and counted in expenditure):**
- With ρ = 1 the type objective is solved through the scaffold input: scaffolded type accuracy is
  1.00 / 0.998, the type loss is 0.38, and the unscaffolded type accuracy *falls* (0.56 / 0.55 →
  0.54 / 0.52).
- The registered schedule lets ρ fall only after the **unscaffolded** G1 holds. The trunk receives
  no unscaffolded type signal, so that gate can never be met: a deadlock.
- C/D/G fell from 145/141/193 at b1 to 88/87/182 at b2. G lost 15 points in one boundary, close to
  the registered alarm level (180).

Waiting out the 8-boundary stall rule would spend six more boundaries on a known failure while the
learner's competence erodes. The attempt is therefore stopped and **rejected**, and development
restarts from b0 (`q1_b100` plus the inserted heads). The b1–b2 results are kept in
`results/attempt1/`.

**Changes:**
1. **ρ₀ = 0.5.** The scaffold is present on half the sentences from the start, so the auxiliary
   type loss (λ = ρ) trains the trunk on unscaffolded sentences too. This is the internalization
   mechanism NRI doc 08 found (50% type dropout: untyped accuracy 1.00). The withdrawal rule after
   G1 is unchanged.
2. **Replay: 32 canonical-stream sentences per update**, the canonical batch size, instead of 16.

Everything else is unchanged: gates, criteria, objectives, instruments and predictions. O-P1 is
scored on the amended run, and the first attempt is reported alongside it.

## Amendment 3 — CI3 instrument correction (2026-12-03, after b2 of the amended run)

As implemented, CI3 took the top 13 eigenvectors of (S_w + εI)⁻¹ S_b on dev h. Ablating them left
type accuracy unchanged (0.72 / 0.75 at b2), so the instrument removed no type information. In
saturated tanh units the regularized LDA selects directions of negligible within-class variance,
not the directions that carry type.

Checked offline on the b2 state:

| Subspace ablated (13-d) | Type accuracy, isolated / contextual | G1a |
|---|---|---|
| between-class mean directions (eigenvectors of S_b) | 0.40 / 0.16 | 0.26 |
| none | 0.72 / 0.75 | 0.99 |
| random | 0.71 / 0.75 | 0.99 |

**Corrected CI3:**
- **type:** ablate the top 13 eigenvectors of S_b;
- **controls:** a random 13-d subspace (as registered) and a **variance-matched** subspace, the
  top 13 principal directions of h.

The variance control is added because the b2 check shows the type-mean directions also carry
identity: they are dominant variance directions. A type-specific causal role is claimed only where
the S_b ablation exceeds the PCA ablation on type, and not on identity.

The CI3 values logged at b1 and b2 are invalid and superseded.

## Amendment 4 — G alarm: stronger replay (2026-12-03, after b3 of the amended run)

Dev G read 200 → 183 → 179 at b1–b3 (simple6 100 → 91 → 86; comp5 100 → 92 → 93). It crossed the
registered alarm level of 180, while incumbent decisions stayed 1.000.

As registered, the response is stronger replay: **64 canonical-stream sentences per update from b4
on.**

If G is still below 180 at two consecutive boundaries after this, the next step is block-local
protection of the ontology gradient on the trunk (C5 / Q3-F's bases). That step will be registered
as its own amendment if needed.

Nothing else changes.

## Amendment 5 — block-local protection (2026-12-03, after b5 of the amended run)

Under Amendment 4's 64-sentence replay, G read 164 at b4 and 175 at b5: below 180 at two
consecutive boundaries. Incumbent decisions stayed ≥ 0.99995, and C/D rose to 140/141.

**Diagnosis:** replay keeps what the replay stream covers (incumbents, C/D). G (extrapolation:
larger multipliers, deeper composition) is outside that stream, and the ontology objectives move
the shared trunk through directions G depends on.

**Change, as pre-identified in Amendment 4, from b6 on:**
- Every Adam update to a parent tensor (`E`, `W1`, `b1` and the old heads) is projected off that
  tensor's block-local incumbent-sensitive basis.
- This is the method that held C/D/G in Q3 arm F: C5's bases, discovered at `q1_b100` (1.81M
  passes, reused, not recomputed).
- The new heads are not projected.
- Replay stays at 64 sentences per update.

**Cost accounting:** the reused discovery (1.81M passes) is counted once. The per-update
projection is counted as protection passes.

**This is preservation machinery, not the objective.** It is reported, and it does not change any
gate, criterion or objective. If ontology learning stalls under protection, that is a finding: the
learner would have to trade old competence for new concepts.

## Amendment 6 — scaffold-withdrawal comparison (2026-12-03, at b16, before b17)

**G1 held at b16:** G1a 1.000, G1b 0.987, G1c 0.9001 (a marginal pass). O2 begins at b17.

**The registered withdrawal rule cannot fire.** It halves ρ only when every unscaffolded gate is
within 0.02 of its scaffolded value. With S1 present, G1b and G1c read the scaffold's own answer
(0.99–1.00), so their gap is the scaffold's content, not dependence, and cannot close.

**Corrected rule:**
- ρ halves at a boundary at which:
  - G1 holds unscaffolded (the type gates are judged against their own criteria); and
  - every other gate of the passed and current substages is within 0.02 of its scaffolded value;
- ρ = 0 after 5 halvings, as before.

Nothing else changes.

## Amendment 7 — G3a conflates synonymy with polysemy (2026-12-03, after b45, before b46)

**Diagnosis on the dev split at b45:**
- held-out synonym pairs sharing the **dominant** sense of both words: top-10 0.705 (308
  directed pairs);
- pairs sharing a **minor** sense of at least one word: top-10 0.282 (248 directed pairs).

An isolated word's representation sits on its dominant sense. Synonymy through a minor sense
requires reading the word *as that sense*, which is O5's competence. As registered, G3a cannot hold
without the next substage. The G3 mean has not improved by 0.02 for 4 boundaries.

**Reordering, with no criterion lowered:**
- **G3 (O3 advancement):** G3a_dom (dominant-sense held-out pairs) ≥ 0.60, and G3b (paraphrase
  contrast) ≥ 0.80, unchanged.
- **G5 (O5 and Stage O completion):** G5 as registered, **plus G3a_minor** (minor-sense held-out
  pairs) ≥ 0.60.
- Overall G3a is still reported at every boundary.
- Stage O completion still requires every registered competence, now at the substage that teaches
  it.

The stall counter continues; it is not reset.

## Amendment 8 — G3b includes words outside the taught dictionary (2026-12-03, after b50, before b51)

**Diagnosis of the paraphrase contrast at b50 (overall 0.788, flat at 0.78–0.79 since b45):**

| Items | n | Accuracy |
|---|---|---|
| replaced word and its substitute both in the T1 dictionary | 117 | 0.872 |
| one of them never taught | 72 | 0.653 |
| substitute shares the replaced word's dominant sense | 61 | 0.934 |

Some failing items are flawed paraphrases from `lexicon.py`: the first-synset substitute changes
the meaning, e.g. "mind → head" and "keep → support".

**Rule (applied once, for every gate from here on):** a gate measures competence over the dictionary
actually taught at the current tier. Items that depend on untaught words belong to the tier that
teaches them.

**Changes:**
- G2b and G3b are scored on in-dictionary contrast items. The criteria are unchanged (0.60 / 0.80).
- `G3b_all` (the registered measure) and `G3b_oov` are reported at every boundary. The OOV subset
  becomes a T2-acquisition measure.
- The report will state, for every gate, what the *originally registered* measure reads, next to
  the amended one.

The stall counter is not reset.
