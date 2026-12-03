# UNI01-ANLU Stage O (Ontology) — report

**Question:** starting from the canonical learner, can a dictionary-first curriculum establish:
- lexical identity;
- functional type;
- definitions;
- synonymy and conceptual equivalence;
- hierarchy;
- polysemy?

Can it establish them as internalized, causally used and reusable structure?

**Status:** stopped by the registered stall rule at b68, in O4 (hierarchy). The canonical run is
68 boundaries of 25 updates (1,700 updates), each inspected and logged in `SUPERVISION.md` before
the next ran.

| Substage | Result |
|---|---|
| O1 identity and type | met at b16 |
| O2 definitions | met at b33 |
| O3 synonymy and equivalence | met at b51, under Amendments 7–8 |
| O4 hierarchy | 2-hop transitivity met; held-out direct edges stalled at 0.76 against 0.90 |
| O5 polysemy | not reached |

**What is preserved and sealed:**
- `q1_b100` remains the canonical network, unmodified (digest verified at every boundary).
- The developed lineage state is saved as `state/anlu_o_b068`, **not promoted**.
- The sealed test splits were never generated for evaluation or read.

## 1. What the learner now has

All values are dev, without the scaffold, at b68, against the parent at b0.

| Competence | Measure | b0 | b68 |
|---|---|---|---|
| Lexical identity | a word in an unseen sentence retrieves its own entry among 1,206 words | 0.34 | **1.00** |
| Functional type, isolated word | type ∈ the word's type set | 0.56 (majority) | **1.00** |
| Functional type, in context | against the teacher, including 34% words outside the dictionary | 0.28 | 0.89 |
| Definitions | definition → its headword among 1,206 words (an association: C-shuffle also reaches 0.94, §5) | 0.00 | **0.99** |
| Equivalence | synonym substitution judged meaning-preserving against a same-type non-synonym (never trained; surface baseline 0.50) | 0.53 | **0.83** (in-dictionary) / 0.75 (all) |
| Synonymy, held out | partner in the top-10 of 1,206 words: dominant sense / minor sense | 0.07 / 0.03 | **0.79** / 0.38 |
| Hierarchy, held-out direct edges | AUC against reversed and random | 0.50 | 0.76 |
| Hierarchy, 2-hop (never trained) | AUC | 0.50 | **0.86** |
| Hierarchy at word level (only definition-level trained) | AUC | 0.50 | 0.64 |
| Sense in unseen context | correct sense among the word's senses (MFS 0.39, chance 0.32) | 0.31 | 0.31 |

## 2. Evidence that the concepts are used, not merely decodable

**Causal interventions on definitions (dev; CI1 n = 62):**
- **Genus ablation:** zeroing the word that names a definition's category lowers its is-a score
  for the true parent by −0.25, while zeroing a random content word gives −0.02. It also lowers
  the definition→headword match about 1.3–2 times as much as a random word, from O2 onward.
- **Genus substitution (CI2):** replacing the genus word with a word for another concept moves the
  predicted parent toward that concept by +0.39, against +0.10 for a random word. Both effects
  grow throughout O4. **The learner reads category membership from the definition's genus word,
  and an edit to that word changes the concept as predicted.**

**Reuse without teaching:**
- **Synonymy from definitions alone.** Before any synonym objective (b33), held-out synonyms reach
  0.27 top-10 (0.05 at the parent), and synonym distance is 0.48 against 0.97 for random words.
  **The C-shuffle control (§5) shows that most of this is structural.** Synonyms share a
  definition target, and with shuffled definitions they still reach 0.21. About a quarter
  depends on definition content (paired z = 3.2).
- **Equivalence never trained.** The paraphrase contrast rises from 0.53 to 0.88 in-dictionary
  with no objective on it. The C-shuffle learner rises nearly as far (0.81), so this is word-level
  synonymy carried into sentences, not comprehension of the definition.
- **Transitivity never trained.** 2-hop is-a reaches 0.86, above the trained relation's held-out
  direct edges (0.76).
- **Definition level → word level.** Is-a scored on isolated words reaches 0.64 while only
  definitions are trained.
- **Routes converge.** A concept's definition and its word (cosine 0.83), and a word in context
  and its sense's definition (0.72), reach the same region. At b0 these were −0.09.

**Accessibility:**
- The S3 rule removed the synonym and equivalence objectives entirely at b56. Twelve boundaries
  later, dominant-sense synonymy is 0.79 and the contrast 0.83.
- Definitions, at replay weight 0.5, kept rising to 0.99 through O3 and O4.

**Earlier substages are reused, not overwritten:** O3 *raised* G2a (0.81 → 0.93), and O4 raised it
further.

## 3. What failed or is not established

1. **Held-out direct is-a stalls (0.76; criterion 0.90).** The diagnosis at b68:

   | Edges | AUC |
   |---|---|
   | training | 0.995 (memorized) |
   | parent named in the child's definition | 0.74 |
   | parent not named | 0.75 |
   | parent already a trained category | **0.84** |
   | parent never a trained category | **0.64** |

   The bilinear relation map learned *which concepts are categories* plus the trained edges, and
   does not generalize to unseen categories. The definition reader does use the genus (§2); the
   bottleneck is the relation map.
2. **Contextual discrimination has not started.** G5 stays at chance (0.30–0.36) throughout.
   - Contextual representations are dominated by word identity: same-sense distance 0.105 and
     different-sense distance 0.141, against 0.27 / 0.36 at b0.
   - L_id, the identity objective, pulls a word in context onto its isolated entry. That serves
     O1 but works against O5.
   - The trunk sees only ±3 tokens.
   - Minor-sense synonymy (0.38) depends on the same competence.
3. **Types are decodable but have no separate causal role.** Ablating the type subspace (the
   between-class directions) degrades type no more than ablating a variance-matched subspace,
   and both destroy identity. The trunk represents type and identity in the same few dominant
   directions (effective rank of h is low). Contextual type stays at 0.88–0.89 after O1: it
   passed G1 once (0.9001 at b16) and has not held since.
4. **The scaffold was never withdrawn.** ρ stayed 0.5, because G1 did not hold unscaffolded after
   b16 (G1c 0.86–0.89). The scaffolded and unscaffolded values of every *other* gate coincide
   (within 0.02) from O2 on, so the learner no longer depends on it outside typing. But the
   registered withdrawal never happened.
5. **Procedural competence is reduced.**
   - G fell 197 → 164 (b4), then recovered under protection to 196–199.
   - C/D (novel constructions) ended at 58/52, against the parent's 127/130.
   - Incumbent decisions stayed 1.000 throughout.

   The ontology and the procedural language compete in a 128-unit trunk.

## 4. Gate changes, with the original readings

Eight amendments were registered, each before the boundary it affected. **What the originally
registered measures read at b68:**

| Gate | As registered | Amended | b68: registered / amended |
|---|---|---|---|
| G1 | ρ = 1 until unscaffolded G1 | ρ₀ = 0.5 (Am. 2); withdrawal comparison excludes the type gates (Am. 6) | G1c 0.888, failing in both |
| G2b / G3b | paraphrase → concept retrieval | contrast against a same-type non-synonym (Am. 1: retrieval was 0.80 at the untrained parent); scored over the taught dictionary (Am. 8) | retrieval 0.95 / contrast 0.83 (all items 0.75) |
| G3a | held-out synonyms, all | dominant-sense pairs for O3; minor-sense pairs moved to G5 (Am. 7) | 0.61 / 0.79 (minor 0.38) |
| CI3 | LDA subspace | between-class subspace plus a variance-matched control (Am. 3: the LDA ablation removed nothing) | — |

**O3 timing under different gate versions:**
- Under the gates as first registered (G3a over all pairs ≥ 0.60; G3b as retrieval, 0.95), O3
  would have passed only around b62–b66, when overall G3a reached 0.60.
- Under Amendment 1's contrast scored over all items (0.75 < 0.80), O3 would not have passed at
  all.
- The O3 advance at b51 depends on Amendments 7–8.

Amendments 2, 4 and 5 changed training:
- the scaffold rate;
- replay 16 → 32 → 64;
- block-local protection from b6.

The first attempt (b1–b2, 50 updates, ρ = 1) is rejected and reported (`results/attempt1/`).

**Assessment of the amendments:**
- Amendments 1, 3, 7 and 8 corrected instruments or gates that, as registered, measured something
  else: string overlap, an empty subspace, a later substage's competence, untaught words. Each
  correction was diagnosed on dev before use.
- I recognize the pattern risk in repeatedly amending gates that block. That is why every original
  reading is reported above.

## 5. Controls

Both controls ran the identical procedure, the same advancement rules and amendments, to b59.
- **C-shuffle:** definitions permuted among concepts of the same POS, with paraphrases moving with
  their definition. The lexicon, synonym sets, edges and contexts are the true ones; only the
  definition *content* attached to each concept is wrong.
- **C-frozen:** E, W1 and b1 frozen; only the new heads train.

All values are dev and unscaffolded.

| Gate | b33: canonical / shuffle / frozen | b59: canonical / shuffle / frozen |
|---|---|---|
| stage | O2 / O2 / O1 | O4 / O4 / O1 |
| G1b type, isolated word | 0.98 / 0.98 / 0.59 | 0.99 / 0.99 / 0.60 |
| G1c type, in context | 0.87 / 0.86 / 0.62 | 0.88 / 0.88 / 0.64 |
| G2a definition → headword | 0.81 / 0.71 / 0.00 | 0.97 / 0.94 / 0.00 |
| G3a synonymy, all (registered) | 0.27 / 0.21 / 0.05 | 0.58 / 0.57 / 0.05 |
| G3a_dom | 0.36 / 0.30 / 0.07 | 0.77 / 0.75 / 0.07 |
| G3b paraphrase contrast | 0.67 / 0.66 / 0.53 | 0.84 / 0.81 / 0.53 |
| G4a / G4b hierarchy | — | 0.74 / 0.85 vs shuffle 0.60 / 0.70 |
| word-level is-a AUC | — | 0.63 / 0.54 / — |
| C / D / G | 70/66/187 · 81/87/190 · 145/145/199 | 63/59/197 · 29/29/200 · 142/141/200 |

The canonical b33 G3a_dom is a re-score of the saved b33 state with the Amendment 7 split. That
gate did not exist when b33 ran.

**C-shuffle: most of Stage O does not depend on what the definitions say.**
- The shuffled learner passed every gate the canonical learner passed, and *sooner*:
  - O3 at b43 against b51;
  - O4 from b44 against b52.
- **G2a is satisfied by an arbitrary pairing.** It scores the dictionary's own definitions, so it
  measures a learned association between a definition and a word, not comprehension of the
  definition. G2a 0.94 with wrong definitions shows that.
- **Synonymy is mostly structural.** Synonyms share a concept, and therefore share whatever
  definition that concept carries, true or shuffled. Mapping both words to one target makes them
  neighbours.
  - The definition-content contribution, paired over the same 558 dev queries (McNemar):
    - G3a, all queries: 0.27 against 0.21, discordant 79 / 44, z = 3.2;
    - dominant-sense queries: 0.36 against 0.30, z = 1.8;
    - at b25: 0.20 against 0.14, z = 3.1.
  - Of the gain over the parent at b33 (0.05 → 0.27), about a quarter depends on definition
    content.
- **The paraphrase contrast (G3b) does not need correct definitions** (0.81 against 0.84). It
  tests whether a synonym substitution changes the definition encoding less than a non-synonym
  substitution, which is word-level synonymy again.
- **Hierarchy is the competence that depends on definition content.**
  - At matched time in O4 (7 boundaries after entry), direct edges are 0.74 canonical against
    0.58 shuffled, and 2-hop 0.85 against 0.66.
  - At b59 the shuffled learner has had twice as long in O4 and still trails: 0.60 / 0.70.
  - Word-level is-a: 0.63 against 0.54.
  - The genus interventions (CI1/CI2) cannot be compared: with shuffled definitions, only 5 dev
    definitions still name their parent (n = 62 canonical).
- The shuffled learner lost more procedural competence: C/D 29/29 against 63/59.

**C-frozen: the trunk must change, and the scaffold hides that.**
- With the frozen trunk the new heads read identity (G1a 0.98) but not type, unscaffolded: G1b
  0.60 against 0.99.
- *With* the scaffold the frozen learner types perfectly (G1b 1.00, G1c 1.00). The type heads
  then read the scaffold input rather than anything in h.
- G1 never held unscaffolded, so C-frozen stayed in O1, and its stall rule fired at b59 on G1.
- It never trained definitions, synonymy or hierarchy. Its failures on G2–G5 (G2a 0.00, G3a
  0.05, G5 0.27) are therefore **true but uninformative**: they come from the curriculum gate,
  not from a demonstrated inability.
- Procedural competence is fully preserved (C/D 142/141, G 200): the cost in §3.5 comes from
  trunk change.

## 6. Predictions

| | Prediction | Result |
|---|---|---|
| O-P1 | G1 within 8 boundaries; types internalized, with a type-subspace causal effect beyond random | **Partly.** G1 took 16 boundaries (amended run). Types are internalized as decodable, and the type-subspace effect exceeds random **but not a variance-matched control** |
| O-P2 | G2a reachable; G2b harder and the first stall candidate | **Partly.** G2a was reached (0.81 at b33, 0.99 later). G2b passed with G2a; the first stall was G4a |
| O-P3 | before O3, G3a above C-shuffle (synonymy partly from definitions) | **Met, and "partly" is the operative word.** b33: 0.27 against 0.21, paired z = 3.2. About a quarter of the pre-O3 synonymy depends on definition content; the rest comes from synonyms sharing a definition target (§5) |
| O-P4 | G4a holds; G4b stays below G4a | **Not met.** G4a stalled at 0.76, and 2-hop (0.86) exceeds direct |
| O-P5 | G5 hardest; may stall (±3 window) | Not reached. G5 is at chance throughout, consistent with the prediction but untested |
| O-P6 | C-frozen fails G2b, G3 and G5 widely | **Met, but uninformative as registered.** C-frozen never left O1: unscaffolded type stayed at 0.60, against 1.00 with the scaffold. It was never trained on what G2–G5 measure. What it does show is that internalizing type needs trunk change (§5) |
| O-P7 | G ≥ 190, incumbent ≥ 0.95, C/D may fall | **Partly.** Incumbent 1.000. G fell to 164 and recovered to 196–199 only under protection. C/D fell (58/52) |

## 7. Expenditure (canonical run, through b68)

| Quantity | Amount |
|---|---|
| Updates | 1,700, plus 50 in the rejected attempt |
| Ontology items | 401,600, plus 6,400 in the attempt |
| Replay sentences | 106,400, plus 800 in the attempt |
| Protection | block-local projection on 1,575 updates; discovery reused from C5 (1.81M passes, counted once) |
| Researcher interventions | 8 amendments, 1 rejected attempt, 1 worker restart (b35 re-run deterministically from b34), 4 dev diagnoses |
| Evaluation | 69 boundary measurements (gates scaffolded and unscaffolded, geometry, CI1–CI4, the q1 preservation panel) |

## 8. Answer to the directive, and the next step

The directive asked for a learner that **understands and uses concepts** rather than parsing
familiar instructions. Stage O establishes the first part of that on 1,210 concepts:
- words have identity and type;
- definitions are associated with their headwords;
- synonymy and equivalence emerge and survive the removal of their objectives;
- the hierarchy is read causally from the genus word and is transitive beyond training.

**The controls narrow this (§5).** A learner given *wrong* definitions passes O1–O3 sooner, so
those gates certify association and structure rather than comprehension of definitions.
- **Definition content matters to the hierarchy:** 0.74 / 0.85 against 0.58 / 0.66 at matched
  time.
- **Its causal use is shown by the genus interventions.**
- **It matters, modestly, to synonymy:** about a quarter of the pre-O3 effect.

Comprehension of definitions is therefore demonstrated where the task needs the definition's
content, in the hierarchy, and is otherwise untested by the Stage O gates. A content-sensitive O2
gate would score held-out *new* definitions, never trained, for each headword. That belongs with
Amendment 9.

It does **not** yet establish:
- generalizable hierarchy to unseen categories;
- any contextual sense discrimination.

Without the second, the learner cannot use a concept that a word only sometimes names. That is the
precondition for composition (Stage C), so **the curriculum does not advance to Stage C, and no
meta-learning.**

**Proposed Amendment 9 (not executed; for your decision):**
1. **O4.** Replace the free bilinear map with a definition-grounded is-a score: the child's
   definition concept against the *word* representation of the candidate parent, with R
   low-rank (rank 8). Train on T1 ∪ the T2 edges, so that categories are not memorized
   individually.
2. **O5 preparation.**
   - Relax L_id to the *dominant* sense only.
   - Add the registered context-window growth (K 3 → 6, function-preserving: zero rows in W1).
   - The trunk's 128 units are shared with the procedural language, which is losing C/D. A
     function-preserving widening of H (zero-initialized new units) is the capacity amendment
     pre-identified in the registration.
3. **A content-sensitive definition gate (G2c):** for each core headword, match a held-out
   definition never trained, written from the WordNet example sentences and hypernym gloss. It is
   validated against C-shuffle, which should fail it.
4. **Re-test** with G4 and G2c under the same criteria, and enter O5 only when both hold.
