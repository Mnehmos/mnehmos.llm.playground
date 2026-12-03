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
| Definitions | definition → its headword among 1,206 words | 0.00 | **0.99** |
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
  The C-shuffle control (§5) tests whether this comes from the dictionary's content.
- **Equivalence never trained.** The paraphrase contrast rises from 0.53 to 0.88 in-dictionary
  with no objective on it.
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

*(filled in from `results/shuffle` and `results/frozen` at matched boundaries)*

## 6. Predictions

| | Prediction | Result |
|---|---|---|
| O-P1 | G1 within 8 boundaries; types internalized, with a type-subspace causal effect beyond random | **Partly.** G1 took 16 boundaries (amended run). Types are internalized as decodable, and the type-subspace effect exceeds random **but not a variance-matched control** |
| O-P2 | G2a reachable; G2b harder and the first stall candidate | **Partly.** G2a was reached (0.81 at b33, 0.99 later). G2b passed with G2a; the first stall was G4a |
| O-P3 | before O3, G3a above C-shuffle (synonymy partly from definitions) | §5 |
| O-P4 | G4a holds; G4b stays below G4a | **Not met.** G4a stalled at 0.76, and 2-hop (0.86) exceeds direct |
| O-P5 | G5 hardest; may stall (±3 window) | Not reached. G5 is at chance throughout, consistent with the prediction but untested |
| O-P6 | C-frozen fails G2b, G3 and G5 widely | §5 |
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
- definitions are read *as* the concepts they define;
- synonymy and equivalence emerge from definitions and survive the removal of their objectives;
- the hierarchy is read causally from the genus word and is transitive beyond training.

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
3. **Re-test** with G4 under the same criteria, and enter O5 only when G4 holds.
