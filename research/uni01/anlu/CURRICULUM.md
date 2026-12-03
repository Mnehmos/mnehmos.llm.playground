# UNI01-ANLU — The developmental language curriculum

*Written 2026-12-03, in response to the directive to return to the ANLU curriculum of the
Foundation Specification and of Pedagogy as Training Alternatives v3.0.*

## 0. Why this replaces the Q-series language work

Q0–Q3 taught the learner a single synthetic instruction language: define, revise, query and forget
arithmetic procedures. They then repaired its failures on held-out constructions.

Q3 isolated what failed: **the learner had no representation of what words mean**. Its K-membership
"confound" was a construction failure, and argument order did not transfer. Its "concepts" were
role labels attached to positions in familiar frames.

Language acquisition was being treated as sentence classification, and the obstruction was being
patched benchmark by benchmark. The ANLU curriculum puts the missing foundation first: a lexicon
whose entries have identity, definitions, functional types and relations, before composition and
use.

## 1. Sources and their status

**The original documents are not in this repository.** They are:
- *ANLU: Typed Token Embeddings as Structural Priors for Language Model Pre-Training*, Foundation
  Specification, Feb 2026;
- *ANLU & Pedagogy as Training Alternatives v3.0*.

This curriculum is reconstructed from the faithful summaries in `research/nri/docs/02` and `07`,
which were written against the full texts, and from the directive. The elements taken from those
sources are:

| Source element | Use here |
|---|---|
| Curriculum crescendo: dictionaries → textbooks → literature → internet, with phase transitions gated on probes | Stages O → C → P → N, advanced only by demonstrated competence (§3) |
| Whole-word tokenization; compound units and multi-word terms as one token | Dictionary headwords are whole tokens, including compounds (`body_of_water`). The learner's character n-gram encoder is kept, so spelling stays visible |
| Typed embeddings `e = c + t + p` as a soft prior; types are contextual (Principle 2) | Type scaffold: a learned type vector added to the token input, using the contextual type |
| Types are present in training and not needed at inference; the mechanism is an auxiliary type-prediction objective | The scaffold is withdrawn on a competence schedule. Gates are always measured **without** it |
| Self-typing from dictionaries; rule-based typing; a teacher labels the data | Headword types come from the dictionary (sense POS), closed-class types from rules, and contextual types from a teacher tagger |
| Six-layer type schema (closed class, open class, rhetorical, quantitative, domain, cognitive) | Stage O uses the closed, open and quantitative layers (14 types). Rhetorical types enter in Stage P; domain and cognitive types enter in Stage C, where the UNI01 procedure language is re-grounded |
| Risk 4: polysemy; Risk 7: the curriculum may not matter | Polysemy is in Stage O from the start: 745 of the 800 most frequent lemmas have ≥ 2 frequent senses. Two controls (shuffled dictionary; frozen trunk) test whether the curriculum is what produces the competence |

The NRI results (docs 06, 08 and 09) also constrain the design:
- input-side types alone do not survive into the network, and an auxiliary objective is the
  working internalization mechanism;
- interchange interventions are the strongest structural prior found;
- **every claim of acquired structure must be causal, not only decodable.**

## 2. The learner

The canonical network is **preserved and developed**, not replaced.
- Stage O starts from `q1_b100` (digest `85439fbb…`); that checkpoint is never modified.
- Development continues the single lineage under new state names (`anlu_o_bNNN`).
- New machinery is inserted function-preservingly, as in Q1. These are new output heads whose
  initialization leaves every existing output unchanged:
  - a concept head;
  - a definition-reading head;
  - an is-a relation map;
  - an auxiliary type head;
  - a zero-initialized type-scaffold input.
- The procedural competence the learner already has (dev C/D/G episodes, incumbent decisions) is
  measured at every boundary and kept by interleaved replay. It is a reported constraint, not the
  objective.

## 3. Stages

Every stage has substages, each with a **competence gate** measured on dev and without scaffolds.

**Advancement rule:**
- A substage begins only when the previous gate holds.
- A stage ends only when all of its gates hold **at the same boundary**, so earlier concepts remain
  accessible.
- Training duration never advances the curriculum. A gate that does not move for 8 boundaries
  stops the stage, and the next step is an amendment (diagnosis, or capacity growth). The learner
  is never advanced past it.

### Stage O — Ontology (the dictionary)

| Substage | Competence | What establishes it |
|---|---|---|
| O1 lexical identity and functional type | Each word has a stable identity, recognized in any context; its functional type is known in isolation and in context | contextual occurrence → headword retrieval; type accuracy, isolated and contextual |
| O2 definitions | A definition is understood as the concept it defines | definition → word and word → definition retrieval; paraphrased definitions |
| O3 synonymy and conceptual equivalence | Different forms (word, synonym, definition, paraphrase) reach the same concept | held-out synonym pairs; paraphrase → concept |
| O4 hierarchy | Concepts are organized by is-a; inheritance is transitive | held-out is-a edges; 2-hop pairs never trained; reversed-edge negatives (asymmetry) |
| O5 polysemy and contextual discrimination | One word, several concepts; context selects the concept | sense selection in unseen contexts, against the most-frequent-sense baseline |

The dictionary grows in tiers (T1 300, T2 800, T3 1,500 core lemmas, each with its genus concepts
and the closed-class lexicon). A tier is entered once Stage O is complete on the previous one. The
rate of acquisition on a new tier, against T1, measures whether earlier learning is reused.

### Stage C — Composition (textbook register; registered when Stage O completes)

- C1 modification: genus + differentia → concept ("young dog" → puppy).
- C2 predicate–argument structure: who does what to whom, across word orders and frames.
  This is where the Q3 argument-order failure is addressed **from meaning, not from frames**.
- C3 quantity and operation: number words and operations as concepts with definitions. The UNI01
  procedure language is re-grounded: "multiply" is a verb whose definition the learner can read.
- C4 definitional composition: reading a new word's definition and using the word immediately
  (fast mapping).

### Stage P — Pragmatics (literature register)

- P1 speech acts and intent (define, ask, revise, retract) as concepts, not labels.
- P2 reference and coreference across sentences.
- P3 presupposition and implicature.
- P4 the rhetorical type layer.

### Stage N — Natural conversation

Grounded dialogue that uses acquired concepts, with generation. Generation requires an output
pathway the current reader lacks, so N is preceded by a registered architecture extension.

## 4. Scaffolding and its withdrawal

| Scaffold | Form | Withdrawn when |
|---|---|---|
| S1 type input | A learned type vector added to the token embedding, using the teacher's contextual type, present with probability ρ | After G1 is met, ρ halves at each boundary at which the unscaffolded competence stays within 0.02 of the scaffolded one. It reaches 0 after 5 halvings (then set to 0) |
| S2 type supervision | Auxiliary type-prediction loss, weight λ | λ follows ρ. Type information must remain decodable, and causally used (CI3), after λ = 0 |
| S3 relation supervision | Explicit relation objectives (synonym, is-a, sense) | A relation's explicit objective is dropped to replay weight (0.25) once its gate holds for 2 consecutive boundaries. It is removed if the gate still holds after 4 more |

**Gates are always measured with S1 off.** A competence that exists only while the scaffold is
present is not counted.

## 5. Supervision, geometry and causality (every 25 updates)

At every boundary I inspect and log in `SUPERVISION.md`:
1. **Gate panel:** every gate, including gates not yet trained, so zero-shot emergence and
   accessibility are visible.
2. **Geometry, every quantity separately and never as a ratio alone:**
   - synonym, hypernym and unrelated pair distances;
   - same-word different-sense and same-sense contextual distances;
   - representation scale;
   - effective rank;
   - type decodability.
3. **Causal interventions:**
   - CI1: ablating the genus word of a definition, against ablating a random word;
   - CI2: substituting the genus word;
   - CI3: ablating the type subspace, against a random subspace;
   - CI4: ablating a context word in sense selection.
4. **Reuse:** synonymy emerging from definitions before it is trained; word-level is-a learned only
   at definition level; route agreement (word, definition and context reaching one concept);
   acquisition rate on new tiers.
5. **Preservation:** dev C/D/G and incumbent decisions.
6. **A decision:** continue, advance, withdraw a scaffold, or stop and amend.

## 6. What would count as success

The directive's objective is a learner that **understands and uses concepts**. Operationally, for
one concept reached by every route available:
- the word, its definition, its synonyms and its contexts converge on it (O1–O3, O5);
- it sits in a hierarchy whose inferences go beyond what was trained (O4, 2-hop);
- interventions on the parts of a definition change the concept in the predicted way (CI1, CI2);
- it is reused in later learning without being retaught: synonymy from definitions, faster
  acquisition of new tiers, and composition in Stage C.
