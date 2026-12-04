# UNI01-ANLU Amendment 9 (revised): registration

*Registered before any run. Authorized by the owner with revisions after Stage O. Amendments to
this registration will be numbered A9.1, A9.2, … and registered before the boundary they affect.*

## 0. Scope and preserved states

- `q1_b100` stays the canonical parent, unmodified; its digest is checked at every boundary.
- `anlu_o_b068`, the Stage O lineage at b68, is the experimental developmental checkpoint every arm
  starts from (`.tmp/canonical/b68.pkl`, digest of `state/anlu_o_b068` recorded in Stage O).
- No new canonical network is established. Every promoted modification is qualified
  independently (§5) before it joins the lineage. Every boundary state is kept.
- The sealed test splits (Stage O and the v2 additions in `SEALED.json`) are not generated for
  evaluation and not read.
- No meta-learning and no C6.

**Objective.** Reusable conceptual representations, not associations between words and
definitions. The eventual objective is **grounded conversational generation using acquired,
reusable concepts**. Dictionary retrieval and hierarchy benchmarks are instruments on the way to
it. They do not substitute for it, and no stage is declared complete on them alone.

## 1. The original ANLU papers

**Recovery was attempted and failed in this session.**
- The papers are not in this repository or its history.
- A code search of the owner's GitHub repositories found nothing.
- A public web search found nothing.
- The Gmail connector needs re-authentication.
- The Drive connector offers no file search here.

`research/nri/docs/02_anlu_comparison.md` records that they were read in full in an earlier session
(2026-11-22). Its direct quotations are the only primary text available:
- *ANLU: Typed Token Embeddings as Structural Priors for Language Model Pre-Training. Foundation
  Specification*;
- *ANLU & Pedagogy as Training Alternatives v3.0*.

The elements this amendment uses, with their source:

| ANLU element | Source in this repository | Use here |
|---|---|---|
| Crescendo: dictionaries → textbooks → literature → internet, with probe-gated phase transitions | doc 02 §2.1 | Advance by competence; T1 → T2 dictionary; SemCor as the first "textbook-like" running text |
| Typed embeddings `e = c + t + p`; types present in training, not required at inference, internalized through "an auxiliary type prediction objective" | doc 02 §2.1, quoting both papers | The type scaffold (Ty) is temporary; every measure is taken without it; withdrawal is tied to unscaffolded competence (§6.3) |
| "Polysemy is kept through context-dependent typing" (Component 1); polysemy listed as Risk 4 | doc 02 §2.1 | Polysemy introduced immediately; contextual interpretation separated from lexical identity (I1, I5) |
| Self-typing from dictionaries, rule-based typing, a teacher tagger | doc 02 §2.1 | Teacher types from the perceptron tagger on every text, as in Stage O |
| Claim 2: recall, novel composition and structural incoherence have distinct geometric signatures | doc 02 §2.1 | A secondary analysis at phase-2 block ends (§6.6), not a gate |
| Measurement 6: type retention at inference | doc 02 §2.1 | G1b / G1c, always unscaffolded |

**Request to the owner:** please add the original documents to the repository (suggested:
`research/anlu/papers/`). When they arrive, this registration will be checked against them, and
any conflict will be registered as an amendment before the next boundary.

## 2. Representational factorization

Five levels are kept separate in the design and measured separately:

| Level | Representation | Read by |
|---|---|---|
| Lexical identity | the identity head on a token (Wl under I5, else Wz) against the isolated word | G1a |
| Conceptual identity | a concept = its definition encoding (Wd); a held-out concept = its word | G2a, Q1, the relation module |
| Contextual interpretation | Wz on a token in context, compared with the concepts of the word's senses | Q2, Q6a, Q8 |
| Functional typing | Wy on h; the Ty scaffold at input is temporary | G1b, G1c |
| Conceptual relationships | relation maps over concept representations: is-a, antonymy, part-of, attribute | G4, Q3, Q5, Q7, Q8 |

**No contextual representation is pulled toward a word's dominant sense.** Under I1 the identity
objective accepts any of the word's senses. Under I5 identity moves to its own head.

## 3. Data: dictionary v2 (`lexicon2.py`, `data/dictionary2.json`)

**Source.** Tier T2 of the same WordNet 3.0 build: 2,461 words and 2,835 concepts, against 1,206 and
1,210 in T1.

**Split consistency.** Relation instances keep their per-item hash split:
- every T1 dev item that exists in T2 is still dev;
- no T1 dev item is T2 train, and none the other way round (checked).

**Additions:**

| Set | Train | Dev | Test (sealed) |
|---|---|---|---|
| SemCor sentences with sense-tagged dictionary words | 19,749 | 4,206 | 4,120 |
| Held-out definitions (HD): 30 % of the concepts new in T2, never trained | — | 254 | 251 |
| Antonyms (extended through adjective similar-to) | 73 | 26 | 29 |
| Part-of (meronymy / holonymy) | 56 | 17 | 11 |
| Attributes | 35 | 8 | 9 |
| Inherited part-of, inferred through a train is-a edge, never trained | — | 14 | 17 |
| Compositions: two-word WordNet compounds outside the dictionary | — | 462 | 450 |
| Counterfactual sense transfer | — | 4,556 | 4,467 |

**Held-out definitions.** An HD concept's definition never enters any objective: definitions,
types, equivalence, relations, sense candidates or the conventional text. Its words are learned
only from contexts, synonyms and relations in which the concept enters as its word.

**Counterfactual sense transfer.** A SemCor dev occurrence of lemma u, tagged with concept s, has u
replaced by a different polysemous dictionary word w that also has sense s. The correct reading is
s, in a context w never had.

**Small sets.** The antonym, part-of, attribute and inherited sets are small. They are reported with
their n and are diagnostic only: no gate rests on them.

## 4. Qualification instruments (`a9qual.py`)

**Conditions for every measure:**
- dev data only;
- no type scaffold, no sense tags at input;
- scored against the **true** dictionary, also for the C-shuffle control.

| Id | Measure | What it separates |
|---|---|---|
| G1a / G1b / G1c | identity of a word in unseen sentences; type of an isolated word; type in context | — |
| G2a | trained definition → headword among all words (T1 / T2-new reported separately) | association, when compared with C-shuffle scored on true definitions |
| **Q1** | **unseen definitions**: HD definition → its headword among 2,461 words (MRR, top-10; chance MRR 0.003). "Pure": HD concepts whose words have no other trained sense | comprehension vs association |
| G3a_dom | held-out synonyms, top-10 | — |
| G4a / **G4b** | held-out direct is-a; **2-hop transitivity** (never trained); AUC against reversed and random | — |
| **Q2** | **contextual sense selection**, SemCor dev: accuracy, the most-frequent-sense baseline (from SemCor train), and accuracy on minor-sense items | context use vs dominance |
| **Q3** | **inferred properties**: inherited part-of (never trained), with direct part, attribute and antonym facts | inference through the hierarchy |
| **Q5** | **reversed relationships**: forward > reverse for is-a and part-of; antonym symmetry | direction, not association |
| **Q6a** | **counterfactual sense transfer**: accuracy, minor-sense accuracy | context use in an unfamiliar combination |
| **Q6b** | context ablation: the decision flips when every token but the target is zeroed (correct minor-sense and correct MFS items) | whether context *causes* the decision |
| **Q6c** | definition counterfactuals: genus ablation, and genus substitution (the is-a decision follows the substituted category) | causal use of definition content |
| **Q7** | **unfamiliar compositions** "m h": is-a(phrase, head) against random; headedness ("m h" vs "h m"); head over modifier | composition |
| **Q8** | **downstream causal participation**: a token in context feeds the is-a map; correct if is-a(token, parent of the gold sense) > is-a(token, parent of another sense). Token vs isolated word vs context-ablated, on minor-sense items | whether the contextual concept participates in correct computation |
| geometry | same- vs different-sense token distance, effective ranks, token-to-own-word cosine | secondary only |
| preservation | the q1 panel: C / D / G episodes, incumbent decisions | — |

### 4.1 Validation on Stage O checkpoints, before registration

Stage O b59 states, all scored against the true dictionary. Saved in
`results/a9_instrument_validation.json`.

| Measure | canonical | C-shuffle | C-frozen | parent (b0) |
|---|---|---|---|---|
| G2a on T1, true definitions | **0.925** | 0.012 | 0.000 | 0.001 |
| Q1 unseen definitions, MRR | 0.016 | 0.007 | 0.003 | 0.004 |
| G4a T1 / G4b | 0.71 / 0.69 | 0.49 / 0.51 | 0.50 / 0.50 | 0.50 / 0.50 |
| Q6c genus ablation (vs random word) | −0.69 (−0.06) | −0.02 (−0.13) | 0 | 0 |
| Q6c substitution follows | **0.79** | 0.51 | — | — |
| G3a_dom T1 | 0.69 | 0.61 | 0.06 | 0.06 |
| Q2 sense, minor-sense items | 0.37 | 0.32 | 0.32 | 0.28 |
| Q7 headedness | 0.50 | 0.53 | — | — |

**What the validation shows:**
- Scored against true definitions, G2a, Q1, G4 and Q6c separate the correctly taught learner from
  the shuffled one.
- Synonymy separates only weakly.
- Neither learner has contextual sense or composition.
- At `anlu_o_b068`, SemCor sense selection is 0.34 against a most-frequent-sense baseline of 0.73.

**Excluded machinery check.** Two boundaries of one arm and b0 of another were run with a
throwaway seed (99) to check the machinery and timing. They were deleted unread except for
timing and the function-preservation check, and are excluded from all results.

## 5. Phase 1: intervention screen

**Starting point and setup:**
- Every arm starts from `anlu_o_b068` and trains on the T2 dictionary v2 with **polysemy from the
  first update**.
- Budget: 16 boundaries of 25 updates (400 updates), 2 seeds per arm (0, 1), measured at every
  boundary.

| Arm | Change | Comparator |
|---|---|---|
| B | baseline: the b068 recipe on v2 (WordNet-example sense objective; token → isolated word identity; free 64×64 relation maps on definitions) | — |
| I1 | contextual concept representation: SemCor gold senses; identity accepts any sense | B |
| I2 | concept-conditioned relations: rank-8 maps; a concept enters as definition / word / sense-tagged token; sense-confound negatives; held-out concepts take part through their word | B |
| I6 | cumulative supervision and preservation: relational distillation of the b068 word and definition geometry on T1 | B |
| I1+I3 | wider receptive field: ±6 (zero-initialized outer weights) | I1 |
| I1+I4 | additional capacity: a 64-unit side trunk feeding only the ontology heads | I1 |
| I1+I5 | explicit structural factorization: lexical head Wl for identity, Wz for interpretation, orthogonality penalty (0.1) | I1 |

**Why I3–I5 are compared against I1.** I3, I4 and I5 answer questions about representing
context. With B's sense objective those questions cannot show.

**Recipe, identical in every arm:**
- ρ = 0.5 (the b068 value), fixed during the screen.
- Weights:

  | Objective | Weight |
  |---|---|
  | type, identity, synonymy, equivalence, antonym, part-of, attribute | 0.5 |
  | definitions, sense, is-a | 1.0 |
  | keep (I6) | 1.0 |
  | orthogonality (I5) | 0.1 |

- Replay: 64 canonical sentences per update.
- Block-local protection (Stage O Amendment 5).
- Adam, learning rate 3e-3.

**Matching and its exceptions:**
- Updates and replay are matched in every arm.
- Ontology items per update are matched, with two exceptions that belong to the interventions:
  - I6 adds 128 distillation items per update;
  - I2 can use relation facts that touch held-out concepts, through their words.
- Exposure is recorded per boundary (`cum_cost`).

### 5.1 Qualification criteria

**How an intervention qualifies:** at b16, averaged over both seeds, with both seeds showing the
effect in the same direction.

| Intervention | Target (over its comparator) |
|---|---|
| I1 | Q2 minor-sense accuracy +0.10, and Q6a minor-sense accuracy +0.05 |
| I2 | G4a +0.05, and Q8 token accuracy on minor-sense items +0.05 |
| I3 | Q2 or Q6a minor-sense accuracy +0.03 |
| I4 | any of Q2 minor, G4a, Q1 MRR ×10, G2a +0.03; or C+D +10 % |
| I5 | Q2 minor-sense accuracy +0.03 with G1a within 0.01 of the comparator |
| I6 | mean of G2a_T1, G3a_dom_T1, G4a_T1 +0.03, with no Q2 / Q6a / G4a loss over 0.03 |

**No-harm constraints, for every intervention:**
- retained G1a, G2a_T1, G3a_dom_T1 and G4a_T1 each no more than 0.05 below the comparator;
- G ≥ 190 and incumbent ≥ 0.95 at every boundary;
- C+D no more than 15 % below the comparator.

**Joining the lineage.** An intervention that meets its target and the constraints joins the
cumulative lineage. One that does not is reported and left out.

## 6. Phase 2: cumulative lineage, curriculum and controls

### 6.1 Arms

| Arm | Configuration |
|---|---|
| L | B plus every qualified intervention, from `anlu_o_b068`, seed 0 |
| C-shuffle | L, with training definitions permuted within POS (held-out definitions stay true and unseen) |
| C-frozen | L, with the trunk (E, W1, b1, W1x, W2, b2) frozen |
| C-conv | conventional training: masked-word prediction on the same text (headword: definition, WordNet contexts, SemCor sentences) with no labels of any kind; same updates and replay; sentences per update matched to L's multi-token encodings at its b1 |

**Configuration files:**
- The configurations are written to `results/a9/lineage_cfg.json` before phase 2 starts.
- The C-conv matching count is recorded there.

**Scoring.** All arms are scored against the true dictionary.

**Head-refit evaluation.** At every 16th boundary, each arm also gets a head-refit evaluation:
1. copy the state;
2. freeze the trunk;
3. train only the ontology heads for 100 updates on L's objectives and the true dictionary;
4. measure.

This compares what each trunk encodes, independent of its heads. It matters for C-conv, whose
definition and relation heads are otherwise untrained.

### 6.2 Stage O′ gates (competence, not duration)

All must hold at 2 consecutive boundaries.

| Competence | Gate |
|---|---|
| Identity and type | G1a ≥ 0.95, G1b ≥ 0.95, G1c ≥ 0.90 |
| Definitions | G2a ≥ 0.80 over all core concepts, **Q1 top-10 ≥ 0.15** |
| Senses | **Q2 accuracy ≥ MFS + 0.02, Q2 minor ≥ 0.50, Q6a minor ≥ 0.45** |
| Synonymy | G3a_dom ≥ 0.60 |
| Hierarchy | G4a ≥ 0.85, G4b ≥ 0.80, **Q8 token minor ≥ 0.65** |
| Causal use | Q6c substitution follows ≥ 0.75; Q6b flip on correct minor-sense items ≥ 0.50 |

**When O′ is met,** training stops. **Stage C (composition)** is registered as its own amendment,
with Q7 as its entry measure, and pragmatics and conversation follow it.

### 6.3 Scaffold withdrawal

- **Rule:** ρ halves after G1b ≥ 0.95 and G1c ≥ 0.90 hold unscaffolded at 2 consecutive
  boundaries, and reaches 0 at the fourth halving.
- **Measurement:** every measure is taken without the scaffold throughout.

### 6.4 Relation-objective withdrawal (S3, as in Stage O)

- **Withdrawal:** a relation objective drops to 0.25 when its gate has held for 2 boundaries, and
  to 0 after 6.
- **Accessibility check:** its gate continues to be measured after withdrawal.

### 6.5 Stall rule and length

- **Stall:** the O′ satisfaction score (mean over gates of min(1, value / criterion)) does not
  improve by 0.01 in 8 boundaries. On a stall: stop, diagnose, and register an amendment.
- **Length:** at most 60 boundaries in this session.

### 6.6 Supervision

**Every boundary (25 updates)** is inspected before the next runs. `SUPERVISION_A9.md` records:
- the gates and deficiencies;
- geometry;
- causal tests;
- any intervention, which is made only as a registered amendment.

**Block-end analyses, every 8 boundaries:**
- head refit (every 16th boundary);
- the ANLU Claim 2 geometric-signature analysis: known words vs novel compositions vs scrambled
  phrases.

**Expenditure:** recorded cumulatively.

## 7. Predictions (scored in the report)

- **A9-P1.** I1 qualifies. Contextual sense is learnable once the dominant-sense pull is removed
  and gold senses are taught.
- **A9-P2.** I2 qualifies on Q8, the sense-conditioned hierarchy, and less clearly on G4a.
- **A9-P3.** I3 qualifies: ±3 tokens is too narrow for sense.
- **A9-P4.** I4 does not qualify on the gates. It may protect C / D.
- **A9-P5.** I5 qualifies: identity and interpretation conflict in one head.
- **A9-P6.** I6 qualifies on retention, at a small cost to new learning.
- **A9-P7.** In phase 2, Q1 (unseen definitions) is the last gate to pass. C-shuffle fails Q1, G4
  and Q6c. C-conv after head refit learns synonymy-like geometry, but fails Q1, Q6c and Q8 by a
  wide margin. C-frozen fails sense selection.
- **A9-P8.** The procedural panel holds G ≥ 190 throughout. C / D do not recover without I4.

## 8. Amendment A9.1: coarse and fine sense distinctions

**When registered:** during the screen, after seed 0 of every arm reached b16 and before any arm's
seed 1 did. Seed-0 results are therefore known. Nothing below changes a registered value or a
registered screen decision; it adds readings and replaces the phase-2 sense gates before phase 2
starts.

### 8.1 Why

The seed-0 diagnosis (`SUPERVISION_A9.md`) found that no arm learns minor senses, not even on its
training sentences. Three learner-free and probe references on SemCor dev, taken on the shared
start `anlu_o_b068` and on the data alone:

| Reference | Overall | Minor-sense items |
|---|---|---|
| MFS (from SemCor train) | 0.711 | 0 by definition |
| kNN on context-word overlap, train sentences as memory | 0.728 | 0.297 |
| linear probe on the trunk's token state (train fit / dev) | — | 0.53–0.56 / 0.27–0.30 |
| b068 native choice | — | coarse 0.349, fine 0.286 |
| chance on coarse minor items (mean 1/k) | — | 0.321 |

Of 434 dev minor-sense items, 308 are **fine** distinctions: the gold sense and the MFS share a part
of speech and have WordNet path similarity ≥ 0.1. The training data have a median of 37 sentences
per word. Fine WordNet senses are beyond what these data support for any surface method tried, and
the registered Q2 minor ≥ 0.50 gate mixes a distinction that is learnable in principle (bank: shore
vs institution) with one that annotators themselves dispute.

### 8.2 Definition

A minor-sense item is **coarse** when the gold concept and the MFS concept differ in part of
speech, or their WordNet 3.0 path similarity is below 0.1. Otherwise it is **fine**. The split is
computed from WordNet alone, never from the learner.

### 8.3 New readings (added keys; no existing key changes)

For Q2, Q6a, G5 and Q8: `<prefix>_coarse_minor_acc`, `<prefix>_fine_minor_acc` and their counts
and Wilson intervals. Q2's ablation flip is also split by coarse and fine.

### 8.4 Phase-2 sense gates (replace §6.2's sense row)

| Competence | Gate |
|---|---|
| Senses | Q2 accuracy ≥ MFS − 0.02; **Q2 coarse minor ≥ 0.50; Q6a coarse minor ≥ 0.45** |
| Hierarchy | Q8 token on coarse minor items ≥ 0.65 (replaces Q8 token minor) |
| Causal use | Q6b flip on correct coarse minor items ≥ 0.50 |

Fine-sense accuracy is reported at every boundary and is not gated. These gates sit well above
every reference in §8.1 (kNN coarse ≈ 0.35), so they are not a relaxation in practice.

### 8.5 The screen

Its §5.1 decisions are taken on the registered readings, unchanged. Coarse-split rescoring of the
screen checkpoints is a **secondary analysis** and cannot qualify an intervention.

### 8.6 Not registered here

Two further interventions are under consideration and are not registered by A9.1:
- **I7, type-conditioned sense selection:** ANLU's "polysemy via context-dependent typing";
- **I8, a meaning-level context layer:** the token's sense is read from its neighbours' concept
  representations, not only from their surface n-grams.

Either would be registered, with its own criteria, before it runs.

## 9. Amendment A9.2: within-word sense contrast (I7) and sense-balanced sampling

**When registered:** during the screen, after seed 0 had finished and seed 1 was part-way through.
The diagnosis relies on seed-0 data only.

### 9.1 Diagnosis

`obj_sense` is a multi-positive InfoNCE over the union of every batch item's senses. That is about
250 candidates, of which about 3 are other senses of the item's own word. The gradient therefore
mostly separates *words*: the token moves toward any concept of its own word and away from other
words' concepts. The evaluation (`a9qual.choose`), however, chooses *among one word's senses*. This
mismatch accounts for what was observed at seed 0:
- sense loss stays high, yet the token drifts toward its word's identity (cosine 0.65 → 0.80);
- minor senses do not separate even on training items.

It also explains why gold SemCor contexts (I1) improve word identity and unseen-definition
retrieval rather than sense choice.

A second, separate cause applies to I1. SemCor's frequency imbalance pulls the choice toward the
MFS. In the A9.1 secondary rescoring at b16, seed 0, Q2 coarse minor accuracy is 0.46 in B (WordNet
examples) and 0.37 in I1 (SemCor).

### 9.2 Interventions

- **I7, within-word sense contrast.** The sense objective adds a second InfoNCE term per item,
  restricted to the item's own word's senses: candidates outside `senses_nh[w]` get zero
  probability. Weight 1, alongside the unchanged global term. This is the evaluation decision made
  into a training signal. Switch: `wsense`.
- **Sense-balanced sampling (bal), I1 only.** A SemCor item is drawn by choosing a polysemous word
  uniformly, then one of its senses attested in SemCor train uniformly, then a sentence with that
  word in that sense. Switch: `sbal`. Neither switch adds parameters.

### 9.3 Arms (2 seeds each, 16 boundaries, same recipe as §5)

| Arm | Configuration | Comparator |
|---|---|---|
| I7 | B + `wsense` | B |
| I1+I7 | I1 + `wsense` | I1 |
| I1+I7+bal | I1 + `wsense` + `sbal` | I1+I7 |

### 9.4 Qualification (mean of 2 seeds, same sign in both; §5.1 no-harm constraints apply)

| Arm | Target over comparator |
|---|---|
| I7 | Q2 coarse minor +0.05 **and** Q2 minor +0.03 |
| I1+I7 | Q2 coarse minor +0.05 **and** Q2 minor +0.03 |
| I1+I7+bal | Q2 coarse minor +0.05, with Q2 accuracy no more than 0.05 below the comparator |

Q6a coarse minor and Q8 token on coarse minor items are reported as secondary readings.

### 9.5 Predictions

- **A9-P9.** I7 qualifies in both forms. The token-to-own-word cosine falls below its comparator's.
- **A9-P10.** Balancing raises coarse minor accuracy and lowers overall Q2 accuracy toward chance on
  frequent words. It qualifies only if the loss stays within 0.05.
- **A9-P11.** Fine minor accuracy stays below 0.35 in every arm.

## 10. Amendment A9.3: the coarse-sense readings are mostly part-of-speech readings

**When registered:** at phase-2 b2–b4, after C-shuffle matched or exceeded L on the A9.1 coarse
readings. At b3, Q2 coarse is 0.494 against L's 0.443; Q6a coarse is 0.484 against 0.282.

**Finding.** Of the coarse minor-sense dev items, 92 of 125 in Q2 and 204 of 229 in Q6a are
coarse only because the gold sense's part of speech differs from the MFS's. A trunk that types the
token's part of speech from context, and a sense head that separates definitions by part of speech,
pass these items without any correct definition. C-shuffle permutes definitions *within* part of
speech and so keeps exactly this signal. The A9.1 coarse gate therefore does not separate semantic
from associative competence; the shuffle control exposed it, which is what controls are for.

**Changes.** None to the running phase-2 procedure: the registered stop rules and gates stay in
force. Added as post-hoc analyses on the phase-2 checkpoints, computed after the arms stop:
1. **Split readings:** Q2, Q6a and Q8 split into *cross-POS* and *same-POS* coarse items, and into
   fine items.
2. **Interpretive rule for the report:** a sense competence counts as semantic only where L exceeds
   C-shuffle on same-POS items, with intervals reported. Same-POS coarse items are few (about 33 in
   Q2), so this is reported as an estimate with its Wilson interval, not as a gate.
3. **Next-stage gate:** any later stage's sense gate is defined on same-POS items and relative to a
   shuffle control. Absolute thresholds on mixed items are not used.
