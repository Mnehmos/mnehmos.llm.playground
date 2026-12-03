# UNI01-Q3 — Semantic identifiability and active curriculum construction: registration

Registered for planning; **not yet executed.** Execution waits for Q2 Phase C, so that Q3 uses
its preservation-constrained developmental operators. Parent: the canonical state at that time
(currently `q1_b100`).

## Question

When a learner fits its training distribution but fails on the intended domain, can the
researcher identify which competing computational hypotheses the data leaves undetermined, and
construct the *minimal* observations that eliminate the wrong ones? Is that more economical than
more i.i.d. data or random augmentation?

## Definitions

- A **hypothesis** h is a candidate rule for one computational decision. For example, the role of
  a token determined by its slot, by its type, by K membership, or by a lexical cue.
- h₁ and h₂ are **unidentified by P** if they agree on every input in supp(P) and disagree
  somewhere in the intended domain. Q1 supplies known unidentified pairs: slot vs type; K bit vs
  REF; "now" vs REV.
- A **distinguishing observation** is an input x where h₁(x) ≠ h₂(x), labelled by the intended
  semantics. A **minimal counterfactual pair** (x, x′) changes exactly one factor (e.g. the type
  of the filler at a fixed slot) and is labelled on both sides.
- **Identifiability gain** of a curriculum: the reduction in disagreement mass between the
  learner's behaviour and each wrong hypothesis on a sealed probe set, per labelled example added.

## Procedure (the active loop, performed explicitly by the researcher)

1. **Hypothesis enumeration.** From causal ablations and counterfactual instruments, list the
   rules the current learner could be using for each failing decision.
2. **Disagreement search.** Generate candidate inputs *from training vocabulary* on which the
   hypotheses disagree. Every candidate frame is checked mechanically for disjointness from the
   sealed suites (`q2test` and Q3's own sealed suite, written before execution).
3. **Selection.** Choose observations that maximize disagreement mass among the learner's
   plausible hypotheses: query-by-committee over controlled ablated variants of the learner.
4. **Acquisition** through the Q2 preservation-constrained operator (projected or replay), with
   incumbent verification.
5. **Elimination check.** Re-run the instruments. A hypothesis is eliminated when the learner's
   behaviour on held-out disagreement inputs follows the intended rule.

## Arms (matched number of added labelled sentences, the same parent, 3 stream replicates)

1. i.i.d. training data (more of the same distribution);
2. random augmentation from training vocabulary (same count, no hypothesis targeting);
3. minimal counterfactual pairs for the enumerated hypotheses (active curriculum);
4. arm 3 combined with the best Q2 Phase C operator.

## Measures

Per decision:
- agreement with each hypothesis on a sealed disagreement probe set;
- the four properties of `METHODOLOGY.md`: semantic invariance, cross-construction accessibility,
  sealed correctness, developmental accessibility;
- expenditure, including researcher effort, counted as the number of hypotheses and candidate
  frames written.

## Predictions (to be refined at execution registration)

- P1. Arms 1 and 2 leave the slot/type and K/REF hypotheses unidentified: agreement with the wrong
  hypothesis stays ≥ 50% on disagreement probes.
- P2. Arm 3 eliminates them with fewer than 10% of arm 1's added sentences.
- P3. Elimination transfers to the sealed construction suite, which no Q1 intervention did.

## Risks recorded in advance

- Distinguishing observations may require constructions that approach sealed ones. Mechanical
  disjointness checks are mandatory, and any overlap invalidates the sealed suite.
- The researcher's hypothesis list can be incomplete. Behaviour not explained by any listed
  hypothesis is reported, not forced into one.

## Amendment 1 — execution preparation (2026-12-03; nothing executed, nothing evaluated)

Written in parallel with Q2-C5, as directed. Execution still waits until C5 has identified the
preservation operator that Q3 arm 4 will use.

**Hypotheses, enumerated mechanically** from 20,000 training sentences of the canonical training
stream. These are counts over training data, not over any evaluation set.

| Decision | Intended rule | Competing rule the data leaves open | Training evidence |
|---|---|---|---|
| HK role / intent of a name | syntax | K membership | DEF names: always unknown (9,586/9,586). REV names: always known (773/773). FORGET names: always known (353/353). Composition callees: always known (4,404/4,404) |
| HN intent REV | syntax | the token "now" | "now" occurs only in REV sentences (398/398) |
| HT role ARG | slot | token type (digit) | ARG is a digit in 8,298 of 9,288 cases |

**Sealed artifacts** (`q3suite.py` → `SEALED.json`, digests and aggregate audits only):
- **`q3test`.** The seven-panel factorial suite (A–G, 200 episodes each) with new constructions
  written in training vocabulary (`CFRAMES["q3test"]`) and a new vocabulary map. Novel identifiers
  come from a **fresh name pool** disjoint from every Q0 name. The seed-100 held pool is exhausted,
  and the counters show that Q1 `test` and `q2test` share 897 held names. That does not leak
  training data, because neither suite was trained on, but it is recorded.
- **Disagreement probes.** Six probe types, each in familiar (training) frames and in novel
  (q3test) frames, with 100 sentences per cell, labelled by intended semantics:
  - DEF of a known name;
  - REV of an unknown name;
  - FORGET of an unknown name;
  - "now" prefixed to a non-REV sentence;
  - REV without "now";
  - number word as ARG.
  HK and HT items never contain "now".
- **Mechanical audits, all passed:**
  - 0 of 608 novel q3test skeletons occur in training, `test` or `q2test`;
  - 0 held names are shared with `test` or `q2test`;
  - no unseen function word appears outside the vocabulary panels or probes.

**Curriculum candidates** (not sealed). Minimal counterfactual pairs, 200 per hypothesis type, in
training frames and vocabulary with training-pool names. Each pair changes one factor:
- membership flipped;
- "now" removed or added;
- ARG word ↔ digit.

Audits: 0 sentences identical to any sealed item, and 0 names shared with sealed items.

**Still to be registered before Q3 execution:**
- the matched counts for arms 1–4;
- the preservation operator from C5;
- the numeric elimination criterion. The proposal is agreement with the intended rule ≥ 0.9 on the
  novel-frame probes of each type, with the wrong-rule agreement reported.

## Amendment 2 — execution registration (2026-12-03, before any Q3 training or measurement)

Q3 is now the **primary** UNI01 experiment. C5b (Q2 Amendment 4) supports it.
- `q2test`, `q3test` and the sealed probes stay sealed.
- `q1_b100` is the only parent and remains canonical.
- Every arm state is temporary.

### Hypotheses

HK, HN and HT are as in Amendment 1. One is added at the review's request:

**HT-order.** Is the ARG/REF assignment read from word order or from the computational relation?
- Probes put the argument *before* the operation name. Familiar order frames, used by the
  curriculum and the familiar probes: "of x what is N ?" and "( x ) compute N". Novel order frames,
  used only by the probes: "x : what is the result of N ?" and "from x compute the result of N".
- All of these use training vocabulary only.
- A sealed HT-order probe set (100 familiar + 100 novel) is added to `SEALED.json` under its own
  digest. The existing digests are unchanged.

### Development probes (dev; inspectable; disjoint from sealed probes and from the curriculum)

- **Items.** 7 types × {familiar, novel} × 60 items, generated by the sealed-probe generator with
  seeds 63,000+ and names from the Q3 fresh pool at offset 9,000.
- **Intended-rule accuracy** is scored on the decision each probe targets:
  - HK: the name's role and the sentence intent;
  - HN: the intent;
  - HT-numword: the ARG token's role;
  - HT-order: the ARG role, the REF role and the QRY intent together.
- **Wrong-rule agreement** is the share of items on which the learner does what the competing
  rule predicts:
  - HK: the membership-implied role or intent;
  - HN-now: REV;
  - HN-no-now: not REV;
  - HT: the argument not read as ARG.

### Arms

All arms start from `q1_b100`. Optimizer:
- fresh Adam at the start of each arm;
- Adam state carried across that arm's boundaries;
- 4 boundaries × 25 updates.

Each update uses 32 sentences from the shared training stream (the same for all arms at a given
seed) plus **8 arm-specific sentences**, so every arm adds 800 sentences per seed. There are three
stream replicates (seeds 810, 811, 812).

| Arm | The 8 arm-specific sentences per update |
|---|---|
| A conventional | more i.i.d. training-stream sentences (separate generator) |
| B random expansion | training-frame sentences resampled so the four intents are balanced. The confounds stay intact, because membership and "now" follow training semantics |
| C balanced counterfactual | minimal counterfactual pairs (Amendment 1 generator plus HT-order pairs), uniform over the 7 types, 4 pairs per update |
| D active disagreement | At each boundary, a pool of 1,400 candidate pairs (C's generator, separate seed) is scored by the current learner's loss on the targeted decisions. The 100 highest-loss pairs are trained, 4 per update. The pool forward passes count as selection cost |
| E direct restructuring | Before training: K-bit quarantine (the 896 W1 weights from the K bit to the hidden layer are zeroed and frozen), and a compiled input rule that the token "now" contributes no input features. Then A's data. HT is not restructured, because no direct edit is known for it |
| F active + block-local protection | D's selection, with every update projected by the block-local bases from C5 (discovery: 1.81M passes, counted) |

### Measures, per arm, seed and boundary

**Identifiability:** intended-rule accuracy and wrong-rule agreement on the dev probes.

**Correctness:** dev C/D/G episodes, panel A episodes, and incumbent decisions unchanged against
the parent.

**Geometry, with every quantity reported separately and never as a ratio alone:**
- absolute paraphrase distance (train → novel frame, and train → train);
- between-meaning distances (value, operation and name changes);
- representation scale: the mean norm of mean-pooled h over the dev C/D sentences;
- effective rank: the participation ratio of the covariance of that pooled h;
- membership counterfactual sensitivity (`cf_membership` on dev panel C: role and intent
  invariance).

**Expenditure:**
- added sentences, updates and trained tokens;
- selection forward passes and protection passes;
- parameters structurally edited and compiled rules;
- evaluation passes;
- researcher interventions (amendments and mid-run decisions).

E is also measured at b0, after the edit and before any training.

**Criterion for eliminating a hypothesis:** intended-rule accuracy ≥ 0.9 on the dev
**novel-frame** probes, averaged over 3 seeds. Familiar-frame results are reported but do not
eliminate a hypothesis.

### Supervision

One boundary at a time. I inspect every boundary and log it in `q3/SUPERVISION.md` before
starting the next. Stop rule: an arm-seed whose incumbent-unchanged fraction falls below 0.90, or
that becomes non-finite. No other mid-run changes; anything else is an amendment.

### Predictions

- **P1.** A and B do not eliminate HK or HN. After b4, intended-rule accuracy on dev novel
  HK_def_known, HK_rev_unknown and HN_now_nonrev stays < 0.5.
- **P2.** C eliminates HK and HN on *familiar* frames by b1 (200 added sentences).
- **P3.** C and D also eliminate HK and HN on *novel* frames by b4. HT-order is not eliminated by
  any arm.
- **P4.** D reaches each criterion it reaches at the same or an earlier boundary than C, on at
  least 4 of the 7 types.
- **P5.** E eliminates HK and HN at b0, with zero examples, and does not eliminate HT. E's final
  C/D episodes are ≥ A's.
- **P6.** F matches D on elimination, within 0.05 on every type, with higher incumbent-unchanged.
- **P7.** In C and D, membership role invariance reaches ≥ 0.95 without the absolute paraphrase
  distance rising more than 10% above the parent's (0.0099), and without a fall in effective rank
  greater than 10%. This guards against "convergence" by collapse.

### Prerequisites for opening `q3test` and the sealed probes

All of these must hold for one arm, on dev, over 3 seeds:
- every hypothesis type eliminated on dev novel probes;
- C, D and G episodes each ≥ the parent's;
- incumbent decisions unchanged ≥ 0.998;
- absolute paraphrase distance ≤ 1.1 × the parent's.

Only then is the qualification registered and the suite opened, once.

## Amendment 3 — control probes (2026-12-03, after b0 measurement, before any Q3 training)

At b0 the parent scored 1.0 on every familiar-frame HK probe and 0.05–0.10 on the novel-frame
DEF/REV HK probes. As registered, the probes could not tell a membership confound from a failure to
generalize to new constructions.

**Instrument added.** Each dev probe item gets a control twin: the same item with the cue set as
training would set it.
- HK: membership consistent with training.
- HN: "now" removed (non-REV) or added (REV).
- HT: a digit argument, or name-first order (familiar or novel query frame, matching the item).

The twin keeps the same labels.

**Identifiability gap** = control accuracy − probe accuracy. This is the part of the failure
attributable to the confound.

**Unchanged:** the registered elimination criterion, the prerequisites and the predictions.
P1–P7 are scored as registered. Gaps are reported alongside them.
