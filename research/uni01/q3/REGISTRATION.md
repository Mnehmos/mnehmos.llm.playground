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
