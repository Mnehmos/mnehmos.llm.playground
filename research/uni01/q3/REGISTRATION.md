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
