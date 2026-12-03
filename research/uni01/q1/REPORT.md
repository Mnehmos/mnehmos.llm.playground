# UNI01-Q1 — Semantic computational geometry: interim report (boundary 50)

[Registration](REGISTRATION.md) committed before measurement (6461a73). This is an interim
report. The **test suite has been measured only at boundary 0, as aggregates**, and stays
sealed until the Q1 horizon ends (Amendment 3). All dev numbers come from
`results/b000_dev.json` and `boundaries/*.json`.

## 1. Boundary-0 diagnosis: the Q0 failure was syntactic, not lexical

The canonical state after Q0 is 1,250 updates and 144,407 learned parameters. Its scores
on the factorial suites (episodes / 200):

| Panel | Vocabulary | Construction | Identifier | Computation | dev | test |
|---|---|---|---|---|---|---|
| A | known | known | known | known | 200 | 200 |
| B | known | known | novel | known | 200 | 200 |
| C | known | **novel** | known | known | **0** | **0** |
| D | known | **novel** | novel | known | **0** | **0** |
| E | **novel** | known | novel | known | 98 | 127 |
| F | novel | novel | novel | known | 0 | 0 |
| G | known | known | novel | **novel** | 168 | 164 |

Hypotheses, as registered:
- **H-id confirmed.** Unseen identifiers cost nothing in known constructions.
- **H-syn falsified.** Known words in a new structure fail completely.
- **H-lex falsified.** Unseen function words in a known structure are handled about
  half the time.
- **H-comp partly falsified.** Number words "seven" to "nine" in a multiplier slot are
  read as names.

The dominant error is a positional rule. In "the result of **lobet** ( 0 )", the name is
tagged as the argument (558 cases on dev C), although a name cannot be a number. In
training, a token's syntactic slot and its type (name versus value) are perfectly
confounded. The training distribution therefore does not *identify* which one the role
should depend on, and the converged learner had no gradient reason to prefer either.

**H-access was qualified rather than confirmed.**
- Within-panel linear probes decode roles from `h` at ≥ 0.999 while the native head
  reaches 0.89–0.93.
- The probe folds share constructions, so this shows the distinctions are separable
  given in-distribution supervision. It does not show that type is represented
  independently of construction.
- The embedding-level evidence points the other way: the type head trained in s01 could
  not separate "seven" from a name. Representation R lacked the type distinction.

Further boundary-0 instruments:
- Context ablation shows the role decision rests on offsets −1 and 0.
- Identifier invariance falls from 1.00 to 0.84–0.87 in novel constructions, so names
  leak into the reading of other tokens.

## 2. What supervised development changed

Nine 25-update sprints were run, two promoted and seven rejected
([ledger](SUPERVISION.md)). The canonical state is now `q1_b050`: 1,300 accepted updates
and 145,880 learned parameters (+1,473 from three inserted components). Every insertion
was verified function-preserving at its insertion point.

| dev episodes / 200 | A | B | C | D | E | F | G | inv C |
|---|---|---|---|---|---|---|---|---|
| b000 | 200 | 200 | 0 | 0 | 98 | 0 | 168 | 0.86 |
| b050 | 200 | 200 | **121** | **126** | **125** | **80** | **193** | 0.90 |

Q0's training-construction gates remain at 1.0 / 1.0. Q0 Run 1 still replays bitwise
under all model changes.

The promoted changes are factorizations of the role decision that make the learner's
geometry match the task's actual dependencies:

| Change | Factor | Origin | Insertion |
|---|---|---|---|
| K-membership input per context offset | B (binding through persistent K) | hybrid: bit from K, its use learned | zero rows in W1, Adam state of existing rows kept |
| Value-versus-name type head on the token embedding | R (identity type) | hybrid: compatibility table programmed, type learned | zero head; logits shift exactly 0 at insertion |
| Value-from-identity head | R (numeral value is context-free) | trained, identity-only auxiliary loss | zero head |
| Context dropout 0.3 → 0.1 and centre-identity dropout 0.05 | deconfounding the training signal | curriculum (no new constructions or words) | — |

The matched controls carry the explanation:
- No component alone moved C. The C gain is an interaction.
- Context dropout alone is what damaged E.
- Each later failure had a specific, identifiable supervision cause:
  - withheld-identity value supervision (s04),
  - values read from context in unseen slots (s05).
- Each was fixed by changing *what the learner is asked to infer from what*, not by more
  data.

## 3. Answers to the review's qualifications

- **Bounded retention.** Agreed. Q1 measures preservation only on A, B and the Q0 gates,
  with the Q0 dev panels as the incumbent competence. This is not general cumulative
  intelligence.
- **Programmed propagation.** Agreed and unchanged. Q1 touched only R, B and C, not K, G
  or E.
- **Lexical and syntactic confound.** Resolved by the factorial design, with the
  opposite result from the Q0 interpretation: syntax was the binding obstruction. Unseen
  vocabulary in a known structure is partly recoverable; E rose from 98 to 125 without
  any exposure to new words.

## 4. Not shown, and next

- The test suite is sealed. The dev improvements are selection-biased by construction,
  because every decision used dev. Qualification waits for the Q1 horizon.
- C and D are at about 61%, against a qualification threshold of 95%. Remaining errors
  ([ledger](SUPERVISION.md#open-errors-at-b050-dev-inspected)):
  - REF→ARG after "of" (83 on C),
  - lexically cued intent ("now forget N" read as revision),
  - unseen function words taking the name slot in F.
- Candidate next sprints:
  1. Make intent depend on the verb's relation to K: forgetting or revising requires a
     known name, defining requires an unknown one. This uses the K-binding the learner
     already has.
  2. A REF/ARG competition resolved by type at the *slot* level: a name in an argument
     slot should yield REF, not O.
  3. Continued mild deconfounding with the Amendment-2 regression guard.
- **LeanNCD.** Recorded as a parallel formalization candidate, not a prerequisite. The
  property to formalize first is the one this report relied on repeatedly: *zero-row and
  zero-head insertions preserve the network function exactly*. Compositional
  preservation of that kind would let a localized edit be certified without re-testing
  the whole system. Lean is not available in this environment.
