# UNI01-Q0 — First integrated qualification (registration)

Registered before any Q0 code was executed. Committed separately from results so the
registration is verifiable from git history. Any later change to a criterion is recorded
as an amendment below, never by editing the original text.

## Question

Can **one persistent state** `S = (θ, K, G, Ω, M)` acquire an unfamiliar computational
relationship from a natural-language definition, retain it, execute it exactly, compose
it, revise it, and propagate the revision through dependent knowledge, while preserving
unrelated competence?

This is the dax/wug task from the CIE-UNI01 charter. Q0 is the **baseline integration**: it
fixes the interfaces and the measurement panel that later stages (UNI02 native execution,
UNI03 grounding) must keep passing while they make more of the work native.

## State

| Component | Contents in Q0 |
|---|---|
| θ | Learned parameters of the definition reader: hashed character-n-gram token encoder, context MLP, role / value / intent heads. |
| K | Persistent procedure store: name → procedure (affine steps or calls to other names). |
| G | Dependency graph over K plus a memo of computed values; revision invalidates exactly the dependent cone. |
| Ω | Adam moments, step counter, numpy RNG state. |
| M | Append-only developmental ledger: every event, its verdict and the state hash before and after. |

Every development event runs as a transaction: snapshot S → speculative change →
verification → commit or full rollback, including Ω and RNG.

## Capability origin (pre-declared)

| Mechanism | Origin |
|---|---|
| Sentence intent (define / revise / query / compose) | **trained** |
| Token roles (new name, referenced name, multiplier, addend, subtrahend, repeat count, query argument) | **trained** |
| Number-word values ("doubles" → 2, "three" → 3) | **trained** |
| Digit-string values ("17" → 17) | **programmed** (exact constructed reader; avoids the multi-digit role-tagging failure reported for GLM) |
| Tags → procedure compilation | **programmed** |
| Integer arithmetic | **programmed, constructed neural**: 3-ReLU full adders (CPU01 construction) in ripple-carry, shift-and-add multiplication, two's-complement subtraction; 32-bit wrapped |
| Store, dependency graph, cone invalidation, transactions | **programmed** (EDI principles: dependency-local invalidation, transactional admission) |
| Call scheduling / composition order | **host** (not native; UNI02 target) |
| Response text | **programmed template** (not generation; UNI03 target) |

Q0 therefore does **not** claim native execution, language generation, autonomous
discovery or endogenous development.

## Data

- Names are random pseudowords. Training names and evaluation names are disjoint.
- Definition, revision, composition and query sentences come from construction templates.
  The **held-out construction templates** are disjoint from the training templates and are
  never used for training, fitting or model selection.
- Phase A family: `f(x) = a·x + b`, `a ∈ 1..5`, `b ∈ 0..9`.
  Composition: `g = f∘f`, `g = f then h`, `g = f applied n times` (`n ∈ 2..4`).
  Query arguments are integers in `0..999`.
- Phase B (cumulative acquisition event): new family `f(x) = a·x − b` with new
  constructions. Phase-A panels are re-measured after Phase B.
- One canonical seed (`uni_seed = 0`). Controls branch from snapshots of the same state.

## Panels (episodes = full dialogues)

- **P-train**: training templates, training names.
- **P-G1**: held-out templates, unseen names, Phase-A family.
- **P-G2**: held-out templates, unseen names, composition chains of depth 2–4, including
  compositions of compositions.
- **P-REV**: define dax, compose wug from dax, query wug, revise dax, query wug again.
- **P-ABL**: remove a primitive; query its dependents and an independent procedure.
- **P-UNK**: query names that were never defined.
- **P-B**: Phase-B family, held-out templates, unseen names.

An episode is correct only if **every** answer in it is exactly correct.

## Qualification criteria (each reported separately)

| # | Criterion | Threshold |
|---|---|---|
| Q1 | G0 reproduction (P-train) | ≥ 99% episodes |
| Q2 | G1 unseen names + held-out constructions (P-G1) | ≥ 95% episodes |
| Q3 | G2 held-out composition, depth 2–4 (P-G2) | ≥ 95% episodes |
| Q4 | Revision propagates to dependents (P-REV) | ≥ 95% episodes; the no-invalidation control must fail on post-revision queries |
| Q5 | Ablation specificity (P-ABL) | dependents abstain 100%, independents unchanged 100% |
| Q6 | Abstention on undefined names (P-UNK) | ≥ 99% abstain |
| Q7 | Cumulative acquisition (P-B after Phase B) | ≥ 95% episodes |
| Q8 | Preservation after Phase B | P-G1, P-G2 and P-REV each drop ≤ 1 percentage point |
| Q9 | Transactional rollback | rejected event restores θ, Ω, RNG, K and G bitwise (hash equality) |
| Q10 | Exact arithmetic | constructed adder exact on all 8 truth cases and on 10,000 random 32-bit additions, multiplications and subtractions |

## Controls

- **C-id**: word-identity token encoder (no character n-grams). Tests reliance on
  memorized identifiers on unseen names.
- **C-noinv**: memo cache without dependency invalidation. Tests whether G is load-bearing
  for revision.
- **C-snap**: by-value composition (dependents copy the callee's steps at definition
  time). Tests late binding versus snapshot binding.
- **C-plain-B**: Phase B learned without replay (plain fine-tuning), compared with
  replay-mixed Phase B, both from the same Phase-A snapshot.

## Expenditure (recorded, not qualified)

Training examples seen, optimizer updates, learned-parameter multiply-accumulates
(forward + backward ≈ 3× forward), and constructed-ReLU activations per executed query.
The developmental-efficiency ratio from the charter is reported as a descriptive quantity.

## Amendments

(none)
