# UNI01-Q1 — Semantic computational geometry (registration)

Registered before any Q1 measurement was taken. The suite generator (`suite.py`) is
committed with this file, so the panels are fixed by this commit.

## Motivation (from the Q0 review)

Q0 showed that the programmed machinery is correct when it receives correct semantic
instructions, and that the trained reader cannot derive them from unfamiliar sentences.
Q0's held-out sets confounded **lexical** novelty (unseen words) with **syntactic** novelty
(unseen structure). Q1 separates the sources of novelty and asks *where in the learner's
internal factorization* the failure arises. It does not simply push reader accuracy.

```
x → R_θ(x) → B_θ(R, K) → C_θ(B) → E(C)
```

| Factor | Responsibility | Q1 observable |
|---|---|---|
| R | semantic representation | linear decodability of gold roles from embeddings `e` and hidden states `h` (presence) |
| B | contextual binding and identity | invariance of all other predictions under counterfactual identifier substitution |
| C | intent and composition | intent accuracy; exact compiled program vs gold program |
| E | execution | gold-program execution, constructed (expected exact) |
| K | persistent context | the existing store; no change in Q1 |

Single learner: these are distinguishable relationships inside the same persistent
reader, not separate networks.

## State

Q1 continues the canonical UNI01 state saved at `state/q0_run1_final`: 1,250 accepted
updates, digest recorded in `state.json`, replay-verified identical to Q0 Run 1. No new
canonical network is created. Developmental work happens on temporary branches from
full snapshots (θ, Ω, RNG, K, G, M) and is promoted only by the rules below.

## Suites (`suite.py`)

| Panel | Vocabulary | Construction | Identifier | Computation |
|---|---|---|---|---|
| A | known | known | known | known |
| B | known | known | novel | known |
| C | known | novel | known | known |
| D | known | novel | novel | known |
| E | novel | known | novel | known |
| F | novel | novel | novel | known |
| G | known | known | novel | novel (multipliers 6–9; call depth 5) |

- "Known vocabulary" is enforced mechanically. Every function word in A–D and G occurs in
  the reader's training vocabulary (`audit`). Novel constructions are built only from
  training words.
- "Novel vocabulary" is a 1:1 substitution of frame function words ("operation" →
  "procedure"). The step lexicon is unchanged.
- Each panel has 200 episodes: 40 each of simple, composition, revision, ablation and
  undefined-name. G has 100 multiplier and 100 depth-5 episodes.
- Two suites, **dev** and **test**, use disjoint construction frames, disjoint vocabulary
  maps and disjoint name draws.
  - **dev** may be inspected item by item and is the only basis for developmental
    decisions.
  - **test** is reported as aggregates only. No item-level inspection and no selection.
- Q0's H1 and H2 sets are retired from qualification and kept for diagnosis only.

## Measurements (each panel, each measured state)

1. Episode accuracy (full dialogue exact).
2. Intent accuracy, and token role accuracy split by gold role.
3. Program exactness: the compiled program of each DEF/REV sentence equals the gold program.
4. **Presence vs access.** A linear probe (2-fold by episode) predicts gold role from `e`
   and from `h`. A probe-on-`h` score well above the role head's native score means the
   information is present but not accessed. This is a diagnostic fit; it never alters the
   state.
5. **Identifier invariance.** Every name in a sentence is replaced by a fresh unseen name.
   Score the fraction of sentences whose intent and every token's role are unchanged.
6. **Geometry.** Effective rank (participation ratio) of `h`; Fisher separation of
   NEW-vs-O and REF-vs-O in `h`.
7. **Context use.** Role accuracy when the input at each context offset −3…+3 is zeroed
   (causal ablation of context positions).

## Hypotheses (stated before measurement)

- **H-syn.** If the reader encodes structure from known words, C and D should be well
  above Q0's H1/H2 levels.
- **H-lex.** If Q0's failure was mainly lexical, the E-panel drop below A should exceed
  the C-panel drop.
- **H-id.** B ≈ A (dev gate already showed unseen names are handled in known frames).
- **H-comp.** G ≈ B for multipliers (values come from the trained word-value head and the
  programmed digit reader), with depth-5 composition exact when parsing is exact.
- **H-access.** On failing panels, the probe on `h` will exceed the native role head,
  meaning information is present but not accessed. The alternative is that `h` itself has
  collapsed the relevant distinction (a representation failure).

## Active developmental supervision (after the boundary-0 diagnosis)

Development proceeds in sprints of **25 accepted updates** from the canonical state. At
every boundary, the researcher inspects measurements 2–7 on **dev**, plus:

- the gradient cosine between identity tokens (NEW/REF) and semantic tokens (others),
- Adam displacement vs. raw gradient,
- optimizer-moment norms.

The researcher then decides: accept, reject (full rollback), or modify the curriculum or
intervention. Every decision, including rejections, is recorded in the ledger M and in
`SUPERVISION.md`.

**Promotion rule for a sprint:**

1. dev-A and dev-B episode accuracy drop by ≤ 1 pp;
2. Q0's own training-construction dev gate (`devA` in `q0/run.py`) stays ≥ 99%;
3. the targeted dev panel improves, or the sprint is explicitly exploratory and rejected;
4. rollback of rejected sprints restores the digest bitwise.

Any curriculum change must not include dev or test constructions or vocabulary maps.

## Final Q1 qualification (test suite)

The test suite is measured exactly twice, as aggregates only: at boundary 0 (the baseline
for Q1-d) and at the end of the Q1 horizon. It is never measured between sprints.

| Criterion | Threshold |
|---|---|
| Q1-a  A and B (reproduction, identifiers) | ≥ 99% each |
| Q1-b  C and D (syntax from known vocabulary) | ≥ 95% each |
| Q1-c  G (computational novelty) | ≥ 95% |
| Q1-d  no loss vs boundary 0 on A, B | ≤ 1 pp |
| Q1-e  identifier invariance on D | ≥ 99% |

E and F are **reported, not qualified**. With no contextual evidence, the meaning of an
unseen function word is not determined by the data. They measure what structure alone
recovers.

## Not in scope

- Language generation.
- Native routing and execution.
- Recovery of missing archives: GLM01 and the Agent L binaries must be supplied.
- LeanNCD, which is recorded as a parallel formalization dependency candidate: Lean is not
  installed in this environment and the library is not in this repository.

## Amendments

### Amendment 1: instrument corrections (before any decision depended on them)
- `diagnose.run_reader` reimplemented the forward pass and initially omitted the type
  factor. Episode scores were unaffected; role-level numbers for typed states were wrong
  until fixed. A consistency check now asserts `run_reader` equals `Reader.forward`.
- Identifier substitution iterated a hash-seeded `set`, making invariance vary across
  processes by up to 0.004. Names are now sorted. The boundary-0 dev file was regenerated,
  and is verified identical under two hash seeds.

### Amendment 2: promotion rule extended (recorded with the S02 decision, before S04 ran)
- No dev panel (A–G) may fall by more than 10 episodes below its boundary-0 level or its
  parent's level. This is prospective; S02 was promoted under the original rules with its
  E regression recorded as a debt.

### Amendment 3: horizon
- The Q1 horizon is 8 accepted boundaries (200 accepted updates), or an earlier explicit
  closure. The test suite stays sealed until then.

### Amendment 4: supervision correction (before S05 ran)
- Under centre-identity dropout, the value of a withheld token is not inferable, so its
  value loss is masked. S03 and S04 ran without this mask; both were rejected.

### Amendment 5: work order after the review of 281cf0e (before any S07+ sprint ran)

**Correction of the proposed next intervention.** The previous report proposed making intent
depend on whether a name is in K. That is withdrawn. Membership determines whether an
operation is *applicable*, not what is *intended*. The decomposition is

  I_θ(x) intent · B_θ(x, K) referent · V(I, B, K) applicability · E(I, B, K) execution

V is programmed and already lives in `system.turn` (forgetting or revising an unknown name is
refused there). Intent and syntactic role must not change when only K changes.

**Measurement taken before this amendment was written** (`results/b050_extended.json`, new
instruments, dev only). It motivates the redefinition of S07 and is recorded here so the
prediction below is not post hoc:
- Intent is already invariant to flipping the K bit of every name (1.00 on A–D, 0.99 on E–F).
- **Roles are not.** Role invariance under the flip is 0.54 on C and 0.53 on D (≥ 0.998 on A,
  B). In C, 357 REF tokens become ARG when their bit is set to "unknown".
- Ablating the K-bit input drops C from 121 to 12 and D from 126 to 9.
- So the C/D gain of s02–s06 rests largely on a **membership shortcut in role assignment**:
  in novel constructions, "this name is already known" is doing the work that "a name fills
  this operand slot" should do. This is the failure mode the review anticipated, located in
  B/R rather than in I.
- Cross-construction probe (fitted on panel A, tested elsewhere) on h: C 0.934, D 0.934 against
  native role accuracy 0.987. The native head beats a construction-independent linear readout,
  so "present but not accessed" is not supported for C/D at b050.

**Candidate investigations** (each chosen after inspecting the previous result; not a schedule):
- S07 counterfactual membership curriculum: per sentence with p = 0.5 the K bits of name tokens
  are flipped while labels are kept. Prediction: role-membership invariance on C/D rises towards
  A/B levels; C/D episode scores **fall**, because the shortcut is removed and nothing replaces
  it.
- S08 type-conditioned relational binding: a function-preserving *operand* head shared by REF and
  ARG (the relation "fills the operand slot of a computation"); the filler's type decides between
  them through the existing compatibility table. Run with S07's curriculum. Prediction:
  invariance as in S07, and C/D recovered without the shortcut.
- S09 paraphrase geometry (measurement), S10 direct weight edit vs gradient at matched cost,
  S11 abstention from learned confidence, S12 consolidation.

**Instruments at every boundary** (in addition to the registered ones): cross-construction and
leave-one-construction-out probes; counterfactual substitution of identifiers, values, verbs
(adds↔subtracts, locality of change) and K membership; causal ablation of every inserted
component; gradient interference between the sprint objective and plain incumbent training;
optimizer moment norms; preservation of incumbent token decisions; diagnostic CPU cost.

**Matched conventional control.** Every sprint is paired with `<sid>_conv`: same parent, same
stream, same number of updates and learning rate, no intervention. A sprint is credited only
with what it achieves beyond its control.

**Probes.** Random-fold probes (`probe_h`, `probe_e`) are kept for continuity and labelled
within-construction. Claims about construction-independent accessibility use only the
cross-construction and LOCO probes.

**Interactions.** The K/T/D effect at boundary 0 is completed to a full 2³ factorial (arms
f000, f100, f010, f011 added to s02, s02a, s02b, s02c; same seed, learning rate and updates).
s01 used a different learning rate and trained the head only, so it is not a factorial arm.

**Preservation obligations**, distinguished:
1. *Insertion*: asserted per sprint by exact equality of all outputs on every dev sentence
   before and after the insertion. This is empirical over the measured inputs; the algebraic
   argument (zero rows and heads add exactly 0) is the candidate LeanNCD statement.
2. *Optimization*: measured, not guaranteed: fraction of incumbent token decisions (A, Q0 dev)
   unchanged after the sprint, and maximum logit drift.
3. *Transactional*: verified by reloading the parent and checking its digest after every sprint.
4. *Compositional*: not established by anything in Q1.

**Developmental history.** Rejected candidates keep their digest in `decisions.jsonl`. Each sprint
now also re-runs its training from the parent and spec and asserts the same digest, so deleting
a candidate's arrays loses nothing that cannot be reconstructed bitwise.

**Accounting.** `expenditure.py` reports attempted versus accepted updates, training and
diagnostic CPU, and researcher modifications. Accepted updates are developmental age, not cost.

**Promotion.** Amendment 2 still applies. For a sprint whose purpose is to remove a shortcut,
a fall in a dev panel is *expected*; such a sprint is rejected under Amendment 2 and kept as
evidence, and a later sprint must recover the panel without the shortcut.

### Amendment 6: after S07/S08 (written after inspecting them, before S07b/S07c and the factorial ran)

S07 did not do what Amendment 5 predicted: role-membership invariance on C moved 0.54 → 0.65,
the same as the matched conventional control (0.63). Reading: on training constructions the
learner is *already* invariant to the K bit (A: 1.00), so flipping it there produces almost no
gradient. The bit is a fallback used only where the language is unreadable, and a counterfactual
curriculum on readable data cannot reach it.

Two direct tests, registered now:
- **S07b** counterfactual membership (p = 0.5) together with context dropout 0.3, so the bit is
  uninformative in exactly the inputs where the language is degraded. Prediction: invariance on
  C/D above 0.80; E falls as in s02 (dropout 0.3 is the known E cost).
- **S07c** K-bit quarantine: the K-bit rows of W1 are set to zero and frozen, then 25 updates with
  the s06 curriculum. This is a function-*changing* edit, so no insertion claim. Prediction: C/D
  fall to about the ablation level (≈ 35–40) and recover only partly in 25 updates; invariance
  becomes exactly 1.00 by construction.
- **Full 2³ factorial (K, T, D) rerun** from `q0_run1_final` with the Amendment-5 runner, all
  eight arms at stream seed 702, because the runner's stream changed (fresh name pool per sprint)
  and old and new arms are not comparable.

Instrument correction: "value_decisions_unchanged" counted value argmax on every token, including
function words whose value output is never used. It is now restricted to tokens whose gold role is
a value role and that are not digits.

### Amendment 7: S10 (written after inspecting S07b/S07c, the factorial and S09; before S10 ran)

Inspection at b050: of the 80 REF tokens on dev C that name an *undefined* procedure, 66 are
read as ARG; for defined names the rate is 17/732. The type head already classifies these
tokens as names (t ≈ −2.4), but its compatibility penalty on value roles is only about −1.9
while the slot logits prefer ARG by about 4. The obstruction is the *strength* of the type
factor, not the representation of type.

S10 compares, at measured cost:
- **s10_edit** (direct weight edit, no gradient): t → α·t. α is the largest value on the grid
  {1, 1.5, 2, 3, 4, 6, 8, 12} for which no incumbent decision (role, value, intent on panel A,
  Q0 devA/devB and 512 training sentences) changes. Dev is not consulted to choose α.
- **s10_grad**: 25 updates of the type head only (lr 0.03, type_aux 1), the s01 recipe, from b050.
- **s10_conv**: the existing s07_conv arm is the conventional reference.

Prediction: s10_edit removes most REF(undefined)→ARG errors, raises role-membership invariance
on C/D, and costs orders of magnitude fewer token-passes than s10_grad.

### Amendment 8: S10b (after promoting s10_grad to q1_b075; written to this file before S10b ran, but committed together with its results)

s10_edit showed that strengthening the type factor removes the REF→ARG errors completely but
amplifies whatever type errors exist (t(seven) −1.1 → −6.6, G −13). s10_grad corrected those
type errors. **S10b** applies the same registered edit rule (largest α leaving every incumbent
decision unchanged, dev not consulted) to `q1_b075`. Prediction: REF→ARG errors near 0 without
the G regression; role-membership invariance on C/D ≥ 0.85.

### Amendment 9: final Q1 rounds and explicit closure (before S13/S14 ran)

Context: the PI directed that Q1 be finished without contaminating its sealed tests, and that
compositional parameter-space development becomes Q2 (Tenenbaum and McCoy, arXiv:2611.17314).

**Closure rule (replaces "8 accepted boundaries" as the operative end of the horizon).** Q1 runs at
most two more rounds from `q1_b100`, S13 (intent) and S14 (semantic convergence). At most one
further round may combine whichever of them is promoted. Q1 then closes explicitly, whatever has
been accepted. The test suite is measured **once**, on the canonical state at closure, and
reported as aggregates against the registered criteria Q1-a to Q1-e. No decision of any kind is
taken on test results.

**Replication requirement (from the Amendment-6 finding).** Every arm runs at stream seeds 713,
714 and 715, each with a matched conventional control on the same seed. Seed 713 carries the full
instruments; 714 and 715 are measured on episodes, intent and the targeted metric. A candidate
(the seed-713 state) is promoted only if (i) all three seeds satisfy Amendment 2 against b100 and
(ii) the targeted metric beats the same-seed conventional control on all three seeds.

- **S13 token-level intent.** A function-preserving max-pooled intent head (zero at insertion),
  so a single decisive word such as the verb can carry intent rather than being averaged with cue
  words like "now". s06 curriculum. Target: intent accuracy over all sentences of C and D.
  Prediction: "now forget N" → FORGET is repaired; "now N is an operation that" (gold REV) is
  *not*, since its frame is definitional and its only REV cue is "now". In that sentence the review's
  distinction applies: define-on-present is a redefinition, and that is a matter for V, not I.
- **S14 semantic convergence.** Mean-pooled representations of the same definition in two
  *training* frames are pulled together relative to a minimal meaning change in the same frame:
  softplus((d_ij − d_ik)/s), with s = 0.672 fixed at b100, 8 triples per batch and weight 1.
  No novel frame or word is trained. At b100 only 61% of training triples have d_ij < d_ik.
  Target: S09 ratio d(paraphrase)/d(meaning change) for novel frames. Prediction: the ratio falls
  below 0.60 (b100: about 0.67); the effect on C/D episodes is not predicted.
