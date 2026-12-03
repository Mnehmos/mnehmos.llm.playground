# UNI01-Q0 — First integrated qualification: report

Registration: [REGISTRATION.md](REGISTRATION.md), committed before execution (9af8e3d);
Amendment 1 committed before its arms ran (a6a2041). All numbers below come from
`results/*/results.json`; run commands are at the end.

## Result in brief

1. **The integrated state works when the sentence is read correctly.**
   - The state is one persistent `S = (θ, K, G, Ω, M)`, with a trained reader, constructed
     ReLU arithmetic, a persistent store, a dependency graph and a transactional ledger.
   - It answers the charter's dialogue exactly: dax(7) = 15, wug(7) = 31; after
     "Change dax so it triples a number and adds one", wug(7) = 67 and dax(7) = 22.
   - "A wug operation applies dax twice" is a construction never trained, and it parsed.
   - After "Forget dax", wug abstains instead of answering.
2. **Mechanism criteria pass, and their controls fail where they should** (training
   constructions, unseen names; post-hoc supplement S1):
   - Revision propagation is 100%, ablation specificity is 100%, abstention is 100%, and
     depth 2–4 composition is 199/200.
   - Without dependency invalidation, post-revision answers are 0% correct, because they
     are stale.
   - With by-value binding, post-revision answers are also 0% correct, and dependents never
     abstain after ablation.
3. **Cumulative acquisition is cheap with replay and catastrophic without it.**
   - Phase B, a new subtraction family, reaches 200/200 in both arms.
   - With 50% replay, every Phase-A panel is unchanged (0 pp).
   - Plain fine-tuning drops Phase-A simple episodes from 200/200 to 1/200.
   - The transactional gate rejected the plain arm and committed the replay arm. A
     corrupted-supervision event was rolled back bitwise.
4. **The registered generalization criteria fail, and the cause is identified.**
   - On held-out constructions, P-G1 is 0/200.
   - The reader learned *unfamiliar token ⇒ the name being defined*: it tags unseen
     function words ("here", "new", "you", "takes") as names.
   - Amendment 1 tested three interventions from the same initialization:
     - The novelty curriculum moved the shortcut instead of removing it. Unseen tokens are
       now read as filler, and NEW-name accuracy fell from 0.64 to 0.30.
     - Memory-informed reading, a bit from K, fixed REF tokens (0.94 → 0.99) and raised
       several H2 panels roughly 5–7×, but none qualified.
   - Construction generalization is the binding obstruction of the integrated system. This
     reproduces, in a new system, the identifier-memorization failure reported for GLM.

## Scorecard (registered criteria, held-out constructions, Run 1)

| # | Criterion | Threshold | Result | Verdict |
|---|---|---|---|---|
| Q1 | G0 reproduction | ≥ 99% | 200/200 | **met** |
| Q2 | G1 unseen names + held constructions | ≥ 95% | 0/200 | not met |
| Q3 | G2 held composition depth 2–4 | ≥ 95% | 1/200 | not met |
| Q4 | Revision propagation (+ control fails) | ≥ 95% | 5/200 (controls 0/200) | not met |
| Q5 | Ablation specificity | 100% / 100% | dependents abstain 95%, independents unchanged 10% | not met |
| Q6 | Abstention on undefined names | ≥ 99% | 19/200 episodes | not met |
| Q7 | Cumulative acquisition (P-B) | ≥ 95% | 0/200 | not met |
| Q8 | Preservation after Phase B | ≤ 1 pp drop | no drop (G1 0→2, G2 1→1, REV 5→8), from a floor | vacuous, not met |
| Q9 | Transactional rollback bitwise | hash equality | restored, θ/Ω/RNG/K/G digest equal | **met** |
| Q10 | Exact constructed arithmetic | all exact | 8/8; 10,000/10,000 add, sub, mul | **met** |

Q4–Q8 fail on parsing, not on mechanism. For example, the "independent unchanged 10%"
failures are held-construction queries ("ziroz of 31 is what ?") that never reached the store.

## Supplement S1: mechanism isolated (post hoc, not a registered criterion)

Same deterministic Phase-A state, panels rebuilt with **training constructions and
unseen names** (`supplement.py`, `results/supplement_s1/`).

| Panel (200 episodes) | Phase A | C-noinv | C-snap | Phase B replay | Phase B plain |
|---|---|---|---|---|---|
| simple | 200 | — | — | 200 | 1 |
| composition, depth 2–4 | 199 | — | — | 199 | 5 |
| revision: post-revision dependent | 100% | **0%** | **0%** | 100% | 10% |
| ablation: dependent abstains / independent unchanged | 100% / 100% | **0%** / 100% | **0%** / 100% | 100% / 100% | 100% / 5% |
| undefined-name abstention | 200 | — | — | 200 | 13 |
| Phase-B family (subtraction) | 0 | — | — | 200 | 200 |

G is load-bearing *because the executor caches*. Without a cache, late binding alone
propagates revisions; the cache is kept sound by cone invalidation, which is the EDI08
dependency-local principle applied to procedure memory.

## Amendment 1: matched arms (θ0 seed 0, 1,500 updates each, no early stopping)

H2 is the primary test (fresh constructions written before the arms ran; 16 function words
never seen in training). Episodes correct out of 200.

| Arm | P-train | H2 simple | H2 comp | H2 rev | H2 abl | H2 unk | H2 role acc. NEW / REF / O / ARG |
|---|---|---|---|---|---|---|---|
| I0 baseline | 200 | 5 | 4 | 0 | 1 | 20 | 0.64 / 0.94 / 0.96 / 0.66 |
| I1 novelty curriculum | 200 | 3 | 0 | 0 | 0 | 18 | 0.30 / 0.35 / 1.00 / 0.76 |
| I2 memory-informed reading | 200 | 15 | **31** | **27** | 8 | **64** | 0.71 / **0.99** / 0.98 / 0.81 |
| I3 I1 + I2 | 200 | 14 | 4 | 7 | 3 | 48 | 0.33 / 0.92 / 1.00 / 0.90 |

On H1 (inspected), every arm stays at 0–21/200. Prediction for I1: **falsified**. Prediction
for I2 (helps REF, not NEW): **confirmed**. Per the registered decision rule nothing is
promoted, and H1 and H2 are now both inspected; the next intervention needs a sealed H3.
One H2 function word ("give") also occurs in a name pool; it is recorded in the results file.

## What Q0 does and does not show

- **Shown.** One persistent state can bind, store, execute exactly, compose, revise,
  propagate, forget and preserve. Its developmental events are transactional, and
  rollback includes optimizer and RNG state. Controls show the structural components are
  load-bearing. Replay-gated acquisition preserved incumbent competence exactly in this
  bounded task.
- **Not shown.**
  - Generalization to unseen linguistic constructions.
  - Native execution: calls are scheduled by the host, and only arithmetic is constructed.
  - Language generation: responses are templates.
  - Unfamiliar computational families (G3).
  - Endogenous development: every intervention was chosen by the researcher.
- **Origin.** The reader is trained. Digit reading, compilation, arithmetic, the store,
  the graph and transactions are programmed. Ablation and revision semantics are
  programmed, and they are exercised through trained reading.

## Consequence for the program

The integrated system's computational core qualifies on training constructions. Its
**language interface does not**. A 144k-parameter reader trained on eight frames has no
basis for locating the defined name in a construction made of words it has never seen. A
shortcut learner exploits whichever lexical cue the curriculum leaves open.

That makes UNI03 (contextual grounding) the critical path, ahead of native execution.
Candidate next steps:

1. A construction-diversity curriculum from a generative grammar with a large
   function-word inventory, so the name slot must be found syntactically. It must be
   evaluated on a sealed H3.
2. A clarification/abstention action for low-confidence NEW-role reads ("Which word names
   the operation?"). This measures calibrated abstention instead of silent failure.
3. Episodic name binding from NGD update 175/200 (cross-sentence: a NEW name is the
   token later referenced), integrated as reader input rather than a supplied address.
4. Recovering T05/Agent L linguistic experience, as transferred representation rather
   than weights, as a prior for function-word structure.

## Expenditure (descriptive)

| Item | Value |
|---|---|
| Learned parameters θ | 144,407 |
| Accepted updates (Phase A + committed Phase B) | 750 + 500 |
| Training tokens (canonical lineage) | 319,103 |
| Approx. training multiply-accumulates | 4.5 × 10¹⁰ |
| Constructed ReLU activations (whole run, incl. self-test) | 1.6 × 10⁸ |
| Phase A CPU | 51 s |

The charter's developmental-efficiency ratio is not reported as a number. With 3 of 10
registered criteria met, the numerator is not meaningful yet.

## Reproduce

Python 3.13, NumPy 2.x, CPU only, from `research/uni01/q0/`:

```sh
python run.py                       # Run 1 -> results/run1_registered (UNI_RUN=... to redirect)
python amend1.py                    # Amendment 1 -> results/amend1
python supplement.py                # Supplement S1 -> results/supplement_s1
```

Run 1 was replayed after the Amendment-1 code changes: panels, controls, dialogue and
canonical digests are identical (`results/run1_replay`).
