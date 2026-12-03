# UNI01-Q1 — Semantic computational geometry: closure report

## 0. Closure and qualification (Amendment 9)

Q1 closed explicitly at `q1_b100`, after the final S13 and S14 rounds were rejected under the
replication rule. The test suite was measured **once**, on the closure state
(`results/q1_closure_test.json`). The test frames and vocabulary map were never used for any
decision.

| Test episodes / 200 | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| boundary 0 (`q0_run1_final`) | 200 | 200 | 0 | 0 | 127 | 0 | 164 |
| closure (`q1_b100`) | 200 | 200 | **21** | **19** | 148 | 4 | 200 |
| *dev at closure, for comparison* | *200* | *200* | *127* | *130* | *126* | *77* | *197* |

| Registered criterion | Result | Met |
|---|---|---|
| Q1-a A, B ≥ 99% | 100%, 100% | yes |
| Q1-b C, D ≥ 95% | 10.5%, 9.5% | **no** |
| Q1-c G ≥ 95% | 100% | yes |
| Q1-d no loss on A, B vs boundary 0 (≤ 1 pp) | 0 pp | yes |
| Q1-e identifier invariance on D ≥ 99% | 89.0% | **no** |

**Q1 does not qualify syntactic generalization.** Novel constructions built from known vocabulary
rose from 0% to about 10% on the sealed test frames. The development suite reached about 64% on
its own frames. The difference measures how much of the dev improvement was specific to the
constructions that development was selected on.
- **Transferred:** computational extrapolation (G 164 → 200) and unseen function words in known
  constructions (E 127 → 148).
- **Mostly not transferred:** competence on unfamiliar constructions.
- On test C/D, sentence-level intent accuracy is 0.79–0.81 and program exactness 0.61–0.67.
  Native token-role accuracy is 0.98, so the failures are concentrated in a minority of decisive
  tokens and in intent.

After this measurement, the Q1 test suite is **spent**: it may not serve as a sealed suite for any
later experiment. A per-category error analysis of the test items was attempted after closure,
was blocked by the session's safety policy, and was not run. Only the registered aggregates
above exist.

The sections below are the dev-based development record, unchanged in substance from the
boundary-100 interim report. They should be read in light of this result.

[Registration](REGISTRATION.md) (with Amendments 1–8, each committed before the runs it governs)
and the [supervision ledger](SUPERVISION.md). The **test suite has been measured only at boundary
0, as aggregates**, and stays sealed until the Q1 horizon ends: 8 accepted boundaries, 4 so far.
Every number below is dev, and every dev number is selection-biased, because dev was used for
every decision.

## 1. Boundary-0 diagnosis: the Q0 failure was syntactic, not lexical

The canonical state after Q0 has 1,250 updates and 144,407 learned parameters. Episodes correct
out of 200:

| Panel | Vocabulary | Construction | Identifier | Computation | dev | test |
|---|---|---|---|---|---|---|
| A | known | known | known | known | 200 | 200 |
| B | known | known | novel | known | 200 | 200 |
| C | known | **novel** | known | known | **0** | **0** |
| D | known | **novel** | novel | known | **0** | **0** |
| E | **novel** | known | novel | known | 98 | 127 |
| F | novel | novel | novel | known | 0 | 0 |
| G | known | known | novel | **novel** | 168 | 164 |

**Hypotheses:**
- **H-id confirmed.**
- **H-syn falsified.** Known words in a new structure fail completely.
- **H-lex falsified.**
- **H-comp partly falsified.**

**Explanation.** In training, a token's slot and its type (name versus value) are perfectly
confounded, so the data cannot tell the learner which one the role should depend on.

## 2. What the learner actually acquired between b000 and b100

| dev / 200 | A | B | C | D | E | F | G | inv C | inv D | C with K-bit ablated |
|---|---|---|---|---|---|---|---|---|---|---|
| b000 | 200 | 200 | 0 | 0 | 98 | 0 | 168 | — | — | — |
| b050 | 200 | 200 | 121 | 126 | 125 | 80 | 193 | 0.54 | 0.53 | 12 |
| b100 | 200 | 200 | 127 | 130 | 126 | 77 | 197 | **0.84** | **0.86** | **98** |

"inv" is role invariance when only the K-membership of names is flipped. b100 is 1,325 accepted
gradient updates plus one promoted direct edit, with 145,880 parameters.

**The main finding of this period: most of the b050 C/D gain was a membership shortcut.**
- Intent was already independent of K, but roles were not.
- In novel constructions, the learner read a name in an operand slot as REF because the name was
  already defined, not because of the construction. With the K-bit input ablated, b050 scored
  C = 12.
- The residual REF→ARG errors were almost all *queries about undefined procedures*: 66 of 80
  such tokens. These are the requests the review asked the system to understand even when it
  cannot fulfil them.

Between b050 and b100, episode scores barely moved, but **what they rest on changed**:
- invariance to membership: 0.54 → 0.84 on C;
- C with no access to K: 12 → 98;
- REF→ARG errors on C: 83 → 7.

The obstruction turned out to be the *strength* of the type factor, not its representation:
- The type head already called these tokens names (t ≈ −2.4), but its penalty on value roles was
  smaller than the slot head's preference for ARG.
- Gradient training corrected latent type errors, for example "seven" typed as a name.
- A one-parameter direct edit then sharpened the factor, with α chosen on incumbent decisions
  only.

What did not work, all with predictions registered in advance:
- **Counterfactual membership curriculum (S07, S07b): failed.** On training constructions the
  bit is already ignored, so flipping it there gives no gradient. *A shortcut used only off
  distribution cannot be removed by counterfactuals on in-distribution data.*
- **Shared operand head (S08, S08a).** It raised C/D episodes, up to 146, but only through the
  same shortcut, and it damaged F and the Q0 gate.
- **The matched conventional control matched or beat every structural intervention on C/D
  episodes (s07_conv C 138).** However, it failed F (80 → 40) and left the shortcut in place
  (invariance 0.63). Episode accuracy alone would have chosen plain training. The geometric
  instruments are what distinguish the two.

## 3. Direct intervention versus gradient training (S10)

| Arm | Cost | REF→ARG on C | Membership invariance C | C with K ablated | G |
|---|---|---|---|---|---|
| s10_edit (t → 6t on b050) | 185,792 token-forwards to select α; 0 updates | 83 → 0 | 0.86 | 106 | 193 → 180 ✗ |
| s10_grad (type head, 25 updates) | 6,446 tokens trained (25 forward+backward batches) | 83 → 23 | 0.76 | 73 | 193 |
| s10b (t → 2t on b075) | 185,792 token-forwards; 0 updates | 23 → 7 | 0.84 | 98 | 197 |

- **The edit was the more effective repair.** It was also *not* cheaper: its cost is
  verification over a large incumbent set, which dominates the edit itself.
- **The edit amplifies whatever latent error exists in the factor it scales.** Gradient training
  corrects such errors.
- The combination that was promoted is "gradient to correct, edit to strengthen".
- With only one comparison, this is preliminary evidence about the economics of direct editing,
  not a general result.

## 4. Paraphrase geometry (S09, measurement)

Setup: 150 definitions, each rendered in 3 training frames and 2 novel dev frames. These are
compared with minimal meaning changes (another multiplier, add↔subtract, another name). The
representation is the mean hidden state.

| State | d(paraphrase, train frames) / d(meaning change) | same ratio, novel frames | functional equivalence (novel frames) |
|---|---|---|---|
| b000 | 0.43 | 0.66 | 1.00 |
| b050 | 0.48 | 0.67 | 0.99 |
| conventional control | 0.49 | 0.68 | 1.00 |
| K-bit quarantine | 0.48 | 0.66 | 1.00 |

- The geometry follows meaning more than form, with paraphrase distance about half the
  meaning-change distance. Novel frames sit further away.
- Changing the name barely moves the representation (d ≈ 0.002), consistent with identifier
  invariance.
- **Supervised development has not improved semantic convergence;** the ratio drifted slightly
  upwards. The interventions so far repaired the *role decision*, not the semantic
  representation C_θ. This is the most important open gap relative to the review's objective
  C_θ(x₁) ≈ C_θ(x₂).

## 5. Abstention (S11, measurement; programmed policy over learned confidence)

The policy clarifies when the least confident decision (logit gap over intent, roles and
word-valued operands) falls below τ. τ is calibrated on in-distribution data so that 0.5% of
those sentences would be clarified; dev is not consulted.

| b100, dev / 200 | C | D | E | F | G | A/B |
|---|---|---|---|---|---|---|
| without abstention: correct / wrong | 127 / 73 | 130 / 70 | 126 / 74 | 78 / 122 | 197 / 3 | 200 / 0 |
| with abstention: correct / clarified / wrong | 68 / 121 / 11 | 71 / 118 / 11 | 94 / 89 / 17 | 1 / 199 / 0 | 174 / 26 / 0 | 197 / 3 / 0 |

- Committed wrong answers on C fall from 73 to 11, at the cost of asking 1.5% of in-distribution
  episodes.
- At b050 the same policy left only 30 confident correct episodes on C; at b100 it leaves 68.
  The S10 repairs made correct readings *confident*, which episode accuracy does not show.
- (This scorer uses a fresh store per episode; `eval_panel` shares one across a panel. F differs
  by one episode for that reason.)

## 6. Consolidation (S12, measurement)

Truncated-SVD factorization of E (2048×48) or W1 (343×128) changes incumbent decisions at every
rank that saves coefficients:
- E at rank 40: 526 changed decisions;
- W1 at rank 64: 124 changed decisions.

No coefficients can be reclaimed at zero cost without retraining. The 2,048×48 n-gram embedding
(67% of all parameters) is fully used.

## 7. Methodology corrections made in this period

- **Single-stream promotions overstate effects.** In the full 2³ factorial at boundary 0:
  - the s02 recipe gives C = 3, 11, 7 and 4 on four new streams, against the 40 that was
    promoted;
  - the K×T interaction is real but about five times smaller than reported;
  - dropout contributes nothing to C and causes all of the E loss.
  - Promotions that rest on a single-stream effect now need three stream replicates.
- **Insertion preservation was overstated.** The type head shifts digit-token logits at insertion
  (programmed t = +20), so it is decision-preserving but not function-preserving. The other
  insertions are exact. Preservation is now tracked as four separate obligations (Amendment 5):
  insertion, optimization, transactional and compositional; the last is not established.
- **Random-fold probes are retired for accessibility claims.** Cross-construction probes (fitted
  on A) score below the native head on C/D (0.93 against 0.99). "Present but not accessed" is
  not supported.
- **Every sprint is now reproducible bitwise from (parent, spec),** verified at run time.
  Rejected digests are kept in `decisions.jsonl`.

## 8. Developmental expenditure (`results/expenditure.json`)

| | Q1 total |
|---|---|
| Sprints attempted | 44 (19 interventions and replicates, 25 controls) |
| Gradient updates attempted / accepted | 1,050 / 75, plus one promoted direct edit |
| Training CPU | 196 s (includes about 4 s of name-pool construction per sprint) |
| Diagnostic CPU | about 3,500 s (18× training; pre-Amendment-5 sprints estimated) |
| Researcher modifications | 9 amendments, 4 instrument corrections, 3 insertions and 1 edit promoted |

Accepted updates are developmental age, not cost. Observation, not training, is the dominant
expense, and this is exactly the cost UNI05 (economical observability) has to reduce.

## 9. Where this leaves the research objective

| Capability | Status |
|---|---|
| Persistent computational machinery | demonstrated within bounded tasks |
| Supervised neural geometric development | preliminary evidence: targeted relationships (type strength, membership independence) changed measurably |
| Generalizable semantic comprehension | not yet: language-only novel-construction competence ≈ 49% (C 98/200 with K ablated); paraphrase geometry unchanged by development |
| Grounded generation, native execution, endogenous observation and intervention, autonomous cumulative intelligence | not demonstrated |

**Candidate next investigations,** to be chosen after inspection:
1. **Intent errors, now the dominant residual (43/1,122 C sentences), are lexically cued.** The
   review's I/B/V separation suggests reading intent from the verb's relation to the operand,
   not from sentence-initial words.
2. **Semantic convergence as a training objective,** not only a measurement. Paraphrase pairs
   *from training frames only* are pulled together relative to minimal meaning changes. This is
   the first intervention aimed at C_θ itself.
3. **Stream replicates for every promotion that rests on a small effect.**

**Not done:**
- The Q0 Run 1 bitwise replay was not re-run in this period. The only model change (the operand
  head) is inactive in states that lack it, and every canonical checkpoint restores to its
  digest.
- No Lean was compiled.

## 10. Final rounds (S13, S14; three seeds each, matched controls)

| dev / 200 (seeds 713 / 714 / 715) | C | D | F | G | Target metric |
|---|---|---|---|---|---|
| conventional control | 137 / 135 / 135 | 135 / 139 / 139 | 45 / 47 / 49 | 200 / 199 / 199 | novel-frame ratio 0.69 |
| S13 token-level intent head | 145 / 141 / 138 | 149 / 145 / 140 | 74 / **57** / 82 | 199 / 194 / 199 | "now forget N" 0/43 on every seed |
| S14 semantic convergence | 128 / 140 / 137 | **110** / 141 / 135 | **21** / 67 / 75 | 197 / **178** / 199 | novel-frame ratio **0.08 / 0.08 / 0.07** |

- **S13 rejected.** Its predicted repair did not happen, and one seed broke F.
- **S14 rejected, but it is the most interesting negative result in Q1.** It was trained only on
  training-frame paraphrases, yet it reorganized the pooled geometry so that meaning changes
  dominate form on unseen frames as well:
  - the novel-frame ratio fell from 0.67 to 0.07 on all three seeds;
  - the operation-change distance grew from 0.018 to 0.24, while the name distance stayed at
    0.002;
  - the mechanism is expansion of meaning differences, not contraction of paraphrases: the
    novel-frame paraphrase distance stayed at about 0.012.
  - It cost episode competence on every seed. The pooled representation is shared by the intent
    head and is the mean of the token states the role head reads, so the objective competes with
    token-level decisions at this weight.
