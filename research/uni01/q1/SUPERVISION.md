# UNI01-Q1 — Supervision ledger

The canonical learner continues from the Q0 state. Every sprint is 25 updates from a
full snapshot (θ, Ω, RNG, K, G, M) and is measured on the **dev** suite only. A sprint is
then promoted or rejected by an explicit decision (`decisions.jsonl`, also appended to
the state's ledger M). Rejected candidates are deleted after the decision, since each can
be regenerated from its parent and spec (`specs/`); the boundary records
(`boundaries/*.json`) are kept.

The canonical state is given by [`state/CANONICAL.json`](../state/CANONICAL.json):
`q1_b100`, 1,325 accepted gradient updates plus one promoted direct edit (boundaries 75 and 100).

From Amendment 5 on, every sprint also records: matched conventional control, insertion and
incumbent preservation, transactional restore, bitwise reconstruction from (parent, spec),
gradient interference, cross-construction/LOCO probes, counterfactual substitutions and causal
ablation of inserted components (`boundaries/<sid>.json`, key `extended`).

## Boundary table (dev suite, episodes correct / 200)

| Boundary | Parent | Intervention | A | B | C | D | E | F | G | inv C | Q0 devA/devB | grad cos id/sem | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b000 | — | canonical after Q0 | 200 | 200 | 0 | 0 | 98 | 0 | 168 | 0.86 | 1.0/1.0 | — | baseline |
| s01 | b000 | type head only (role = slot × type) | 200 | 200 | 3 | 3 | 104 | 1 | 139 | 0.85 | 0.994/0.988 | −0.74→−0.59 | rejected |
| s02 | b000 | K-binding input + type head + context dropout 0.3 | 200 | 200 | 40 | 37 | 42 | 0 | 181 | 0.74 | 1/1 | −0.14→−0.09 | **promoted → b025** |
| s02a | b000 | control: K-binding + type, no dropout | 200 | 200 | 4 | 5 | 130 | 0 | 165 | 0.74 | 1/1 | −0.14→−0.09 | rejected |
| s02b | b000 | control: dropout only | 200 | 200 | 0 | 0 | 62 | 0 | 181 | 0.93 | 1/1 | −0.14→−0.01 | rejected |
| s02c | b000 | control: K-binding + dropout, no type | 200 | 200 | 5 | 8 | 44 | 0 | 191 | 0.80 | 1/1 | −0.14→−0.01 | rejected |
| s03 | b000 | s02 + centre-identity dropout 0.15 | 197 | 199 | 15 | 17 | 92 | 0 | 124 | 0.75 | 0.988/0.963 | −0.14→−0.05 | rejected |
| s04 | b025 | milder deconfounding (ctx 0.1, id 0.05) | 199 | 195 | 118 | 128 | 111 | 24 | 123 | 0.91 | 0.988/0.988 | −0.09→−0.06 | rejected |
| s05 | b025 | s04 with value loss masked on withheld tokens | 200 | 200 | 121 | 125 | 125 | 76 | 154 | 0.90 | 1/1 | −0.09→+0.15 | rejected |
| s06 | b025 | s05 + value-from-identity head | 200 | 200 | 121 | 126 | 125 | 80 | 193 | 0.90 | 1/1 | −0.09→+0.14 | **promoted → b050** |

The gradient-cosine instrument is reported raw. Near convergence the identity and
semantic gradients are tiny and partly cancel, so their cosine is weakly informative. s01
measured only the new head's parameters, so it is not comparable with the other rows.

## Decisions and reasoning

- **s01 rejected.** Value-versus-name type cannot be read from the existing embedding: t("seven") = −0.66 versus t("teno") = −0.43. Even a perfect type factor would not produce REF where the slot head never proposes it ("of teno": ARG +6.3, O +4.6, REF outside the top two).
- **s02 promoted, with a recorded debt.**
  - It is the only intervention that moved the target panels (C 0 → 40) while keeping A, B and the Q0 gates exact.
  - It halved E. Amendment 2 was added so that the next promotion must repay that debt.
- **s02a / s02b / s02c (matched controls).**
  - The C gain needs all three components together.
  - Context dropout alone causes the E regression.
  - K-binding plus type without dropout improves E.
- **s03 rejected.** Symmetric (centre-identity) deconfounding restored role accuracy but broke A and the Q0 gates.
- **s04 rejected.** The largest gains so far, but G, B and the Q0 gate regressed. Diagnosis: withheld-identity tokens still received value supervision, which taught "multiplies by ⟨x⟩ ⇒ 2–5".
- **s05 rejected.** The supervision fix restored A, B and the Q0 gates. G still regressed: values were read from context in multiplier slots never seen with 6–9.
- **s06 promoted.** A numeral's value is context-independent, so it was factored into an identity path. Every panel is now at or above both its boundary-0 and parent levels.

## Open errors at b050 (dev, inspected)

| Panel | Dominant error | Count |
|---|---|---|
| C | REF read as ARG in "the result of N ( x )" | 83 |
| C | intent: "now forget N" read as REV; "now N is an operation that" read as DEF | 23 / 20 |
| F | unseen function word in the name slot ("routine" → NEW); name → O | 62 / 50 |

## Boundaries 50 → 100 (Amendment 5 work order)

Columns: dev episodes / 200; role invariance when the K bit of every name is flipped (C, D);
C and D with the K-bit input ablated; Q0 gates; fraction of incumbent role decisions unchanged.
b050 reference: invariance C 0.54, D 0.53; K-ablated C 12, D 9.

| Sprint | Parent | Intervention | A | B | C | D | E | F | G | inv C | inv D | C −K | D −K | Q0 | incumbent | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s07_conv | b050 | matched conventional control (plain training) | 200 | 200 | 138 | 137 | 131 | 40 | 199 | 0.63 | 0.63 | 38 | 32 | 1/1 | 1.0 | control |
| s07 | b050 | counterfactual membership (p 0.5) | 200 | 200 | 122 | 127 | 137 | 52 | 199 | 0.65 | 0.65 | 37 | 29 | 1/1 | 1.0 | rejected |
| s07b | b050 | s07 + context dropout 0.3 | 200 | 200 | 91 | 97 | 130 | 5 | 199 | 0.64 | 0.63 | 17 | 24 | 0.994/1 | 1.0 | rejected |
| s07c | b050 | K-bit quarantine (function-changing) | 200 | 200 | 27 | 27 | 113 | 3 | 196 | 1.00 | 1.00 | 27 | 27 | 1/1 | 1.0 | rejected (evidence) |
| s08 | b050 | operand head + counterfactual membership | 199 | 200 | 128 | 130 | 124 | 0 | 197 | 0.56 | 0.57 | 5 | 10 | 0.994/0.988 | 0.9998 | rejected |
| s08a | b050 | operand head only | 200 | 200 | 146 | 146 | 142 | 26 | 194 | 0.63 | 0.62 | 33 | 43 | 0.994/0.963 | 0.9998 | rejected |
| s10_edit | b050 | direct edit t → 6t, no gradient | 200 | 200 | 128 | 129 | 124 | 78 | 180 | 0.86 | 0.87 | 106 | 117 | 1/1 | 1.0 | rejected |
| s10_grad | b050 | type head only, 25 updates | 200 | 200 | 127 | 130 | 126 | 79 | 193 | 0.76 | 0.75 | 73 | 69 | 1/1 | 1.0 | **promoted → b075** |
| s10b | b075 | direct edit t → 2t, no gradient | 200 | 200 | 127 | 130 | 126 | 77 | 197 | 0.84 | 0.86 | 98 | 108 | 1/1 | 1.0 | **promoted → b100** |

Every Amendment-5 sprint reconstructed bitwise from its parent and spec, and every parent
restored to its digest afterwards.

### Decisions and reasoning (b050 → b100)

- **Pre-sprint measurement changed the work order.** Intent was already invariant to K (1.00).
  Roles were not: the C/D gains rested on a membership shortcut (Amendment 5).
- **s07 / s07b rejected; predictions failed.** A counterfactual curriculum cannot remove a
  shortcut that is only used off-distribution: on training constructions the bit is already
  ignored, so flipping it there yields almost no gradient. Adding context dropout did not help.
- **s07c (evidence).** With the K pathway removed, language alone gives C 27/200 at b050.
- **s08 / s08a rejected.** The shared operand head raised C/D episodes (s08a 146/146) but only
  through the membership shortcut (invariance unchanged) and at the cost of F and the Q0 gate.
- **Diagnosis before S10.** 66 of the 80 REF tokens naming an *undefined* procedure were read as
  ARG (17 of 732 for defined names). The type head already says "name" (t ≈ −2.4); its penalty
  was too weak to override the slot head.
- **s10_edit rejected.** Scaling the type factor (α chosen on incumbent decisions only) removed
  every REF→ARG error on C/D but amplified a latent type error (t(seven) −1.1 → −6.6), costing G.
- **s10_grad promoted.** Gradient training of the type head corrected the latent errors
  (t(seven) → +1.06) and halved shortcut dependence.
- **s10b promoted.** The same edit rule on the corrected head (α = 2) brought invariance to
  0.84/0.86 and K-ablated C to 98 with no panel regression and no incumbent decision changed.

## 2³ factorial at boundary 0 (Amendment 6; light measurement)

K = K-bit input, T = type head, D = context dropout 0.3. Same runner, 25 updates, lr 3e-3.

| Arm | K | T | D | C (seed 702) | C (703 / 704 / 705) | E (702) |
|---|---|---|---|---|---|---|
| f000 | – | – | – | 0 | 0 / 0 / 0 | 99 |
| f001 | – | – | ✓ | 0 | | 62 |
| f010 | – | ✓ | – | 0 | | 106 |
| f011 | – | ✓ | ✓ | 0 | | 67 |
| f100 | ✓ | – | – | 0 | | 112 |
| f101 | ✓ | – | ✓ | 0 | | 46 |
| f110 | ✓ | ✓ | – | 2 | 6 / 13 / 9 | 106 |
| f111 | ✓ | ✓ | ✓ | 3 | 11 / 7 / 4 | 45 |

- **The K×T interaction is real but small**: C ≈ 2–13 with K and T together, and 0 for every
  other arm. Dropout adds nothing to C and is the sole source of the E loss (every D arm loses
  about 40–65 episodes).
- **The original s02 result (C 40) was a favourable draw.** On five streams the same recipe
  gives C 3–40, median 7. s02 was promoted from a single run, so its effect size was
  overstated about fivefold. From now on, a promotion that rests on a single-stream effect needs
  at least three stream replicates.
- **Correction to an earlier claim.** The type-head insertion is *not* exactly
  function-preserving. Digits carry the programmed t = +20, so their name-role logits shift by
  about −19.3 and value-role logits by +0.69. Every decision is unchanged at insertion
  (`insertion_decisions_exact` true), but "logits shift exactly 0 at insertion" was false for
  digit tokens. The K-bit, value-identity and operand insertions are exact.

## Open errors at b100 (dev, inspected)

- REF→ARG on C fell from 83 (b050) to 7 (6 undefined, 1 defined); on D from 89 to 12. C/D
  episodes did not rise, because other errors in the same episodes remain.
- **Intent is now the dominant error:** 43 of 1,122 C sentences and 39 of 1,122 D sentences
  ("now forget N" → REV, "now N is an operation that" → DEF). It is lexically cued and unchanged
  since b050.
- In F, unseen function words take the name slot.
- Panel F remains the least stable panel (0–80 across arms from the same parent).

## Final rounds and closure (Amendment 9)

| Sprint | Seeds | Verdict | Reason |
|---|---|---|---|
| c13 | 713–715 | control | matched conventional training |
| s13 | 713–715 | rejected | F 77 → 57 on seed 714; intent target not above control on 713/715; "now forget N" 0/43 |
| s14 | 713–715 | rejected | target met on all seeds (ratio 0.67 → 0.07–0.08); Amendment 2 fails on all seeds |

Q1 closed at `q1_b100`. Test measured once: C 21, D 19 (dev 127, 130). Q1-a, Q1-c and Q1-d are
met; Q1-b and Q1-e are not. The test suite is now spent.
