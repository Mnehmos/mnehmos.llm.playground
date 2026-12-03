# UNI01-Q1 — Supervision ledger

The canonical learner continues from the Q0 state. Every sprint is 25 updates from a
full snapshot (θ, Ω, RNG, K, G, M) and is measured on the **dev** suite only. A sprint is
then promoted or rejected by an explicit decision (`decisions.jsonl`, also appended to
the state's ledger M). Rejected candidates are deleted after the decision, since each can
be regenerated from its parent and spec (`specs/`); the boundary records
(`boundaries/*.json`) are kept.

The canonical state is given by [`state/CANONICAL.json`](../state/CANONICAL.json):
`q1_b050`, 1,300 accepted updates.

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
