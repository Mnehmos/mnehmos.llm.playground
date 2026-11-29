# CDC-B17 — Hypothesis-space development and countermodel-directed discovery
Coordinator review only; no promotion or merge. Actual B14 native checkpoints and A15 optimizer states remain unrecovered; B17 is a continuation of the B15/B16 discrete experimental branch, not of the native neural learner. B14 branch search empty, no B14 or A15 Library folder in the CDC listing. Prior B16 report reviewed. B17 protocol committed before primary execution; follow-up protocol committed after primary and before audit execution.

## Primary findings
900 initial syntactic candidates represent 420 distinct tables. A supplied production rule lazily extends a latent expression with another binary operation and consumer; 144 templates, 21,600 possible syntaxes, 4,727 distinct expansion tables. There are 142 eligible target templates. Forty-eight independent seeded six-task curricula: 240 targets outside the original bank but inside the expansion bank, 48 outside both banks. Same twelve observed labels and 157 held pairs per task, fixed 8+4 challenge split. Full-domain correctness follows from agreement on the 12 observed and all 157 held pairs. 2,016 policy decisions. Each bounded expansion gets up to 2,400 syntax previews; initial bank up to 900. Full-cap reference has 21,600 expansion previews available, stops at first matching syntax and is not an equal-budget or exhaustive-certification comparison.

| Policy | Correct /240 in expansion bank | False accepts /288 total | Expansion previews /288 | Primitive invocations /288 |
|---|---:|---:|---:|---:|
| Initial bank only |0|21|0|837255|
| Eager bounded |58|28|594674|3341605|
| Cold triggered |57|29|557817|3369467|
| Persistent template counts |75|29|502477|3114186|
| Learned ranker |63|29|531153|3264593|
| Hybrid |64|30|522753|3222265|
| Full-cap cold reference |210|41|2401110|11694995|

Persistent counts: 31.58% more correct than bounded cold triggered, 9.92% fewer expansion previews. Initial search costs identical among triggered methods: 244,476 base previews across 288 tasks, except eager and base-only order differences. All receive 3,456 observation exposures each, shared tasks across arms (not 7 independently collected data sets). Learned ranker uses 19 scalars, 38,448 template score evaluations and 3,591 online updates; hybrid 38,448 and 3,537. Those operations, search sorting, feature allocation and verification excluded from primitive call counts. No exact lifecycle FLOP, runtime or parameter matching. Offline target equivalence/exclusion used 22,575 full tables and 14,969,006 primitive invocations; none accessible to search policies. This is separate experimental setup work. Candidate policies evaluate their own syntax lazily from observations. Final memory and learned weights recorded per curriculum. The memory store is symbolic; actual heap memory not measured.

| Phase | Cold | Persistent counts | Learned | Hybrid |
|---|---:|---:|---:|---:|
| First /48 |11|11|11|11|
| Related /96 |20|33|27|30|
| New template /48 |14|14|11|9|
| New-template related /48 |12|17|14|14|

Template counts improve same-template transfer, not first encounter with a different template. Template ID is syntax and is not uniquely identifiable from a function table. Initial bank falsely accepts 21 tasks, including 15 expansion-bank targets. Triggered policies never expand in these cases, a failure of the trigger itself. In 267 tasks initial bank exhausted without a fit; bounded policies expand autonomously only under that predefined rule. Eager vs triggered comparable (58 vs 57 qualifications) on a target mix deliberately containing no initial-bank true targets; cannot claim general superiority of triggered expansion. Full-cap cold finds a consistent syntax on all 240 representable targets, but 30 are wrong on held pairs, even without search-budget limitations. Out-of-bank false accepts: 6 base-only, 8 each eager/cold/persistent/learned, 9 hybrid, 11 full-cap. Enlarging the bank does not automatically improve reliability.

## Countermodel-directed falsification follow-up
Reloaded 104 accepted persistent-counts decisions, exactly replayed initial observation consistency and full-domain qualification 104/104; 75 true, 29 false (including both representable and outside-bank targets). Split previously unused 157 points into 48 audit-pool, 109 terminal held. The earlier primary exam was already run, so this is a new deterministic partition of previously examined outcomes, not an independently custodial fresh test. Audit algorithm selects only from pool and reads actual labels only when queried. Generate local alternatives by replacing a consumer or one operator, or appending one primitive. Keep those consistent with observed data; query maximal disagreement with the incumbent, random fallback when no disagreement is informative.

| Additional cap | Random false retained | Countermodel false retained | Random labels | Countermodel labels |
|---|---:|---:|---:|---:|
|0|29|29|0|0|
|1|21|14|104|104|
|2|19|11|200|193|
|4|14|10|385|364|
|8|11|8|734|698|

All 75 true accepted candidates preserved by every audit. At cap 2, countermodel audit attains same false-retention count as random cap 8 (11), with 193 vs 734 labels, but not necessarily the same cases. Full cap 8 audit: random 2,823 primitive invocations; countermodel 102,280 invocations and 41,728 scoring comparisons; 4,456 mutation syntaxes generated, 188 initial surviving syntaxes (not deduplicated), 677 fallback queries out of 698. Prefix-specific computational counters not recorded, so no total-cost claim for cap 2 versus random cap 8. Audit rejection is not new acquisition; no repair attempted. True candidates always pass noiseless labels by construction. Terminal false counts equal full-domain false counts for retained candidates in this sample. No universal certificate and no claim that local mutation space contains the actual target.

## Mathematical interpretation
Let H_t be the current hypothesis bank and E_t the set consistent with observations. E_t empty implies the current bank is insufficient under deterministic/noiseless data and exact search, but E_t nonempty (even singleton) does not imply adequacy. The converse failure motivates active countermodel tests. A production grammar G expands the bank; a persistent distribution over productions can reduce enumeration work for related target families. It has not been shown to reduce cost for independent families or improve G itself. For a selected h and consistent countermodels A, choose q maximizing sum_{a in A} 1[a(q) != h(q)]. This is a heuristic depending on the chosen alternatives, not a risk probability or guaranteed detector. Equivalent duplicate syntaxes may bias it. Budget choice must include computational generation, scoring, label expense, and verification.

## Next target
B18: mismatch-driven repair and generative abstraction. Rather than discarding a rejected hypothesis, retain failed computation, contradictory observations and its causal substructure; infer targeted grammar edits from residual patterns, test on changed-template tasks and independently generated deeper families. Compare restart, local repair, persistent syntax, learned edit policy and fixed full grammar expansion, with matched acquisition and verification budgets. Require improvement in generator rather than simply library size. Native B14 recovery remains an independent gate. Full universal 18-cell neural ADS matrix, native optimizer continuation, causal neural execution, exact FLOP match and communication GIFs remain incomplete. No RSI or autonomous grammar invention claim.

## Reproduction
node research/cdc-b17/pilot.js > reproduced.json
node research/cdc-b17/audit.js > reproduced_audit.json
Primary data split across summary.json, targets.json, states.json, rows_0/400/800/1200/1600/2000.json; audit consumes the committed rows and targets. Source was executed as committed before recording outputs. No historic model or optimizer files changed.

## KISS
We tested whether a system could discover computations missing from its original library. Instead of immediately storing thousands of additional functions, it generated new candidate programs when the original library could not explain observations. Remembering which construction patterns had worked increased successful acquisitions from 57 to 75 under the same search cap, while reducing candidate previews. The benefit was concentrated in related tasks; the system did not become better at discovering a different construction pattern on first encounter. An additional experiment generated competing explanations to challenge selected answers. Two extra observations rejected as many incorrect answers as eight random observations, but generating the alternatives required more computation. These findings separate extending a library, learning which extensions are useful, and improving the machinery that generates extensions. We demonstrated only the first two within a supplied grammar, not the invention of new mathematical primitives, unrestricted neural development or recursive self-improvement.

Social: A bounded system expanded its hypothesis space when its initial library failed. Retaining production patterns raised exact acquisitions 57→75, with 10% fewer expansion previews. Countermodel audits caught errors with fewer labels but higher computation. No RSI claim.
