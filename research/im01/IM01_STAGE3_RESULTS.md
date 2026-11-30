# CIE-IM01 Stage 3: results (3A, 3B/3C, 3B-R, 3D, 3A-V)

## Provenance

**Registration.** `IM01_STAGE3_REGISTRATION.md`:
- §3A at `83bfdee`, before any Stage-3 run;
- §3B/3C at `f6d3122`, before any 3B code was run.

**Code.**
- Runners: `run_stage3a1.py`, `run_stage3a2.py`, `run_stage3a2_baseline.py`, `run_stage3b.py`.
- Modules: `im01/discover.py`, `im01/targets2e.py`; `im01/construct.py`, extended with backward-compatible arguments.

**Records.** `runs/stage3/`. The two 3A-1 pool pickles (about 50 MB together) can be regenerated with
`python run_stage3a1.py pool default|nonzero_b`. They are git-ignored; their logs are committed.

**Governing distinction** (the owner's): *reliable mathematical execution* is largely established. *Reliable
mathematical intelligence* is not.

Stage 3 tests two narrower questions:
1. Can the system **choose its own observations** well enough that consistency implies correctness?
2. Can it **acquire a procedure** (an algorithm that works for every length) from input/output behaviour, and then
   run it natively?

---

## KISS summary

1. **Choosing its own examples fixed the wrong-formula problem.** When the system picked the inputs that best split
   its remaining candidate formulas, it built the right formula for all 16 in-grammar targets. It needed a median of
   3 extra examples, at most 7. The Stage-2 mistake did not recur. With 12 random examples, the same mistake happened
   again.
2. **Counterexamples alone did not teach the trial-and-error learner to multiply.** Penalising the "answer b"
   shortcut made the policy stop using it, but it switched to other shortcuts. Accuracy did not change, and it still
   could not multiply long numbers.
3. **Given recursion templates, the system found the algorithms itself.**
   - We supplied three loop shapes: "process the bits of b", "Euclid-style descent" and "count up to n".
   - Within them, the system found from examples the rule that makes each target work. For multiplication that rule is
     "double, and add a when the bit is 1".
   - It also found popcount, parity, gcd, factorial, powers, 2ⁿ and triangular numbers.
4. **Discovered algorithms became part of the model.** Each one was compiled into new instructions inside the model.
   Run by both the programmed and the trained cell, every one was exact on new inputs, up to 32-bit numbers.
5. **The system refused when nothing fit.** That covered (a·b) mod m, which is too complex for the size limit,
   Fibonacci, square root and division by 3. In every case where a wrong rule first looked plausible, running that
   rule on fresh inputs exposed it.

## Social summary (≤ 280 characters)

> Our tiny model now picks its own test examples: 16/16 formulas right, 0 wrong. Given three loop templates, it found
> multiplication, gcd, factorial and more from examples, compiled them into itself, and was exact up to 32-bit
> numbers. It refused Fibonacci and square root. Learning by reward alone still failed.

---

## 3A-1. Active queries for construction

**Pool.** Bottom-up enumeration over 4 seed inputs plus 72 probe inputs, all values computed neurally.

| pool | generated | distinct | cell evaluations |
|---|---|---|---|
| default | 97,139 | 36,306 | 1.11 × 10¹⁰ |
| b ≠ 0 | 109,142 | 43,283 | 1.25 × 10¹⁰ |

**Rule.** Query the probe that best splits the 64 smallest consistent programs. Stop once one program remains.

| | **active** | passive (12 random probes) |
|---|---|---|
| in-grammar correct (held-out exact on IM-P v3 and IM-T v5) | **16/16** | 15/16 |
| in-grammar spurious | **0** | 1 |
| outside-grammar abstain | 8/8 | 8/8 |
| queries, in-grammar | **median 3, max 7**; 0 for 2 targets whose 4 seed examples were already decisive | 12 |

**The passive failure.** Passive returned max(b, |a|) mod m for max(|a|, |b|) mod m, scoring 219/256 held-out. This
replicates the 2E failure in a different near-miss form. Active needed 4 queries to separate the true target from such
alternatives.

**Predictions.**
- P1 (active 16/16, 0 spurious): **met.**
- P2 (outside: abstain, or spurious): **met**, with 8/8 abstaining.
- P3 (median queries ≤ 6): **met**, at 3.
- P4 (passive has ≥ 1 spurious): **met.**

**Caveat.** The version space is the enumerated pool. Active querying guarantees uniqueness *within* the pool, not
correctness outside it. A target the grammar can express, but whose size exceeds 7, would still be missed or
misidentified.

## 3A-2. Counterexample-driven example selection for the learned scheduler

**The one change from 2C-L.** Half of each batch is drawn from instances where the current greedy policy fails, or
where a registered shortcut h ∈ {b, a, 0, a+b, max} disagrees with a·b. Everything else is identical to 2C-L, with
seeds 0–2.

| seed | "answer b" agreement at n = 4, 2C-L → 3A-2 | "answer 0" agreement, 2C-L → 3A-2 | accuracy at n = 4, 2C-L → 3A-2 | accuracy at n ≥ 12 |
|---|---|---|---|---|
| 0 | 0.45 → 0.27 | 0.00 → 0.00 | 0.21 → 0.20 | 0 |
| 1 | 0.52 → **0.06** | 0.00 → **0.23** | 0.25 → 0.25 | 0 |
| 2 | 0.23 → **0.06** | 0.29 → 0.00 | 0.21 → 0.23 | 0 |

Agreement is measured on instances where the shortcut differs from a·b. Both runs use identical measurement seeds
(21000+). The 2C-L baseline is in `stage3a2_baseline_2cl.json`.

**Predictions.**
- P1 ("answer b" agreement falls): **met for 3/3 seeds.**
- P2 (no length generalisation): **met.**

**The substitution effect.** Seed 1's policy moved from "answer b" to "answer 0". "0" was *in* the discriminating set,
but the 50% random half of each batch still rewarded it often enough to keep it.

Discriminating observations change *which* shortcut is learned. They do not create a procedure. This is the negative
the owner anticipated, and it motivates 3B.

---

## 3B/3C. Algorithm discovery within supplied schemas, falsification and native integration

**Supplied, and labelled as programmed:** three recursion schemas.

| schema | form |
|---|---|
| S1 | fold over the bits of b: f(a, b) = g(f(a, ⌊b/2⌋), a, β, m) |
| S2 | Euclidean descent: f(a, b) = g(f(b, a mod b), a, b) |
| S3 | counted iteration: f(a, n) = g(f(a, n−1), a, n) |

Each schema comes with a loop template, and there is an expression-to-ISA compiler.

**Discovered from oracle observations:** the step function g (size ≤ 7) and the base case c (size ≤ 3).
- Every candidate value was neural.
- Every hypothesis was compiled into ROM and **executed on the neural machine** on 32 fresh inputs. Mismatches became
  counterexample rows.
- **Template check (infrastructure, not discovery):** the three templates were verified with hand-written step
  functions before any discovery (32/32 each).

| target | result | schema | c, g (discovered) | held-out (IM-P v3 and IM-T v5, 256 each) | ROM instructions added |
|---|---|---|---|---|---|
| **a·b** | **accepted** | S1 | 0, **x + (x + a·β)** | **exact at 8, 16 and 32-bit b** | 51 |
| popcount(b) | accepted | S1 | 0, x + β | exact at 8, 16 and 32 | 37 |
| parity(b) | accepted | S1 | 0, **\|x − β\|** (XOR on {0, 1}) | exact at 8, 16 and 32 | 40 |
| b (ident) | accepted | S1 | 0, x + (x + β) | exact at 8, 16 and 32 | 44 |
| gcd(a, b) | accepted | S2 | a, x | exact at 8, 16 and 32 | 54 |
| n! | accepted | S3 | 1, x·n | exact for n ≤ 31 | 40 |
| aⁿ | accepted | S3 | 1, x·a | exact for n ≤ 31 | 40 |
| 2ⁿ | accepted | S3 | 1, x + x | exact for n ≤ 31 | 40 |
| T(n) | accepted | S3 | 0, x + n | exact for n ≤ 31 | 40 |
| n² | accepted, **degenerate** | S2 | 0, **b·b** (x unused) | exact at 8, 16 and 32 | 60 |
| (a·b) mod m | **abstain** | — | S1 and S2 each found a consistent candidate. Execution gave 16 and 20 mismatches, and no candidate survived round 2 | — | — |
| Fibonacci (control) | **abstain** | — | no consistent g in any schema | — | — |
| isqrt (control) | **abstain** | — | an S3 candidate was falsified (28 mismatches) | — | — |
| ⌊b/3⌋ (control) | **abstain** | — | an S3 candidate was falsified (23 mismatches) | — | — |

**Predictions.**

| | prediction | outcome |
|---|---|---|
| P1 | 9 of the 10 non-mulmod targets accepted and exact | **met and exceeded: 10/10.** One of the ten (n²) is degenerate |
| P2 | (a·b) mod m abstains | **met** |
| P3 | controls abstain or fail held-out | **met: 3/3 abstained, 0 spurious accepted** |
| P4 | some target needs falsification round > 1 | **met in the weaker sense only.** Counterexamples were used 4 times, every time to *reject* a spurious hypothesis. No target was *repaired into acceptance* by counterexample rows |
| P5 | MUL discovered and exact at 32-bit b | **met** |

**Why the multiplication result matters.**
- **Contrast with learning by reward.** The same recurrence that 2C-L and 3A-2 never learned (shift-and-add) was found
  from **52 oracle queries** in one round. It was compiled into a 51-instruction native procedure and is exact at 32-bit
  operands on both the programmed and the trained cell.
- **The caveat.** The *shape* of the recursion was given, and the system found its *content*. Search over shapes
  (the outer structure of the procedure) is the open problem.

**Degenerate acceptances.** When a target is directly expressible, a schema can be "satisfied" by a g that ignores the
recursive value x. n² is the example. A stricter acceptance rule, requiring g to depend on x, is proposed for 3D.

**Cost.**
- **Discovery:** candidates per target range from 182 (n!) to 359,262 (the abstention on (a·b) mod m); see the JSONs.
- **Held-out execution:** S3 procedures are slow (n! at n ≤ 31: hundreds of seconds per model), because static widths
  grow under repeated multiplication.

---

## Open problems this stage exposes

1. **Schema discovery.** The decisive inductive bias (which recursion shape to use) was supplied. The next honest
   step is a *search over schemas*: for example, a small grammar of loop templates verified by the same falsification
   loop.
2. **Two-state recursions.** Fibonacci and ⌊b/3⌋ need a pair state, so the schema vocabulary is too small for them.
3. **Size limits.** (a·b) mod m needs a step function of size 9. Active queries and observation-guided inversion
   (2E-c) could reach it more cheaply than enumeration.

## 3B-R. Stricter acceptance: "g must contain x" (negative)

**The rule, and how it was satisfied.** The rule was registered to exclude degenerate recursions.

**What happened on n².**
- **Under S2:** the system returned **g = max(x, b·b)**. Here x = (a mod b)² ≤ b², so g ≡ b²: the rule is satisfied
  *syntactically*, but the recursion is still degenerate *semantically*.
- **Held-out:** exact, at every width.
- **Prediction** (a genuine recurrence is found): **not met.**

**A methodological note made along the way.** Observational-equivalence deduplication collapses degenerate and genuine
programs that share a value vector. The rule therefore needed deduplication keyed on (value vector, contains-x), now
implemented as `construct.enumerate_pool(flag_var=…)`.

**Lesson.** Acceptance rules about *structure* must be **semantic**: for example, the output must change when x is
perturbed on the observed rows. A syntactic rule invites exactly this kind of gaming.

## 3D. Discovered procedures as construction primitives

**Set-up.**
- **New grammar** G⁺ = G + {GCD, POPC}. Both primitives are the 3B procedures, unmodified, executed natively and
  neurally inside candidate evaluation.
- **Pool:** size ≤ 5, with 2,248 distinct programs. GCD and POPC applications took 1.4 × 10¹⁰ procedure cell
  evaluations.
- **Constructor:** active queries.
- **Held-out runs:** the constructed program is compiled to native code with CALLs to the procedures, on IM-P v3 and
  IM-T v5.

| target | before (2E / 3A-1, grammar G) | **3D (G⁺, as registered)** | 3D + confirmation (3A-V) |
|---|---|---|---|
| gcd(\|a\|,\|b\|) | abstain | **GCD(a, b)**, 2 queries, exact | confirmed, 6 queries, exact |
| popcount(\|a\|) | abstain | **POPC(a)**, 4 queries, exact | confirmed, exact |
| gcd(\|a\|,\|b\|) mod m | n/a | **MOD(GCD(a, b), m)**, exact | confirmed, exact |
| popcount(\|a\|) + popcount(\|b\|) | n/a | **POPC(a) + POPC(b)**, exact | confirmed, exact |
| gcd(\|a\|, m) | n/a | **GCD(a, m)**, exact | confirmed, exact |
| popcount(\|a·b\|) | n/a | **POPC(a·b)**, exact | confirmed, exact |
| max(gcd, popc(b)) | n/a | abstain: the target has **size 6**, over the size-5 limit (a registration miscount) | abstain |
| a xor b, a//2, Collatz (controls) | abstain | abstain | abstain |
| **isqrt(\|a\|)** (control) | abstain | **spurious**: POPC(a − POPC(m)), returned on **0 queries**, 131/256 held-out | **abstain** (confirmation failed) |

**Predictions.**
1. 7/7 constructed: **not met**, 6/7. The 7th exceeded the registered size limit.
2. Controls 4/4 abstain: **not met**, 3/4, because of the isqrt spurious construction.
3. Median queries ≤ 6: **met**, at 1.5.

**What it shows.** Procedures discovered in 3B are **reusable knowledge**. They extend what the constructor can
express, so targets that had to be refused before are now built and executed exactly. Each discovered procedure is
called natively, on both the programmed and the trained cell.

## 3A-V. Confirmation queries before acceptance

**Rule.** Once the version space holds a single program, it must also match 4 random unrevealed probes before it is
accepted.

| | result | predicted |
|---|---|---|
| 3A-1 | unchanged: 16/16 correct, 0 spurious, 8/8 outside abstentions | **met** |
| 3D | **isqrt becomes an abstention**; all 6 correct constructions are unchanged | **met** |
| cost | exactly 4 extra queries per accepted target | **met** |

**The general point.** Uniqueness inside a hypothesis space is evidence of correctness only if the target is in that
space. Confirmation on fresh observations is the system's own check on that assumption.

## Next (to be registered)

1. **A semantic acceptance rule** for recursions (from 3B-R).
2. **Schema search:** a small grammar of loop templates, using the same falsification loop.
3. **Two-state recursions:** Fibonacci and ⌊b/3⌋.
4. **Larger step functions:** (a·b) mod m, reached by guided inversion.
5. **Competition track (3F):** a formal problem language, and a labelled human-translated diagnostic subset.
