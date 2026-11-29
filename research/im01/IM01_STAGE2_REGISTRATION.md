# CIE-IM01 Stage 2 — registration (before any Stage-2 run)

**Authority.** The owner's Stage-2 authorisation (29 November 2026). Priorities 1–6, in the owner's order. Checkpoints
continue autonomously.

**Canonical lineages carried in, unchanged:**
- IM-P v1;
- IM-T v1 (superseded) and v2;
- IM-H v1.

Their checkpoints, sweep records (with checkpoints) and qualification records stay as committed. Stage-2 models are new
**versions** of the same lineages.

**Standing rules.**
- Register before execution.
- Preserve negatives.
- Each canonical version uses the `qual` panel once.
- No external mathematical strategy may sit in execution infrastructure. Generic tensor execution and data transport
  are allowed: copying, shifting, slicing, addressing a register or tape position, stack push and pop.

## 2A — Exact computational closure for trained and hybrid cells (Priority 1)

**Mechanism: native discrete state projection (vector quantisation).** After each cell step, the state is replaced by
the nearest code in a finite codebook C stored in the model and counted in its size:
s ← C[argmin_k ‖s − c_k‖].

**Codebook.** One centroid per (opcode, reference-automaton state), computed from reachable states on **dev-panel**
tapes. That gives at most 8 codes.

**Proposition 2 (necessary and sufficient condition; registered for audit).** For a cell f with projection π onto a
finite code set, exact recurrent execution for every length holds **if and only if** both of the following hold for every
code c reachable from the initial state and every input symbol x:
1. π(f(c, x)) = code(δ(ref(c), x));
2. the decoded output of f(c, x) equals λ(ref(c), x).

Here δ and λ are the reference automaton's transition and output functions.
- **Sufficiency** is by induction over positions.
- **Necessity:** a reachable code that violates either condition yields a finite input sequence on which the machine
  errs.

**Robustness margin.** The ratio of second-nearest to nearest code distance, together with the output-logit margin.

**Arms** (no retraining; projection added to the existing canonical cells):
- **IM-T v3** = IM-T v2 + projection;
- **IM-H v2** = IM-H v1 + projection.

**Certificate type E** (exact finite closure) on the code set. If certified, each version gets one-time qualification.

**Predictions.**
1. Both certify E for all 4 opcodes.
2. Both then qualify on the full qual panel. For IM-H this removes the Stage-1c long-length errors.
3. Codebook cost ≤ 8 × m × 32 bits.

## 2B — Audit note on Proposition 1 (Priority 1)

A separate document, `PROP1_AUDIT.md`, states the single-pass multiplication impossibility with every assumption made
explicit:
- state precision (finite bits);
- one pass;
- input order and access (interleaved LSB-first versus other orders; random access);
- output timing (online versus after input);
- memory.

It gives a proof for the stated model. It also gives **counter-cases** where the bound fails: unbounded-precision real
state, multiple passes, MSB-first with output after all input, and growing state. The proof is flagged for independent
audit by Neon and Agent V.

## 2C — Native computational scheduling (Priority 2: the architectural bottleneck)

**Mechanism.** A minimal **instruction-set architecture (ISA)**. The mathematical procedures become **programs stored in
a model ROM**, counted in the model, executed by a **generic executor**.

**Executor constraint.** The executor may only fetch instructions, read and write registers by index, address bits, push
and pop a call stack, and invoke one cell pass per arithmetic or logic instruction.

**All data-dependent decisions are neural:**
- **Control flow:** `BR c, L` branches on a bit computed by the cell.
- **Loop counters:** incremented and compared by cell passes.
- **Program counter:** updated by a cell SEL between the target and pc + 1.
- **Termination:** HALT is reached by a branch on a neural comparison of a counter with a width.

**Instruction set.**

| class | instructions |
|---|---|
| ALU (cell passes) | ADD, SUB, CMP (writes LT/EQ/GT bit registers), SEL |
| data transport | MOV, EXT (sign-extend to a register-held width), SHL by counter, GETBIT by counter, INSBIT (shift in a bit), CONST, WIDTH (a register's width as a tape) |
| control | BR, JMP, CALL, RET, HALT |

**Programs.** All 18 Level-1 operations, written once in the ISA, with shared subroutines (NEG, ABS, DIVMOD) reached by
CALL. The trained and hybrid models run the **same ROM programs on their own cells**. The ROM is the procedural
knowledge, now inside the model. The trained and hybrid models learn their cells, not their programs; learned programs
are the subject of 2C-L.

**Accounting** (each item reported separately):
- cell bits;
- **ROM bits:** instruction count × bits per instruction, with the instruction encoding's field widths documented;
- **generic executor** description length: minified bytes of the executor's instruction-semantics code, labelled
  *generic infrastructure*;
- working memory;
- cell passes per operation.

**Predictions.**
1. All 18 operations qualify on the qual panel through the native ROM programs. That is one qual use per new canonical
   version: **IM-P v2** and **IM-T v4**.
2. ROM ≤ 5,000 bits, against the 50,192-bit Stage-1 microcode.
3. The *mathematical-procedure* share of IM-P's complete-system size falls from 98% to ≤ 60%. Any remainder is mostly
   the generic executor, labelled as such.

**2C-L (learned scheduling; exploratory, registered).** A learned controller chooses one opcode per step from the
cell's opcodes, with REINFORCE and final-answer reward only. It is trained to multiply 2–4-bit operands and tested at
6–16 bits. Prediction: it fails to length-generalise, which would record that learning *procedures* from final answers
is not achieved by this method.

## 2D — Shared compositional mathematical representation (Priority 3)

**Mechanism.** A native **expression-evaluator program** in ROM: a postfix interpreter that reads expression tokens as
data, dispatches through neural CMP and BR comparisons on token codes, and keeps a value stack and an environment of
variable bindings (LET).

**Operations available inside expressions:** all 18 Level-1 operations plus POW, by repeated multiplication with a
neural loop.

**Benchmark (Level 2).**
- Random expressions over variables a, b, c, d with integer constants.
- **Training-free:** the programmed evaluator has nothing to learn, so "seen" and "unseen" refer to the
  **evaluation panels only**.
- Depth 1–3 is the familiar diagnostic; **depth 4–8** and **unseen operator combinations** are held out.
- 8-, 16- and 32-bit values.
- Polynomial evaluation of degree ≤ 6, and LET-bound reuse.

**Comparison with IM05** (shared multiplicative features, final-answer supervision): reported from IM05's own records
if they are supplied. Otherwise it is recorded as *not comparable here*.

**Prediction.** Exact on all held-out depths, structures and widths (IM-P v2 and IM-T v4).

## 2E — Independent strategy construction (Priority 4, first step)

**Task.** For an unknown target function f(a, b, m), given only input/output examples, the system must **construct** a
program (an expression) that computes f.

**Benchmark.**
- 24 targets: 16 inside a declared grammar of depth ≤ 3 over {+, −, ×, mod, min, max, abs} with constants {0, 1, 2},
  and 8 **outside** the grammar.
- 12 training examples and 256 held-out examples per target.

**Arms.**

| arm | description |
|---|---|
| (a) supplied expression | the execution baseline |
| (b) enumerative construction | breadth-first by size, first consistent program, executed on the neural machine |
| (c) observation-guided construction | candidate sub-expressions ranked by agreement with the examples on intermediate structure, for example linearity, modularity and sign tests |

**Measures:**
- correct construction (held-out exact);
- **abstention** on out-of-grammar targets (no consistent program found up to the size limit);
- candidates executed;
- cell passes.

**Distinguished claims.** "Executing a supplied expression" (a) versus "constructing one" (b, c). Both (b) and (c) are
programmed strategy generators. **No learned strategy generation is claimed in Stage 2.**

## 2F — Competition diagnostic (Priority 5)

**Diagnostic.** Held-out AMC 10/12 and AIME problems, recorded by year and problem number with official answers. The
problem text is not redistributed in the repository.

**Expected result.** Score **0 / N**, by construction. No IM model has a natural-language or diagram interface, and no
encoder maps such problems to its token language.

This is recorded as the **current distance to the frontier**. No competition capability is claimed from synthetic tasks.
A registered path forward (problem-to-program translation) is listed for Stage 3.

## 2G — Complete-system accounting (Priority 6)

Every Stage-2 model reports, each item separately:
- cell bits (learned and programmed);
- codebook bits;
- ROM bits;
- generic-executor bytes;
- register and stack working memory;
- cell passes per operation;
- latency;
- construction and verification cost.

**No compression in Stage 2:** capability is established first (owner's Priority 6).

## Addendum 2D-1 — evaluator implementation details (registered before any Level-2 run)

Written after IM-P v2 qualified in 2C and before any Level-2 code was run.

**ROM v2 = ROM v1, unchanged as a prefix, + EXPR module appended.** The 162 v1 instructions stay byte-identical. The
module calls only the v1 subroutines (NEG, ABS, MULS, DIVMOD) and inline ALU instructions.

**Executor additions (data transport only).**

| instruction | effect |
|---|---|
| TOK c, a, ip | reads token number ip of the expression text into two constant tapes (code, argument) |
| PUSH r / POP d | value stack |
| LDV d, i / STV i, s | variable environment addressed by index |

**Encoding.** The evaluator needs registers 32–63 and labels above 255, so ROM v2 uses 6-bit register fields and a
10-bit immediate: 39 bits per instruction for the **whole** ROM, with the v1 prefix re-encoded. The v1 figure of 33
bits per instruction is kept for comparison.

**SIMD semantics.** One expression per batch. The rows are independent assignments of the variables a, b, c, d. Token
dispatch is a chain of neural CMP-on-code and BR instructions, uniform across rows because the token tapes are
identical.

**Exact integer semantics.**
- Floor division and modulo.
- LT, EQ and GT return 0 or 1.
- POW takes a constant exponent k in 0…6.
- A row is *undefined* if any division by zero occurs anywhere in the evaluation (strict). The flag is OR-accumulated
  by neural SEL.

**Widths are static.** They depend only on the expression structure and the input width, never on data. A product is
truncated to w_a + w_b bits, which is exact because the true product fits.

**Level-2 panels.** Rows: 32 assignments per expression; values are uniform W-bit two's complement for W ∈ {8, 16, 32}.
Constants are integers in −8…15.

| family | contents | panel |
|---|---|---|
| F1 | random trees, depth 1–3 | dev, familiar diagnostic |
| F2 | random trees, depth 4–8 | **held out** |
| F3 | polynomials of degree ≤ 6 in one or two variables, as sums of c·x^i·y^j terms via POW | **held out** |
| F4 | LET-bound reuse: let u = e1 in e2(u), depth ≤ 6 | **held out** |
| F5 | unseen operator combinations: every tree contains a pair from {POW inside MOD, MOD inside POW, comparison inside MUL, ABSDIFF of products} | **held out** |

- **Operators:** ADD, SUB, MUL, DIVQ, MOD, MIN, MAX, ABSDIFF, NEG, ABS, LT, EQ, GT, POW.
- **Width cap:** expressions with a static width estimate above 256 bits are rejected at generation, for cost reasons.
  The rejection rate is reported.
- **Seed ranges:** dev 1xxxx, select 2xxxx, qual 3xxxx.
- **Qual panel:** 20 expressions per (family, W) for F2–F5, 32 rows each. One use each for **IM-P v3** (ProgrammedCell +
  ROM v2) and **IM-T v5** (IM-T v4 cell + ROM v2).

**IM05 comparison.** No IM05 records exist in this repository (searched), so it is recorded as *not comparable here*.

**Prediction.** 100% exact on every held-out family and width for both models, with the undefined flag agreeing on
every row.

## Addendum 2C-L-1: learned scheduling details (registered before any 2C-L run)

**Machine.** Four registers R0–R3, each a W = 2n + 2-bit tape. At the start R0 = a, R1 = b and R2 = R3 = 0, where a
and b are non-negative n-bit integers. The output is R2.

**Actions.** At each step the policy picks one action (opcode, dst, s1, s2), a factored space of 6 × 4 × 4 × 4.

| opcode | effect |
|---|---|
| ADD | dst ← s1 + s2 (cell pass) |
| SUB | dst ← s1 − s2 (cell pass) |
| SEL | dst ← (bit 0 of s2) ? s1 : 0 (cell pass) |
| SHL | dst ← s1 << 1 (transport) |
| SHR | dst ← s1 >> 1 (transport) |
| HALT | stop |

The episode is capped at 4n + 4 steps.

**Observation.** At each step the policy sees the previous action and, for every register, its zero flag (neural CMP EQ
with 0) and its bit 0. Control is per instance.

**Policy and training.**
- GRU policy, hidden size 64.
- REINFORCE with reward = exact final answer (0 or 1), a batch-mean baseline and an entropy bonus of 0.01.
- 3,000 updates of 256 episodes on n ∈ {2, 3, 4}, with seeds 0, 1 and 2.

**Evaluation.** Greedy decoding at n ∈ {2, 3, 4, 6, 8, 12, 16}, with 256 instances each from select-range seeds 2xxxx.
This arm is exploratory and is not a canonical model, so it makes no qual-panel use.

**Existence check.** A shift-and-add program exists in this action space and needs 4n + 1 steps. It is verified by a
scripted policy.

**Prediction (as registered).** Training-length accuracy is below 1 for at least 2 of 3 seeds, or it fails to
length-generalise to n ≥ 8.

## Addendum 2E-1: construction benchmark details (registered before any 2E run)

### Grammar and search

- **Grammar G.**
  - Leaves: a, b, m, 0, 1, 2.
  - Binary operators: +, −, ×, mod (floor), min, max.
  - Unary operator: abs.
  - Size is the number of nodes.
- **Inputs.**
  - Values: a, b ∈ [−16, 16] and m ∈ [1, 9].
  - Training examples: 12 per target, from seeds 1xxxx.
  - Held-out examples: 256 per target, from seeds 3xxxx.
  - Domain restrictions are applied for the outside targets only: b ≠ 0 for a//b, and |·| inputs for gcd.
- **Search rules.**
  - **Pruning:** a candidate is pruned if it is undefined (mod by 0) or has |value| ≥ 2^28 on any training example.
  - **Neural values:** every candidate value is computed by the neural machine in batched passes at a fixed 32-bit
    width.
  - **Strategy generator:** the decoded-value comparisons used for deduplication and consistency checks belong to the
    *strategy generator*. Its source is counted and labelled "programmed strategy generator".

### Arms

| arm | method |
|---|---|
| **(a) supplied** | The registered expression is executed on the held-out panel through the ROM v2 evaluator. In-grammar targets only. |
| **(b) enumerative** | Bottom-up enumeration by size up to **size 7**, with observational-equivalence pruning. Returns the first consistent program, otherwise **abstains**. |
| **(c) observation-guided** | Bottom-up pool up to **size 5**, plus one level of goal inversion driven by observations (below). Returns the first consistent program in pool-size order, otherwise abstains. |

Goal inversions for arm (c):
1. The goal f itself.
2. Subgoals f − ℓ, f + ℓ and ℓ − f, for each leaf ℓ, computed neurally on the target vector.
3. **O1:** if 0 ≤ f < m on every example, the template mod(X, m).
4. **O2:** if f ≥ 0 on every example, the template abs(X).

### Execution

The constructed program is compiled to tokens and executed on the held-out panel by **IM-P v3** and **IM-T v5**.
Correct construction means exact on all 256 held-out examples.

### Targets

**In-grammar (16):**
- a+b
- a·b
- a−b
- max(a,b)
- abs(a−b)
- (a+b) mod m
- (a·b) mod m
- a·a+b
- (a+1)·(b+1)
- min(a,b)·2
- abs(a)+abs(b)
- max(a,b)−min(a,b)
- (a·a) mod m
- (a−b)·(a+b)
- (a·b+1) mod m
- max(abs a, abs b) mod m

**Outside (8):**
- a//2
- a//b
- gcd(|a|,|b|)
- a xor b
- popcount(|a|)
- isqrt(|a|)
- a and b
- Collatz step

### Measures and predictions

**Measures:**
- correct constructions, wrong constructions (spurious: consistent on the training examples but wrong on held-out), and
  abstentions;
- candidates executed;
- cell evaluations;
- wall time.

**Predictions:**
1. (b) constructs all 16 in-grammar targets, since all are size ≤ 7.
2. (c) constructs at least 14 of 16, with fewer candidates executed than (b).
3. On the outside targets, both arms abstain on at least 5 of 8. Spurious constructions are possible for
   small-range targets such as popcount and are reported as errors.
4. (a) is exact on 16 of 16.

## Addendum 2A-R: counterexample-guided repair of the hybrid (registered before any run)

**Motivation.** IM-H v2 failed the 2A certificate on SUB at one reachable transition: borrow = 1, (a, b, c) = (0, 1, 1)
at the sign step, with output margin −5.65. The owner's Priority 1 asks for the hybrid's long-length failures to be
fixed. This arm attempts that repair under the following rules.

**Training rules.**
- No state supervision. Targets are task outputs only, exactly as in Stage 1.
- Every certificate counterexample is converted into an **input tape** by following the BFS parent pointers back to
  the initial state. The cond bit is held at its value in the failing step.

**Procedure.**
1. Start from IM-H v1's weights and IM-H v2's codebook.
2. Run up to 8 rounds. In each round:
   1. Certify with `certify_product`. If it certifies, stop.
   2. Otherwise extract the witness tape and add it to a counterexample pool. Also add 255 random tapes of the same
      opcode and length.
   3. Fine-tune for 1,000 steps (Adam, learning rate 1e-3, seed 6) with **straight-through projection**: the forward
      pass uses the projected state, and the gradient passes through it as identity. Batches mix 50/50 between the
      Stage-1 pool (lengths 1–7, all opcodes) and the counterexample pool.
   4. Rebuild the codebook from dev tapes with `build_codebook`, seed 11000.
3. If certification succeeds, this is **IM-H v3**: one qualification on the qual panel. If no round certifies, the
   result is recorded as a negative and no qual panel is used.

**Accounting.** Report the rounds used, the extra cell evaluations and the final codebook size.

**Prediction.** Certification succeeds within 8 rounds, and IM-H v3 qualifies.

## Addendum 2A-C: correction of the certificate's input language (registered before re-certification)

**Finding that prompted this addendum.** 2A-R ran all **8 rounds** before this addendum was written, and none of
them certified. It was negative under the original certificate. This statement corrects an earlier commit of this
addendum, which said the run had stopped in round 0; the record is `runs/stage2/stage2ar.json` together with the run log.

The first witness was SUB with A = 011, B = 111 and c = 0, given LSB first. On the real machine this tape produces the
**correct** 3-bit result, −4.

The cause: `certify_product` lets the cond bit c take a new value at **every step**. In real execution c is
**constant per tape**:
- c = 0 for ADD, SUB and CMP, which `Machine.run` passes as zeros;
- a fixed per-instance bit for SEL.

So the 2A certificate is sound, because it only checks a superset of real executions, but it is **not necessary**. A
counterexample it reports may be unreachable. The IM-H v2 SUB failure may be such a case. Proposition 2's "if and only
if" holds only for the input language actually used.

**Correction.** `certify_product_fixed_c` runs the same breadth-first search over (code, reference state, first) once
for each constant c ∈ {0, 1}, with c held fixed along each path. Proposition 2 then holds exactly for the machine's
input language: tapes with constant c.

**Applied to.**
1. **IM-H v2**: if it certifies, its first and only qualification on the qual panel follows. It has never been
   qualified, so it has never used the panel.
2. **IM-T v3**: a re-check only. It is already certified under the stricter alphabet, so it must still certify.

**Repair arm.** 2A-R resumes only if IM-H v2 still fails the corrected certificate. It would then use witnesses under
the corrected alphabet.

**Preserved.** The original 2A certificate records and the complete 8-round 2A-R record (a negative under the over-broad alphabet) stay as they are. The fine-tuned 2A-R weights were not saved, because the runner saves only on certification.

**Prediction.** IM-H v2 certifies under the corrected language, because the reported counterexample is unreachable,
and it then qualifies.

## Addendum 2C/2D-H: hybrid through the native ROM (registered before any run)

Written after IM-H v2 qualified (2A-C).

| version | definition | qual panel | protocol |
|---|---|---|---|
| **IM-H v3** | the IM-H v2 projected cell + ROM v1 | one Level-1 qual use | identical to IM-P v2 and IM-T v4 (2C) |
| **IM-H v4** | the same cell + ROM v2 | one Level-2 qual use | identical to `run_stage2d.py` |

**Prediction.** Both are exact, because the cell is certified and the ROM programs are shared.
