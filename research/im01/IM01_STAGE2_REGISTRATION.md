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
