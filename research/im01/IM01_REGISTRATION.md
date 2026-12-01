# CIE-IM01 — Integrated Minimal Computational Intelligence: Stage 0 and Stage 1 registration

**Status.** Committed **before** any IM model is trained, constructed or qualified. Only code construction and
crash-only smoke tests precede it.

**Authority.** The owner's CIE-IM01 directive (29 November 2026).

## 0. Recovery (Stage 0)

- **Index.** `RECOVERY_INDEX.md` lists all 135 named research branches: tracks A, B, C, S, V, J, Neon, Specialist and
  Supplemental.
- **Reproduced by Claude.** `RECOVERY.md` separates what Claude reproduced or re-executed (NRI docs 53–70, and the PR #54
  learners with their optimizer states) from what is report-tier only.
- **Not reused as canonical IM models.** The historical TinyTyped learners operate on a finite 13-element modular domain.
  That domain cannot express magnitude generalisation, which is the first IM requirement. Their lessons are carried
  forward instead:
  - exact programmed arithmetic (doc 53);
  - compiled computational graphs and registers (docs 57–60);
  - function-preserving reorganisation (doc 68 F);
  - capacity reclamation and complete-domain self-distillation (doc 70);
  - the failure of sparse Jacobian supervision and of gradient masking under AdamW (doc 70).

  The TinyTyped learners are not continued.

## 1. A mathematical constraint that shapes the architecture

**Proposition 1 (finite-state limit).** A fixed-size recurrent cell reads the bits of its operands one position at a
time, with a state of bounded precision. In one pass it computes a finite-state transduction.
- Addition, subtraction, comparison and selection of arbitrary-length binary integers **are** finite-state.
- Multiplication and division **are not**. With the operands interleaved least-significant bit first, bit k of a·b
  depends on all pairs a_i·b_{k−i}. A fooling-set argument gives memory Ω(k).

**Consequence.** No fixed single-pass cell can generalise multiplication or division to unbounded magnitudes. The minimal
architecture family registered here is therefore:

> **IM machine = a small recurrent bit-serial neural cell (all arithmetic and logic) + a bit tape (memory) + an
> oblivious microcode schedule.**

The microcode is a fixed straight-line program over cell passes, with loop counts that depend only on operand length.
It has **no data-dependent branches**.

Every data-dependent decision is computed by the cell, for example the condition bit of a select. The controller does
only data movement: shift, sign-extend, constant tapes, tape slicing. Its description length is counted.

This is a *procedural neural computer*. It is not an external calculator: every arithmetic and logical bit is produced
by the neural cell.

## 2. Representation and cell interface (common to all three paradigms)

**Numbers.** Signed integers in two's complement, least-significant bit first, sign-extended by the controller.

**Cell.** At each position the cell maps
(opcode one-hot over {ADD, SUB, CMP, SEL}, a_i, b_i, cond, first, last, state s) → (output-bit logit, LT/EQ/GT logits,
state s′).

**Tapes.** They hold hard bits: the output logit is thresholded at 0 when written. The state within a pass is
continuous.

**Single-pass operations** (the cell's opcodes):

| opcode | function |
|---|---|
| ADD | a + b |
| SUB | a − b |
| CMP | signed LT/EQ/GT, at the last position |
| SEL | cond ? a : b, bitwise |

**Multi-pass microcode** (`im01/machine.py`), all built from cell passes:

| operation | construction |
|---|---|
| NEG | SUB(0, a) |
| ABS | SEL(sign, NEG a, a) |
| ABSDIFF | ABS(SUB(a, b)) |
| MIN, MAX | CMP then SEL |
| MUL | sign-magnitude shift-and-add (2L passes), sign by a 1-bit ADD (XOR) and SEL |
| DIVMOD | floor semantics; restoring long division on magnitudes, sign correction by CMP/SEL/ADD/SUB. b = 0 raises the "undefined" flag, computed as CMP(b, 0).EQ |
| EXACTDIV | quotient when the remainder is 0, else undefined |
| MOD | the remainder |
| MODADD, MODMUL | (a + b) mod m, (a·b) mod m with m > 0 |

## 3. The three paradigms (Stage 1)

**IM-P (programmed).**
- The cell's weights are assigned explicitly: an exact ReLU full adder, borrow, comparator state machine and multiplexer,
  with opcode gating through relu(x − M(1 − flag)).
- No gradient training.
- Integer weights are stored at their exact bit width.

**IM-T (trained).**
- A cell MLP: inputs, then one or two ReLU hidden layers of width h, then outputs. The state has dimension m and a
  tanh state update.
- Randomly initialised and trained from scratch by Adam with backpropagation through time.
- **Only task outputs are supervised**: output bits at every position and the comparison class at the last position.
  The state, meaning carry, borrow or comparison memory, is never supervised.
- Training data: operands of **1–6 bits** (two's complement). (−,−) operand pairs are **excluded** from CMP training,
  which gives the unseen-sign-combination axis.
- Capability–size curve:
  - h ∈ {4, 8, 16, 32};
  - m ∈ {1, 2, 4};
  - 3 seeds each;
  - 4,000 steps, batch 512, lr 3e-3.

  The canonical IM-T is the smallest (h, m), by encoded bits, that qualifies at **all 3 seeds**, with the
  median-qualifying seed chosen by the selection panel. If none qualifies at all seeds, the smallest qualifying at ≥ 1
  seed is reported, labelled seed-fragile, and the result is negative.

**IM-H (hybrid).**
- A **programmed exact full-adder core**: parity and majority of three bits, shared by ADD, SUB, and CMP via SUB's
  borrow sign.
- **Learned routing and conditioning:**
  - a learned layer maps (opcode, a, b, cond, first, last) to the core's three inputs (a′, b′, carry-in modifier);
  - a learned readout plus learned state produce the outputs, the comparison and SEL.
- Trained with the same data and budget as IM-T.
- Width sweep h_r ∈ {4, 8, 16}, 3 seeds.

The question this answers is whether learning only the routing around an exact shared primitive gives better
generalisation per encoded bit than learning everything (IM-T), or programming everything (IM-P).

## 4. Benchmark (Level 1, Stage 1), panels and qualification

**Operations (16).** ADD, SUB, NEG, ABS, ABSDIFF, CMP (LT/EQ/GT), MIN, MAX, SEL, MUL, DIVMOD (quotient and remainder,
floor), EXACTDIV, MOD, MODADD, MODMUL.
- Division by zero must raise the undefined flag.
- EXACTDIV must flag inexact divisions.

**Panels** (seeded generators; the seeds are disjoint by construction and recorded in the code):

| panel | use |
|---|---|
| `dev` | training and curve fitting |
| `select` | choosing seeds and widths |
| `qual` | final qualification only; used exactly once per canonical model |

**Generalisation axes (qual).**
- **Exhaustive:** all operand pairs at 4 and 8 bits, every operation. For MODADD and MODMUL, m ranges over all
  positive 4-bit values and a, b over all 4-bit values.
- **Magnitude:** random operands at 16, 64 and 256 bits, and at 1,024 bits for single-pass operations. 256 samples per
  operation and length.
- **Sign combinations:** (−,−) included at every length.

**Qualification of a model.** 100% exact on every qual cell of every operation.

**Inductive certificate (single-pass opcodes, all lengths).**
1. Cluster the cell's reachable states from long runs.
2. Form boxes around the clusters, with a margin.
3. Label each box by the reference automaton's state.
4. By interval arithmetic through the cell, verify for every box and every input symbol that the image lies inside the
   box of the reference successor state, and that the output logit interval has the correct sign.

If it passes, the cell is correct for **all lengths** by induction. Multi-pass operations then inherit all-length
correctness from the microcode's algorithmic correctness. That is a conditional guarantee, stated as such.

## 5. Complete accounting (`im01/account.py`; identical boundaries for all three)

- **Cell:**
  - total, trainable and nonzero parameters;
  - encoded bits: exact integer bit widths for programmed weights; 32 bits per float, plus a quantisation study;
  - state dimension.
- **Controller:**
  - microcode description length, in bytes of the minified source of `machine.py`'s operation functions, plus the
    tape-primitive code;
  - number of passes per operation as a function of L.
- **Working memory:** tape bits used per operation.
- **Execution:** cell evaluations per operation, multiply–accumulate operations per cell evaluation, and measured
  latency.
- **Construction:** training steps, examples, cell-evaluation count, wall time; programmed construction time.
- **Verification:** the cost of exhaustive, magnitude and certificate checks.
- **Reported both ways:** **model-only** (the cell) and **complete-system** (cell + microcode + tape + threshold).

## 6. Predictions

1. **IM-P** qualifies on every cell, and its certificate holds trivially (exact discrete states).
2. **IM-T** qualifies every single-pass opcode at some (h, m) ≤ (16, 2) on all seeds. Its certificate passes for the
   canonical cell. Every multi-pass operation then qualifies through the microcode.
3. **IM-T** at the smallest widths (h = 4) fails at least one opcode at least one seed. Capability–size curves are
   reported.
4. **IM-H** qualifies with fewer *trainable* parameters than IM-T, at equal or better seed reliability.
5. **Encoded size order:** IM-P < IM-H < IM-T (model-only bits). The controller is identical across paradigms by design
   in Stage 1.
6. **Proposition 1, empirical side:** a fixed-size cell trained to multiply in a single pass (a negative control: MUL as
   a single-pass opcode with a product tape, trained at 1–6 bits) fails beyond its training magnitude.

## 7. Integrity

- No historical summary is treated as reproduced.
- All failures are recorded: unqualified widths, failing seeds, certificate failures.
- No seed is selected for presentation other than as registered.
- **Canonical models:** `im01/models/IM-{T,P,H}.pt`, each with a lineage JSON (hashes, construction record).
- **Stages 2–7** (Levels 2–5, unification, recurrence depth, compression, persistent acquisition, renewable freedom,
  developmental improvement) are registered separately before they run.

## 8. Stage 1b (registered after the Stage-1 sweep results, before any Stage-1b run)

**Stage-1 sweep facts** (select panel; full detail in the Stage-1 results document):
- **IM-T:** no (h, m) qualifies at all 3 seeds. The smallest qualifying configuration is (16, 4) at 1 of 3 seeds, so
  the canonical model is seed-fragile.
- **IM-H:** 0 of 9 qualify.
- **The dominant failure is signed comparison** on the held-out (−,−) sign combination.

**Diagnoses fixed before the remedy is tested:**
- **(D1) Unseen input symbol.** With (−,−) excluded, the trained cell never sees the input symbol (a = 1, b = 1,
  last = 1) under CMP. A finite-state cell cannot be expected to generalise to an unseen symbol without a structural
  prior. Length generalisation and unseen-symbol generalisation are different capabilities.
- **(D2) Gain-1 core under approximate inputs.** IM-H's exact core has gain 1 in the carry. Approximate (sigmoid)
  routed inputs therefore accumulate error over the sequence. The core must *contract* near binary values.

**Stage-1b arms** (8,000 steps each; otherwise as Stage 1; select-panel selection; qual used once per new canonical
model):

| arm | grid | change |
|---|---|---|
| **IM-T-1b** | h ∈ {8, 16, 32} × m ∈ {2, 4} × 3 seeds | training includes **all** sign combinations. The held-out-sign result of Stage 1 stays recorded as a negative finding on unseen-symbol generalisation |
| **IM-H-v2** | h_r ∈ {4, 8, 16} × 3 seeds | the programmed core uses **saturating** primitives: maj = clamp(2(t − 1.5) + 0.5, 0, 1); parity = clamp(2(t − 0.5) + 0.5) − clamp(2(t − 1.5) + 0.5) + clamp(2(t − 2.5) + 0.5), where clamp(x) = relu(x) − relu(x − 1). These are exact at integers and flat (gain 0) within ±0.25 of each integer. The learned router, state and readout are unchanged; all sign combinations |
| **IM-H-v1-1b** | h_r ∈ {4, 8, 16} × 3 seeds | the original gain-1 core with all sign combinations and 8,000 steps. This control separates D1 from D2 |

**Predictions.**
1. **IM-T-1b** qualifies at all 3 seeds for some (h, m) ≤ (32, 4).
2. **IM-H-v2** qualifies at all 3 seeds for some h_r ≤ 16, with fewer trainable parameters than the canonical IM-T-1b.
3. **IM-H-v1-1b** qualifies less often than IM-H-v2, which would attribute the Stage-1 hybrid failure to D2 rather
   than D1.
4. The canonical IM-T-1b and IM-H-v2 pass the contraction-box certificate for all four opcodes.

The Stage-1 canonical models and results remain recorded. A Stage-1b canonical model, if it qualifies, replaces its
paradigm's canonical model as **version 2** of the same lineage, with the replacement recorded.

## 9. Stage 1c: canonical IM-H (registered after Stage 1b, before any Stage-1c run)

**Facts from Stage 1b.**
- The saturating core (v2) failed 0/9.
- The v1 core trained on all signs (the control) qualified 2/3 at h_r = 16 on the select panel.

**Arm.**
- **IM-H-1c:** HybridCell, the v1 programmed core with learned routing, readout and state m = 2, trained on all signs
  for 8,000 steps.
- h_r ∈ {16, 24, 32}.
- **Fresh seeds 3, 4, 5.** The control seeds 0–2 are not candidates, so selection does not reuse seen results.
- Selection rule as in §3. The qual panel is used once for the canonical IM-H.

**Predictions.**
1. Some h_r ≤ 32 qualifies at ≥ 2 of 3 seeds.
2. The canonical IM-H has fewer trainable parameters than IM-T v2 (1,638).
