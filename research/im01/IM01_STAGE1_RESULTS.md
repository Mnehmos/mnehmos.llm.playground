# CIE-IM01 — Stage 0/1/1b results: minimal computational cores for IM-T, IM-P and IM-H

**Registration.** `IM01_REGISTRATION.md`:
- §0–7: commit `4e9b97a`, before any model was built;
- §8, Stage 1b: commit `e89fb2c`, after the Stage-1 sweep and before any Stage-1b run.

**Code.** `im01/` (bench, cells, machine, verify, train, account) and `run_stage1.py`.

**Data.**
- `runs/stage1/`: 81 sweep records with checkpoints; `qualification_stage1.json`; `qualification_stage1b.json`;
  `negative_control.json`.
- **Canonical models:** `models/IM-P.v1.pt`, `models/IM-T.v2.pt`, plus `IM-T.v1.pt` (superseded), each with a lineage
  JSON.

**Terms, in plain language.**

| term | meaning |
|---|---|
| **cell** | the tiny neural network that processes one binary digit at a time and remembers a few numbers (its state) between digits |
| **microcode** | a fixed list of passes of that cell over the numbers. It only moves data around and never decides anything from the data |
| **qualified** | exactly correct on every examination cell: all number pairs at 4 and 8 bits; random numbers of 16, 64 and 256 bits; 1,024 bits for single-pass operations |
| **all-length certificate** | a proof that the cell is correct for numbers of *any* length, not just the lengths tested |

## 1. Current canonical models

| | IM-P (programmed) | IM-T (trained) | IM-H (hybrid) |
|---|---|---|---|
| canonical version | **v1**: exact construction | **v2** (Stage 1b): (h, m) = (32, 2), 2-layer MLP cell, seed 1 | **v1** (Stage 1c): h_r = 16, seed 3. Canonical but **not qualified** |
| cell parameters (total / trainable / nonzero) | 281 / 0 / **89** | 1,638 / 1,638 / 1,637 | 373 / 373 / 373, plus a parameter-free programmed core |
| weight precision | **4-bit signed integers** (exact) | fp32 | — |
| **encoded cell size** | **915 bits** (sparse) / 1,124 (dense) | **52,416 bits** | 11,936 bits |
| state | 3 (carry, LT, GT), exact binary | 2, continuous (tanh) | — |
| multiply-accumulates per cell evaluation | 256 | 1,568 | — |
| construction cost | 0 training; weights written from the algorithm | 8,000 Adam steps, 16.4 M cell evaluations, 17.6 s CPU (one seed). The sweep that found it: 18 IM-T-1b runs | — |
| qualification (one-time `qual` panel) | **all 18 operations × all cells exact** | **all 18 operations × all cells exact** | **fails**: exact through 8 bits, then rare errors (for example 254/256 at 16-bit MUL, 254/256 at 1,024-bit ADD, 184/256 at 256-bit MUL) |
| all-length certificate | **yes**: exact discrete closure for all 4 opcodes (2, 2, 3 and 1 states) | **no**: reachable states too diffuse for contraction boxes (spread > 0.2); one CMP case not sign-definite | — |
| seed reliability (select panel) | n/a | 2 of 3 seeds at (32, 2) | 1 of 3 at h_r = 16 and at 24 (Stage 1c, fresh seeds) |

**Shared by all paradigms (identical by design in Stage 1):**
- **Controller:** the microcode plus tape primitives, **6,274 bytes** minified, about 50,192 bits.
- **Tape:** hard bits, O(L) working memory.
- **Threshold:** the output logit is thresholded at 0.

**Complete-system size** (cell + controller):

| model | bits | controller share |
|---|---|---|
| IM-P | ≈ 51,107 | 98% |
| IM-T | ≈ 102,608 | 49% |

**The controller dominates the complete-system description length of the smallest model.** Compressing the
controller is therefore the largest remaining lever on complete-system size (Stage 4).

## 2. Capability matrix (Level 1; one-time qual panel; exact match including the undefined flag)

| operation | IM-P | IM-T v2 | cell evaluations per instance at L = 8 / L = 64 |
|---|---|---|---|
| ADD, SUB | ✓ to 1,024 bits | ✓ to 1,024 bits | 9 / 65 |
| LT, EQ, GT | ✓ to 1,024 | ✓ to 1,024 | 8 / 64 |
| SEL | ✓ to 1,024 | ✓ to 1,024 | 8 / 64 |
| NEG, ABS, ABSDIFF, MIN, MAX | ✓ to 256 | ✓ to 256 | |
| MUL | ✓ to 256 | ✓ to 256 | 377 / 17,289 |
| DIVQ, DIVR, MOD (floor), EXACTDIV, division-by-zero flag | ✓ to 256 | ✓ to 256 | 416 / 13,856 |
| MODADD, MODMUL | ✓ to 256 | ✓ to 256 | MODMUL 1,684 / 70,340 |

The sign-combination axis (−,−) is included at every length. All 18 operations are exhaustive at 4 and 8 bits.

**Guarantees, distinguished.**
- **IM-P: correct for all operand lengths.** This rests on (a) the all-length certificate of each cell pass, which is
  exact discrete closure, and (b) the algorithmic correctness of the microcode (standard schoolbook algorithms;
  argument, not machine-checked). (a) is proved; (b) is a conditional guarantee.
- **IM-T: correct on everything tested** (exhaustive to 8 bits; 256 random samples each to 256 bits, or 1,024 for single
  passes). **No all-length guarantee.**

**Algorithmic versus memorised.** Both models compute 1,024-bit additions and 256-bit divisions after being built or
trained only on tapes of at most 7 bits. That is algorithmic length generalisation, not memorisation of a finite operand
range. **Neither model discovers algorithms:** the multi-pass algorithms (shift-and-add, restoring division) are
researcher-written microcode.

## 3. Capability–size curves (select panel; 3 seeds per configuration)

**IM-T, Stage 1** (CMP trained without (−,−) pairs, 4,000 steps). Qualifying seeds out of 3:

| h \ m | 1 | 2 | 4 |
|---|---|---|---|
| 4 (89–116 parameters) | 0 | 0 | 0 |
| 8 (205–256) | 0 | 0 | 0 |
| 16 (533–632) | 0 | 0 | **1** |
| 32 (1,573–1,768) | **1** | **2** | 0 |

The dominant failure is signed comparison on the held-out (−,−) symbol.

**IM-T, Stage 1b** (all signs, 8,000 steps):

| h \ m | 2 | 4 |
|---|---|---|
| 8 | 0 | 0 |
| 16 | 0 | 0 |
| 32 | **2** | **2** |

**IM-H.**

| variant | h_r = 4 (109 parameters) | 8 (197) | 16 (373) |
|---|---|---|---|
| v1, Stage 1 (held-out signs) | 0 | 0 | 0 |
| **v1, Stage 1b control** (all signs) | 0 | 0 | **2** |
| v2, saturating core (all signs) | 0 | 0 | 0 |

**Registered predictions: verdicts.**

| # | prediction | verdict |
|---|---|---|
| 1 | IM-P qualifies | **supported**: qualified and certified |
| 2 | IM-T qualifies all seeds at ≤ (16, 2) | **not supported**: the best is (32, 2) at 2/3 seeds |
| 3 | small IM-T fails | **supported**: every h ≤ 8 configuration fails at every seed |
| 4 | IM-H qualifies with fewer trainable parameters | **partly**: no canonical IM-H qualified. The v1 control qualified at 2/3 seeds with **373 trainable parameters, 4.4× fewer than IM-T's 1,638** at equal seed reliability |
| 5 | size order P < H < T | **supported for the cell** (915 < 11,936 < 52,416 bits; H is the control). The complete system is dominated by the shared controller |
| 6 | single-pass multiplication fails beyond training | **supported**: next paragraph |

**Stage 1b predictions.**
- **1 (IM-T-1b qualifies all seeds): not supported.**
- **2 (IM-H-v2 qualifies): not supported** (0/9).
- **3 (v1 control qualifies less than v2): reversed.** The control qualified 2/3 and v2 0/9. The registered diagnosis D2
  (gain-1 error accumulation) is **falsified**. The Stage-1 hybrid failure is attributed to D1, the unseen sign symbol.
- **4 (certificates for trained canonical models): not supported.**

**Negative control** (Proposition 1, empirical). A cell (h = 32, m = 4) trained to multiply in a *single pass* is
perfect at its training magnitudes (1–3-bit operands) at 2 of 3 seeds. Seed 0 reaches only 0.81 at 3 bits. It collapses beyond them:

| operand bits | 4 | 5 | 6 | 8 |
|---|---|---|---|---|
| exact | 0.28–0.36 | 0.12–0.14 | ≈ 0.05 | 0.005–0.011 |

This is consistent with the finite-state limit: multiplication needs memory that grows with length, which the
tape-plus-microcode architecture supplies.

## 4. Pareto frontier (Stage 1; model-only cell bits against qualified capability)

| point | cell bits | capability | guarantee | reliability |
|---|---|---|---|---|
| **IM-P v1** | **915** | Level 1, all 18 operations | all lengths (passes), with microcode conditional | deterministic |
| IM-H-v1 control (not canonical) | 11,936 | Level 1 on select panel | none | 2/3 seeds |
| IM-T v2 | 52,416 | Level 1, all 18 operations | tested lengths only | 2/3 seeds |

On this benchmark the **programmed paradigm dominates on size, guarantee and reliability**. The trained and hybrid
paradigms reach the same tested capability at 13–57× the cell size, without guarantees and with seed fragility. That is a
Stage-1 result on Level 1 only. Level 1 is the regime where exact algorithms are known and easy to write down.
**No paradigm is shown superior in general.** Learned construction's potential advantage, acquisition of computations
nobody wrote down, is untested until Levels 4–5.

## 5. Smallest qualified models, distinguished

**Smallest tested:**
- IM-T (4, 1): 89 parameters, failed;
- IM-H (4): 109 parameters, failed.

**Smallest successfully qualified:**

| paradigm | smallest qualified | family it is smallest within |
|---|---|---|
| IM-P | 281 parameters, 89 nonzero, 915 bits | the one constructed here; no smaller programmed cell has been attempted |
| IM-T | (32, 2), 1,638 parameters | the tested 2-layer MLP grid |
| IM-H | none canonical | — |

**Mathematically established lower bounds:**
- Single-pass fixed-state cells cannot multiply or divide unbounded integers (Proposition 1).
- Any cell supporting CMP must distinguish at least 3 states, so it carries log₂3 bits of state information.

No bound on cell *parameters* is established. These are not global minima.

## 6. Failures and limitations (preserved)

1. No trained or hybrid configuration qualified at all 3 seeds, in Stage 1 or Stage 1b.
2. The Stage-1 canonical IM-T v1, (16, 4) and seed-fragile, failed the qualification panel on 6 cells. It is
   superseded by v2; v1 is kept.
3. The saturating hybrid core (v2) failed completely (0/9), and its motivating diagnosis is falsified.
4. Trained cells admit no all-length certificate by the contraction-box method.
5. The first certificate implementation, which iterated interval boxes to a fixpoint, failed even on the exact IM-P
   cell, because of interval inflation. It was replaced, before any trained model was certified, by exact closure and
   contraction-box arguments.
6. A checkpoint-filename bug (tuple versus list) aborted the first qualification attempt before any model was evaluated.
   It was fixed and re-run.
7. **Scope.** Level 1 only. Levels 2–5, persistent acquisition, compression and renewable freedom are not yet run.
8. **Controller.** The microcode is researcher-written, identical across paradigms, and counted at 6,274 bytes. The
   trained and hybrid models therefore learn only the cell, not the algorithms.

## 7. Scientific closure ledger (IM01)

| claim | status |
|---|---|
| A 281-parameter (915-bit) exact ReLU cell + oblivious microcode executes 18 Level-1 signed-integer operations at any operand length | **established** for passes (certified); microcode correctness argued |
| Single-pass fixed-state cells cannot generalise multiplication | **established** (theory + negative control) |
| Trained cells can learn the same cell function from ≤ 7-bit tapes and generalise to 1,024 bits | **observed** (2/3 seeds at 1,638 parameters); not certified |
| Learned routing around a programmed adder needs fewer trainable parameters than a fully trained cell | **observed** (373 vs 1,638 at equal 2/3 reliability); not canonical; select panel only |
| Unseen input symbols are not inferred by trained finite-state cells | **observed** (Stage 1) |
| Recurrence and reuse substitute for width (the cell's size is independent of operand length; one cell serves 18 operations) | **demonstrated** within this architecture family |
| The controller dominates complete-system size | **measured** |

## 8. Questions for Neon (mathematics)

1. What is the minimum number of ReLU units, or minimum encoded bits, for an exact bit-serial cell implementing {ADD, SUB,
   signed CMP, SEL} with opcode gating? Is 18 hidden units in two layers optimal? Is a single hidden layer impossible?
2. Is there a sound all-length certificate for continuous-state trained cells that is tighter than contraction boxes, for
   example a Lyapunov or contraction-metric argument, or abstract interpretation with zonotopes? Is the trained IM-T v2
   correct for all lengths?
3. What is the minimal description length of an oblivious microcode for Level-1 operations, and what is the trade-off
   between cell opcode richness and microcode length? Could a 5th opcode, for example a fused compare-subtract, shrink
   the controller more than it grows the cell?
4. For finite-state transductions, is there a sample-complexity bound guaranteeing that training on tapes of length ≤ k
   covering every (state, symbol) pair yields all-length correctness for a cell in a given Lipschitz class?

## 9. Independent verification assignments for ChatGPT agents

1. **Agent V:** reimplement IM-P from the documented weights (`cells.py` docstring and code). Verify exhaustively to 12
   bits and on 4,096-bit random operands, in an independent language.
2. **Agent J:** audit `machine.py` for hidden data-dependent computation in the controller. The claim is that there are
   no data-dependent branches and that all logic is computed by the cell.
3. **Agent H, if active, or S:** audit the accounting boundaries in `account.py` (controller bytes, encoded bits) and
   propose a stricter description-length measure.
4. **Agent N:** re-train IM-T-1b (32, 2) at 3 new seeds in another PyTorch version, and report seed reliability.


## 12. Stage 1c (canonical IM-H; registration §9)

**Sweep** (h_r ∈ {16, 24, 32}, fresh seeds 3–5, all signs, 8,000 steps; select panel): qualifying seeds were
16 → 1/3, 24 → 1/3, 32 → 0/3.
- **Prediction 1 (≥ 2/3 at some width): not supported.**
- By the registered rule the canonical IM-H is h_r = 16, seed 3, with 373 trainable parameters, and it is seed-fragile.

**One-time qualification: NOT QUALIFIED.**
- Exact on all exhaustive 4- and 8-bit cells.
- Rare errors from 16 bits on, growing with length: 1–2 per 256 at 16–64 bits, 10–72 per 256 at 256-bit MUL and
  MODMUL, 2 per 256 at 1,024-bit ADD.
- No all-length certificate.

**Interpretation.** A small per-step error rate accumulates over long passes and over the many passes of multiplication
and division. This is the D2 mechanism (a gain-1 exact core fed approximate inputs). It does matter at long lengths,
although the registered saturating remedy (v2) failed earlier, during training.
- Stage-1b prediction 3's conclusion is refined: **D1 explains the short-length Stage-1 failure; D2 explains the
  long-length residual errors.**
- **Prediction 2 (fewer trainable parameters than IM-T): supported in size, 373 vs 1,638, but without qualification.**

**Canonical status after Stage 1.**

| model | version | status |
|---|---|---|
| IM-P | v1 | qualified; all-length certificate on passes |
| IM-T | v2 | qualified; uncertified; seed-fragile |
| IM-H | v1 | canonical; not qualified |

All three lineages are persistent, and the next stages continue them.

## 10. Plain-language synthesis (KISS; 170 words)

We built three tiny "calculator brains" that do arithmetic one binary digit at a time, the way people add on paper,
remembering a carry. One was programmed by hand, one learned from examples, and one mixed both. A fixed schedule tells
the tiny network which passes to make; all the actual arithmetic happens inside the network. The hand-programmed one has
only 89 non-zero numbers inside (915 bits). It correctly adds, subtracts, compares, multiplies and divides numbers of any
length, and we can prove it for adding and comparing. The learned one also got everything right, up to numbers 1,024
digits long, after seeing numbers of only 7 digits. But it needed about 57 times more storage, only worked for 2 of 3
random starts, and we could not prove it always works. The mixed one used 4.4 times fewer learned numbers than the learned one, but made rare mistakes on very long numbers. We also proved that
no fixed-size single-pass network can multiply arbitrarily long numbers, and confirmed it.

## 11. Social summary (about 280 characters)

A hand-programmed network with 89 nonzero weights (915 bits) adds, subtracts, compares, multiplies and divides integers
of any length, exactly. A trained one matches it to 1,024 bits after seeing only 7-bit numbers, but is 57× larger and
seed-fragile. No self-improvement claimed.
