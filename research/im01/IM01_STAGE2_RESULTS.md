# CIE-IM01 Stage 2: results

## Provenance

**Registration.** `IM01_STAGE2_REGISTRATION.md`, committed before any Stage-2 run:

| section | commit |
|---|---|
| main registration (2A–2G) | `c3cb955` |
| 2D-1 (evaluator) | `3848932` |
| 2C-L-1 (learned scheduling) | `2ccdd22` |
| 2E-1 (construction) | `ba0ddc0` |
| 2A-R (hybrid repair) | `b999788` |
| 2A-C (certificate correction) | `afcc478` + `1cfd713` |

Each addendum was committed before the runs it governs.

**Code.**
- `im01/`: `project.py`, `isa.py`, `expr.py`, `construct.py`, `repair.py`.
- Runners: `run_stage2a.py`, `run_stage2ac.py`, `run_stage2ar.py`, `run_stage2c.py`, `run_stage2cl.py`, `run_stage2d.py`,
  `run_stage2e.py`, `run_stage2f.py`, `run_stage2g.py`.

**Records.** All in `runs/stage2/`.

**Models.** `models/` holds every version, each with a lineage JSON:
- IM-P v2, v3;
- IM-T v3, v4, v5;
- IM-H v2.

Earlier versions are unchanged.

**Plain-language terms**

| term | meaning |
|---|---|
| **cell** | the small neural network that processes one binary digit per step |
| **ROM** | a list of instructions stored *inside the model*. These are the mathematical procedures (how to multiply, divide, evaluate an expression) |
| **generic executor** | the part that fetches the next instruction and moves data. It contains no arithmetic or mathematical procedure. Every decision that depends on data is made by a pass of the cell |
| **certificate** | a proof that the cell is correct for inputs of *every* length, not just the lengths tested |
| **qualified** | exact on the one-time examination panel (`qual`) |

---

## KISS summary

1. **The trained model is now provably exact at every length.** Snapping the trained network's memory to the nearest of
   9 stored points made its arithmetic cell provably correct for numbers of any length. The resulting model (IM-T v3)
   passed the full examination with no training.
2. **The hybrid model's failure was mostly in our proof, not in the network.** IM-H v2 had appeared to fail, but the
   proof was checking inputs the machine never produces. Corrected, the certificate proves it exact. It then **passed the full examination**, which closes the long-length errors the hybrid had in
   Stage 1.
3. **The procedures now live inside the model.** All 18 operations (add through modular multiplication) are now
   programs inside the model: 162 instructions, 5,346 bits. They run on the cell, and the programmed and trained
   models pass the full examination this way. The mathematical-procedure share of the programmed model fell from 98% to
   11%. Most of what is left is a generic instruction-runner. That runner is not mathematics, and we label it as such.
4. **Expressions are evaluated exactly.** A 177-instruction expression program inside the model evaluates nested
   expressions with variables, LET bindings, powers and polynomials. It is exact on every held-out family, at 8, 16
   and 32 bits.
5. **The learner did not discover multiplication.** A neural controller trained by trial and error to schedule
   multiplication learned shortcuts, such as "answer b". It reached 21–25% at 4 bits and 0% at 12 bits. It never found
   shift-and-add.
6. **Construction works, with real errors.** Given only 12 examples, a programmed search built a correct formula for
   15 of 16 in-grammar targets. On one target it chose a formula that fit all 12 examples and was wrong on 17% of new
   inputs. It correctly refused on all 8 targets outside its grammar.
7. **Competition problems: 0/30.** On the 2025 AIME problems the score is 0/30, because the system cannot read text.
   No competition ability is claimed.

## Social summary (≤ 280 characters)

> Our tiny models now store math as programs inside the model and run them on a neural cell: 18 arithmetic ops plus a
> nested-expression evaluator, exact at every tested size and certified for all lengths. Learning those programs from
> answers alone failed. AIME score: 0/30, as expected.

---

## 1. Canonical models after Stage 2

| | IM-P (programmed) | IM-T (trained) | IM-H (hybrid) |
|---|---|---|---|
| current version | **v3** = ProgrammedCell + ROM v2 | **v5** = IM-T v2 cell + projection + ROM v2 | **v4** = IM-H v1 cell + projection (v2) + ROM v2. v3 = the same cell + ROM v1 |
| cell | 915 bits (4-bit integers) | 52,416 bits (fp32), 1,638 parameters | 11,936 bits, 373 parameters, plus a parameter-free core |
| codebook | none | 9 × 2 fp32 = 576 bits | 9 × 3 = 864 bits |
| all-length certificate | E (exact closure) | E (product automaton) under both the original and the corrected alphabet | **E under the corrected constant-c alphabet (2A-C)**; fails under the original over-broad alphabet |
| Level-1 qual (18 ops) | v1 (microcode) and **v2 (ROM)**: exact | v2 (microcode), **v3** (microcode + projection) and **v4 (ROM)**: exact | v1 failed; **v2 (microcode) and v3 (ROM): qualified, all 18 ops × every cell exact** |
| Level-2 qual (expressions) | **v3: exact, 0 / 7,680 failures** | **v5: exact, 0 / 7,680 failures** | **v4: exact, 0 / 7,680 failures** (addendum 2C/2D-H) |

**Lineage rules.**
- **Earlier versions:** every earlier version is kept byte-identical, with its checkpoint, optimizer record and
  qualification record.
- **New versions:** each new version lists its parent and a file SHA-256.
- **Qual panel:** each canonical version used the qual panel once.
- **ROM versions:** ROM v1 is an unchanged prefix of ROM v2. This is asserted in code.
- **IM-P v3 and IM-T v5:** their Level-1 status is inherited, not re-examined. The v1 programs and the cell are
  identical.

---

## 2. Exact computational closure (Priority 1)

### 2A: native state projection

After each step the state is replaced by the nearest of a few stored codes: one centroid per (opcode, reference state),
taken from **dev** tapes. A breadth-first search over the product of (code, reference-automaton state) then proves
exactness for every length (Proposition 2).

| | codebook | certificate (original alphabet) | worst output margin | worst projection ratio | qual |
|---|---|---|---|---|---|
| **IM-T v3** | 9 × 2 (576 bits) | **E for all 4 opcodes** (reachable pairs: ADD 6, SUB 7, CMP 7, SEL 4) | ≥ 10.2 | **1.026** | **qualified: all 18 ops, every cell** |
| IM-H v2 | 9 × 3 (864 bits) | ADD, CMP and SEL certified; **SUB failed** (`out 1 011 f0 l1`, margin −5.65) | — | 1.002 | not attempted under the 2A rule |

**Predictions.**
- P1 ("both certify"): **not met**, for IM-H under the original alphabet.
- P2: met for IM-T only.
- P3 (codebook ≤ 8 × m × 32 bits): **not met**. There are 9 codes, because the initial state is added as its own code
  (a registration miscount of 1).

**Robustness caveat.** A projection ratio of 1.03 means some raw states lie almost halfway between two codes. The
certificate holds for float32 computation as executed. A perturbation of about 1% of the state norm could change the
projected code. No robustness claim is made beyond the certificate.

### 2A-R: counterexample-guided repair of IM-H (negative, and its premise was flawed)

**Run.** Eight rounds of extracting a witness tape, then fine-tuning with straight-through projection on output-only
targets.

**Result.** **No round certified.** The failing set moved between ADD, SUB and CMP from round to round. This is
preserved as a negative.

**Fine-tuned weights.** Not saved: the runner saves only on certification.

**Why the premise was flawed.** The first witness, SUB with A = 011, B = 111 and c = 0, is **computed correctly** by
the real machine (−4 at 3 bits). So the repair was trying to fix transitions that real execution never reaches. See
2A-C.

### 2A-C: correcting the certificate's input language

**The flaw.** `certify_product` let the cond bit c change at every step. On real tapes c is constant: it is 0 for ADD,
SUB and CMP, and a fixed bit per instance for SEL. The original certificate is therefore *sound but not necessary*: a
model can fail it and still be correct on every tape the machine can produce. The "if and only if" in Proposition 2
holds only for the right input language.

**The correction.** `certify_product_fixed_c` runs the same search once for each constant c.

| | ADD | SUB | CMP | SEL | worst margin | worst ratio |
|---|---|---|---|---|---|---|
| **IM-H v2** | E | **E** | E | E | 0.95 (SUB, c = 1) | **1.003** |
| IM-T v3 (re-check) | E | E | E | E | 10.2 | 1.026 |

**IM-H v2 qualification** (its first and only use of the qual panel): **qualified, with all 18 operations × every cell exact.** This closes the Stage-1c long-length errors (for example 184/256 at 256-bit MUL).

**Lesson for auditors.** An exact certificate is exact *relative to an input language*. Our first certificate
over-approximated that language and reported a counterexample that cannot occur. We caught it only because the repair
loop produced the witness as an actual tape that could be run.

### 2B: audit note on Proposition 1

`PROP1_AUDIT.md` covers:
- assumptions A1–A4: finite state, single synchronous pass, output timing, determinism;
- an elementary proof for LSB-first order (multiplier y = 2^(n−1) forces 2^(n−1) distinct states);
- recognition in any synchronous digit order, by the Büchi–Bruyère / decidability argument;
- five counter-cases: unbounded-precision real state, multiple passes, random access, growing state and bounded n.

It is flagged for Neon and Agent V. The registration listed "MSB-first with output after all input" as a counter-case.
The audit note **corrects** this: Proposition 1b shows that even recognition is impossible in MSB-first order, so it is
not a counter-case.

---

## 3. Native computational scheduling (Priority 2)

**ISA.** 21 instructions:

| class | instructions |
|---|---|
| ALU (cell passes) | ADD, ADDW, SUB, SUBW, CMP, SEL |
| data transport | MOV, WIDTH, CONST, CBIT, GETBIT, SETB, EXTI, SHLI, INSB, ZERO |
| control | BR, JMP, CALL, RET, HALT |

Encoding: 33 bits per instruction (opcode 5 + four 5-bit register fields + 8-bit immediate).

**What is decided where.**
- **Branch decisions** are a neural SEL between the target and pc + 1, on 10-bit pc tapes.
- **Loop counters and comparisons** are cell passes.
- **Control flow is uniform across the batch (SIMD), and the executor asserts it.** Choices that depend on data use
  predication.

**ROM v1.** 162 instructions = **5,346 bits** for all 18 operations, with shared subroutines NEG, ABS, MULS and DIVMOD.
For comparison, the Stage-1 microcode was 6,274 bytes = 50,192 bits.

| | Level-1 qual through the ROM | qual time |
|---|---|---|
| **IM-P v2** | **qualified: 18 ops × every cell exact** | 202 s |
| **IM-T v4** | **qualified: 18 ops × every cell exact** | 456 s |

**Cost per operation** (from `stage2c.json`, IM-P v2, per instance):

| op | instructions (8-bit / 64-bit) | cell evaluations (8-bit / 64-bit) | branch passes (8-bit / 64-bit) |
|---|---|---|---|
| ADD | 2 / 2 | 9 / 65 | 0 / 0 |
| MUL | 104 / 496 | 776 / 19,662 | 9 / 65 |
| DIVQ | 162 / 778 | 828 / 16,178 | 9 / 65 |
| MODMUL | 380 / 2,004 | 2,959 / 78,097 | 28 / 196 |

**Predictions.**
- **P1 (qualification): met.**
- **P2 (ROM ≤ 5,000 bits): not met.** It is 5,346 bits, 7% over.
- **P3 (mathematical-procedure share ≤ 60%): met, at 11.2%.** The remainder is the generic executor (86.9%, 5,187
  minified bytes) and the cell (1.9%).

**What this does not show.**
- **Total size:** the complete system barely shrank, from 51,107 to 47,757 bits. The executor is written in Python and
  is almost as long as the old microcode. The gain is in *where the mathematics lives*: it is now in counted model
  content, not in infrastructure.
- **Executor minimality:** the executor is not minimal. It also calls `Machine.add`, `sub`, `cmp` and `sel`. These are
  one cell pass plus sign extension, and they are counted in its bytes.

### 2C-L: learned scheduling (exploratory)

**Set-up.** A GRU policy chooses one (opcode, dst, s1, s2) per step, from 6 × 4 × 4 × 4 = 384 actions. It is trained by
REINFORCE on the exact final answer, 3,000 updates on 2–4-bit operands. **Existence check:** a scripted shift-and-add
program in the same action space is exact at 8 bits (1.0).

Greedy exact accuracy:

| seed | n = 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| 0 | 0.83 | 0.51 | 0.21 | 0.08 | 0.01 | 0.004 | 0 |
| 1 | 0.77 | 0.43 | 0.25 | 0.05 | 0.01 | 0 | 0 |
| 2 | 0.64 | 0.44 | 0.21 | 0.05 | 0.02 | 0 | 0 |

**Prediction: met.** All 3 seeds are below 1 at training lengths and about 0 at n ≥ 8.

**Mechanism** (greedy trace, seed 0). The policy writes R2 ← b − 0 and then idles with SHR into unused registers. It
answers "b", which is right when a = 1 or b = 0. That is common at n = 2 and rare at larger n. The policy never selects
SEL on the multiplier bit, the step shift-and-add needs.
The other seeds learned the same kind of shortcut. On the four n = 4 probes (a·b = 21, 10, 195, 0), seed 1 also
answers b (7, 2, 13, 0), and seed 2 answers 0, 2, 0, 0.

**Reproducibility.** The rerun with saved policies reproduced **all 3 seeds'** curves and evaluations exactly. First-run
records are in `runs/stage2/2cl_v1/`; policies are in `stage2cl_policy_seed*.pt`.

**What this does not show.** This is one method (REINFORCE, sparse reward), not every method. Curricula,
demonstrations, search or dense rewards were not tried.

---

## 4. Shared compositional representation (Priority 3)

**EXPR module.** 177 instructions, appended to ROM v1 unchanged, giving ROM v2 = 339 instructions. ROM v2 uses 6-bit
register fields and a 10-bit immediate, 39 bits per instruction, so the whole ROM is **13,221 bits**.

**What it does.** A postfix interpreter:
- reads the expression as data;
- dispatches on token codes by neural CMP and BR;
- keeps a value stack and a variable environment (LET);
- computes POW with a neural loop;
- accumulates an "undefined" flag across rows on division by zero, by neural SEL.

**Widths are static.** They depend only on the expression's structure.

**Level-2 qual**: 20 expressions × 32 assignments per (family, width). F1 is the dev diagnostic.

| family | IM-P v3: 8 / 16 / 32 bits | IM-T v5: 8 / 16 / 32 bits | rows undefined (division by 0), matched | cell evaluations per row (32-bit) |
|---|---|---|---|---|
| F1: depth 1–3 (dev) | 320 / 320 / 320 | 320 / 320 / 320 | 32 / 0 / 0 | 7.7 k |
| **F2: depth 4–8** | **640 / 640 / 640** | **640 / 640 / 640** | 142 / 135 / 195 | 60 k |
| **F3: polynomials of degree ≤ 6** | **640 / 640 / 640** | **640 / 640 / 640** | 0 | 780 k |
| **F4: LET reuse** | **640 / 640 / 640** | **640 / 640 / 640** | 80 / 64 / 59 | 29 k |
| **F5: unseen combinations** | **640 / 640 / 640** | **640 / 640 / 640** | 111 / 115 / 90 | 30 k |

**Prediction: met for both IM-P v3 and IM-T v5.** The trained, projected cell reproduces every row of the programmed cell, including the undefined flags.

**Deviations.**
- **Width cap:** 1 expression was rejected and redrawn (F2, 32-bit).
- **F4 depth:** F4 expressions reach depth 7, against a registered "≤ 6". The forced `u·u` insertion adds one level.

**Comparison with IM05.** *Not comparable here.* No IM05 records exist in this repository.

**What this does not show.** The evaluator is a programmed interpreter, and "held-out" refers only to the evaluation
panels. Nothing was learned. The representation is shared in the sense that one ROM program composes every operation
on one cell. It is not a learned shared feature space.

---

## 5. Independent strategy construction (Priority 4, first step)

**Set-up.**
- 24 targets: 16 inside the grammar {+, −, ×, mod, min, max, abs; a, b, m, 0, 1, 2} and 8 outside it.
- 12 training examples and 256 held-out examples per target.
- Every candidate value was computed by the neural machine. The size-7 pool generated 116,803 candidates, 43,336
  distinct, using 2.1 × 10⁹ cell evaluations in 224 s.
- The 5,883-byte strategy generator is programmed and counted.

| | (a) supplied | (b) enumerative (size ≤ 7) | (c) observation-guided (pool ≤ 5 + inversion) |
|---|---|---|---|
| in-grammar: correct (held-out exact, both models) | **16/16** | **15/16** | **13/16** |
| in-grammar: abstain | — | 0 | 2: (a+1)(b+1) and (a−b)(a+b), size 7 with no invertible outer template |
| in-grammar: **wrong construction** | — | **1** | **1** |
| outside grammar: abstain (correct refusal) | — | **8/8** | **8/8** |
| outside grammar: spurious | — | 0 | 0 |
| median candidates executed (in-grammar, found) | — | 1,595 (16 found) | 278 (14 found) |

**The wrong construction.**
- **Target:** max(|a|, |b|) mod m.
- **Constructed by both arms:** max(a, |b|) mod m, which is one node smaller.
- **Held-out result:** 213/256 for both models.
- **Why the training examples allowed it:** in all 12, either a ≥ 0 or |b| ≥ |a|.

This is the classic failure of minimum-size consistency on sparse data: *the system chose the simplest explanation of
too few examples.*

**Other notes.**
- **Equivalent forms:** (b) found (a−b)(a+b) as a·a − b·b, and found max(a,b) − min(a,b) as |a − b|. Both are correct.
- **Cost:** (c) needed **10–16 times fewer** candidates on the 5 targets with an outer `mod m` (for example 282
  against 2,793). On a·a+b it needed 2.9 times fewer. On the remaining in-grammar targets it needed the same or more
  (0.2–1.5 times as many), because (c) counts whole pool sizes, and the O2 abs template did not save anything over
  direct enumeration.

**Predictions.**

| | prediction | outcome |
|---|---|---|
| P1 | (b) 16/16 | **not met** (15/16) |
| P2 | (c) ≥ 14 | **not met** (13) |
| P3 | outside abstain ≥ 5/8 | **met** (8/8) |
| P4 | (a) 16/16 | **met** |

**What this does not show.** Both constructors are **programmed** search procedures. **No learned strategy generation
is claimed.**

---

## 6. Competition diagnostic (Priority 5)

**Set:** AIME 2025 I and II, problems 1–15 each (N = 30), recorded by identifier only; no problem text is stored.

**Score: 0/30 answered, 0 correct, 30 abstentions.**
- **Why:** the system's only input language is the ROM v2 expression-token set. No encoder exists from natural
  language or diagrams.
- **Official answers:** not retrieved. The answer-key host is blocked by this environment's network policy. They are
  left for an external verifier, and the score does not depend on them.
- **Claim:** none.
- **Registered path:** Stage 3, problem-to-program translation.

---

## 7. Complete-system accounting (Priority 6; `stage2g.json`)

All figures are in bits, with the share of the complete system in parentheses.

| model | cell | codebook | ROM (mathematical procedures) | generic executor | strategy generator | **complete** |
|---|---|---|---|---|---|---|
| IM-P v1 (Stage-1 reference) | 915 (1.8%) | — | microcode 50,192 (98.2%) | — | — | **51,107** |
| **IM-P v2** | 915 (1.9%) | — | 5,346 (**11.2%**) | 41,496 (86.9%) | — | **47,757** |
| IM-T v4 | 52,416 (52.5%) | 576 | 5,346 (5.4%) | 41,496 (41.6%) | — | **99,834** |
| **IM-P v3** | 915 (1.1%) | — | 13,221 (16.5%) | 66,112 (82.4%) | — | **80,248** |
| IM-T v5 | 52,416 (39.6%) | 576 | 13,221 (10.0%) | 66,112 (50.0%) | — | **132,325** |
| IM-P v3 + constructor | 915 | — | 13,221 | 66,112 | 47,064 (37.0%) | **127,312** |

**Executor note.** The v2 executor's bytes include a full re-statement of `run()`, because `ExprExecutor` duplicates
the v1 loop. A shared implementation would cut about 3 kB. No compression was attempted (Priority 6: capability
first).

**Working memory.**
- Registers: 32 (v1) and 64 (v2).
- Call-stack depth: ≤ 3.
- Value-stack depth: ≤ expression size.
- Register widths are static functions of the operand width.

---

## 7b. Addendum 2C/2D-H: the hybrid through the native ROM

| | Level-1 qual (ROM v1) | Level-2 qual (ROM v2) |
|---|---|---|
| **IM-H v3** (IM-H v2 projected cell + ROM v1) | **qualified: 18 ops × every cell exact** | — |
| **IM-H v4** (the same cell + ROM v2) | inherited (unchanged prefix) | **exact, 0 / 7,680 failures** |

All three paradigms (programmed, trained and hybrid) now run the **same in-model programs** exactly, at Level 1 and at
Level 2. **Prediction (both exact): met.**

## 8. Registered predictions: ledger

| # | prediction | outcome |
|---|---|---|
| 2A-P1 | IM-T and IM-H both certify E | IM-T yes. IM-H **no** under the original alphabet; **yes** under the corrected alphabet (2A-C) |
| 2A-P2 | both qualify | IM-T **yes**; IM-H **yes**, after the 2A-C correction |
| 2A-P3 | codebook ≤ 8 codes | **no**: 9, because the initial state is its own code |
| 2A-R | repair certifies within 8 rounds | **no**: premise flawed (see 2A-C) |
| 2A-C | IM-H v2 certifies under constant c, then qualifies | **yes**, both |
| 2C-P1 | 18 ops qualify through the ROM | **yes**, for IM-P v2 and IM-T v4 |
| 2C-P2 | ROM ≤ 5,000 bits | **no**: 5,346 |
| 2C-P3 | mathematical-procedure share ≤ 60% | **yes**: 11.2% |
| 2C-L | fails at training length or beyond n ≥ 8 | **yes**: both, in 3/3 seeds |
| 2D | exact on every held-out family and width | **yes**: IM-P v3 and IM-T v5 |
| 2E-P1 to P4 | 16/16; ≥ 14; ≥ 5/8 abstain; 16/16 | **no, no, yes, yes** |
| 2F | 0/N | **yes**: 0/30 |
| 2C/2D-H | IM-H v3 and v4 exact | **yes**, both |

---

## 9. Errors, corrections and deviations (closure ledger)

1. **Certificate input language over-broad (2A).** Found through 2A-R. Corrected in 2A-C. Both records are kept.
2. **Misstated status of 2A-R.** The first commit of addendum 2A-C said the run "stopped in round 0". In fact it had
   completed all 8 rounds. Corrected in `1cfd713`.
3. **2C-L policies not saved in the first run.** Re-run with saving; seed 0 reproduced exactly. First-run records are
   kept.
4. **Codebook count off by one** in the 2A registration. 9 codes, not 8.
5. **F4 depth 7, against a registered ≤ 6.**
6. **Competition answers not retrieved.** The network policy blocked the host. The environment was not widened.
7. **Python bytecode** had been committed earlier. It is now untracked and ignored.

---

## 10. Questions for Neon

1. Is the constant-c product certificate the right notion of exactness for a machine whose cond input is per-instance
   constant? Should certificates be stated relative to an explicit input language in general?
2. IM-T v3's projection ratio is 1.03 and IM-H v2's is 1.003. Should robustness to perturbations of size ε become a
   required second certificate, using interval propagation around each code?
3. Is the 87% generic-executor share an acceptable boundary? Or should the executor itself be compiled into the cell,
   so that pc, fetch and decode become neural too?
4. 2C-L: which learning signal would you accept as a fair test of procedure discovery: demonstrations, curricula, or
   program search with neural execution?

## 11. Verification assignments (ChatGPT / Agent V)

**V1. Reproduce Level-1 qualification through the ROM.**
- Command: `python run_stage2c.py`.
- Expected: IM-P v2 and IM-T v4 each report `qualified True fails {}`.

**V2. Check the certificate correction.**
- Run `certify_product` and `certify_product_fixed_c` on `models/IM-H.v2.pt`.
- Then run the witness tape A = 011, B = 111 through `Machine.run("SUB", …)`. It should return −4 (correct).

**V3. Spot-check Level 2.**
- Choose any F3 expression from `stage2d_IM-P.json`'s generator: seed 30000 + 100·W + 2.
- Evaluate it independently and compare with the neural evaluator's rows.

**V4. Check the 2E wrong construction.**
- Confirm that max(a, |b|) mod m matches all 12 training examples (seed 10001) and fails on 43 of the 256 held-out
  examples.

**V5. Audit `PROP1_AUDIT.md`.** The questions are listed at its end.

## 12. Next (Stage 3, to be registered)

1. **IM-H ROM versions: done in Stage 2** (addendum 2C/2D-H). IM-H v3 qualified on Level-1 and IM-H v4 was exact on Level-2.
2. **Robustness certificate.** Use ε-boxes around the codes for the projected models.
3. **Learned strategy generation.** Turn the constructors (b, c) into a learned proposal distribution, trained on
   construction traces. Construction itself stays verified by neural execution.
4. **Problem-to-program translation for the competition track.** First steps:
   - a formal intermediate language, extending the EXPR language with equations, ranges and counting;
   - a hand-translated *diagnostic* subset, labelled clearly as human translation, used only to measure the gap
     between "solve once formalised" and "solve from text".
5. **Compression (Priority 6),** only after the above.
