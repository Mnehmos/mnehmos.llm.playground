# CIE-IM01 synthesis: Stages 0–3

**Scope.** This document synthesises:
- `IM01_STAGE1_RESULTS.md`
- `IM01_STAGE2_RESULTS.md`
- `IM01_STAGE3_RESULTS.md`

Every number below comes from those documents and from their records in `runs/`. No new experiment was run for this
synthesis.

**Governing distinction** (the owner's): *reliable mathematical execution* versus *reliable mathematical
intelligence*.

---

## 1. Bottom line

1. **Execution is solved within its declared scope.**
   - **Scope:** a 915-bit programmed cell, a trained cell and a hybrid cell. Each runs the same in-model programs.
   - **What they compute exactly:** 18 integer operations at any tested length; nested expressions with variables,
     powers and polynomials, with 0 failures in 7,680 held-out rows per model.
   - **Proof:** exactness at every length is proven by certificates, not only tested.
2. **Acquisition is the bottleneck.** Procedures were **never** learned from final-answer reward.
3. **Search plus verification does work.** Procedures **were** acquired when the system could search a *declared*
   structured space and *verify its hypotheses by executing them*:
   - choosing its own discriminating examples;
   - falsifying candidate recurrences on fresh inputs;
   - reusing what it had found.
4. **The decisive inductive bias is still supplied by us:** the grammar, the recursion schemas and the loop templates.
   The system finds the *content* of an algorithm, not its *shape*.

---

## 2. What is established: the execution ladder

| level | capability | evidence | paradigms |
|---|---|---|---|
| **L0. Single-pass cell** | add, subtract, compare and select on two's-complement tapes of any length | Stage 1. Certificate E (exact closure) for IM-P. Product-automaton certificates for IM-T and IM-H, after native state projection (2A, 2A-C) | P, T, H |
| **L0 limit** | single-pass multiplication is impossible for any finite-state cell (Proposition 1, `PROP1_AUDIT.md`) | proof plus a negative control: exact to 3 bits, 0.005 accuracy at 8 bits | — |
| **L1. Multi-pass procedures** | 18 operations, including MUL, DIVQ, MOD, MODMUL and EXACTDIV | Stage 1 microcode (IM-P v1, IM-T v2). Then the **in-model ROM**, 162 instructions (IM-P v2, IM-T v4, IM-H v3), each qualified once on the full qual panel | P, T, H |
| **L2. Composition** | nested expressions, LET bindings, POW, polynomials of degree ≤ 6, depth 4–8, at 8, 16 and 32 bits | ROM v2 evaluator, 339 instructions. **0 / 7,680 failures** for each of IM-P v3, IM-T v5 and IM-H v4. Division-by-zero flags match on every row | P, T, H |
| **L3. Discovered procedures** | multiplication, gcd, popcount, parity, n!, aⁿ, 2ⁿ, T(n), compiled into the ROM | held-out exact on both the P and T cells, up to 32-bit operands (3B/3C) | P, T |
| **L4. Reuse** | discovered GCD and POPC procedures as construction primitives | 6 newly reachable targets constructed and exact (3D) | P, T |

**Cross-paradigm result.** Once a cell is certified, the paradigm makes **no difference to computed outputs**. IM-T
v5 reproduced IM-P v3 row for row, undefined flags included. The paradigms still differ in three ways:

| | IM-P | IM-T | IM-H |
|---|---|---|---|
| cell size | **915 bits** | 52,416 bits | 11,936 bits |
| training reliability (seeds) | n/a (constructed) | 2 of 3 | 1 of 3 |
| robustness margin (worst projection ratio) | — | 1.03 | 1.003, very close to a decision boundary |

**Size accounting (Stage 2, IM-P).**
- The mathematical procedures moved from uncounted infrastructure into the model: they were 98% of the complete system
  as microcode, and are 11% as ROM.
- The complete system barely shrank, from 51,107 to 47,757 bits.
- 87% of it is now the generic executor, which is written in Python and labelled as infrastructure.

---

## 3. What is established about acquisition

### Mechanisms that worked

| mechanism | result | stage |
|---|---|---|
| **Active, discriminating observations**: query the input that best splits the candidate hypotheses | 16/16 in-grammar formulas correct, **0 spurious**, median 3 queries. The passive control (12 random examples) reproduced the Stage-2 spurious formula | 3A-1 |
| **Falsification by self-execution**: compile the hypothesis, run it on fresh inputs, add mismatches as observations | every spurious recurrence was rejected, 4 times in all, covering (a·b) mod m, isqrt and ⌊b/3⌋. No wrong procedure was ever accepted | 3B |
| **Recurrence discovery within supplied schemas** | 10/10 non-control targets accepted and held-out exact. **Multiplication (g = 2x + a·β) was found from 52 oracle queries** and is exact at 32-bit operands on both cells | 3B/3C |
| **Reuse of discovered procedures** | gcd(\|a\|,\|b\|) and popcount(\|a\|), refused in Stage 2 and 3A, became constructible. So did compositions such as gcd mod m | 3D |
| **Confirmation queries before acceptance** | removed the one spurious construction from 3D (isqrt) and changed nothing else, at +4 queries per target | 3A-V |
| **Abstention** | 8/8 outside-grammar targets (2E, 3A-1). Controls: 3/3 abstained in 3B, and 4/4 in 3D once confirmation queries were added | 2E, 3A, 3B, 3D |

### Mechanisms that failed

| mechanism | result | stage |
|---|---|---|
| **Learning a procedure from final-answer reward** (REINFORCE over the cell's opcodes) | 0 of 3 seeds learned shift-and-add. Every seed learned shortcuts ("answer b", which is right when a = 1 or b = 0). Accuracy was about 0.2 at n = 4 and 0 at n ≥ 12 | 2C-L |
| **Removing shortcuts with discriminating counterexamples** | the targeted shortcut was suppressed in 3/3 seeds, with "answer b" agreement falling from 0.45–0.52 to as low as 0.06. The policy **substituted another shortcut**, and accuracy did not change | 3A-2 |
| **Passive minimum-size construction** | consistent-but-wrong formulas from sparse data: max(a, \|b\|) mod m for max(\|a\|, \|b\|) mod m | 2E, 3A-1 passive |
| **Syntactic acceptance rule** ("the step must use x") | gamed: g = max(x, b²) ≡ b² | 3B-R |
| **Accepting on uniqueness alone** | isqrt "identified" on 0 queries, 131/256 held-out | 3D |
| **Counterexample-guided repair of the hybrid cell** | 8 rounds without certification. Its premise was flawed: the witnesses could not occur | 2A-R |

---

## 4. Cross-cutting lessons

1. **Every guarantee is relative to a declared space, and the most costly errors came from mis-declaring that space.**
   The same failure appeared three times:

   | stage | the space | what went wrong | the fix |
   |---|---|---|---|
   | 2A | input language of a certificate | it allowed the cond bit to change mid-tape, which made the certificate refuse a correct cell | 2A-C |
   | 3D | a construction's hypothesis space | "unique in the pool" was treated as "correct", which accepted a target that lay outside the pool | 3A-V |
   | 3B-R | an acceptance rule's notion of dependence | syntactic rather than semantic | open |

   **Principle:** state the space explicitly, then test the claim with observations from **outside** that space.

2. **Verification by self-execution is the single most effective mechanism.** It turned enumeration into reliable
   construction (3A-V), and it turned schema search into reliable recurrence discovery (3B). In no Stage-3 arm did a
   verified procedure fail held-out.

3. **Reward on final answers rewards accidental agreement.** Removing one shortcut moves the optimiser to the next one
   (3A-2). Observational identifiability, the owner's framing, is the right diagnosis: final-answer reward cannot tell a
   procedure apart from a coincidence on the training distribution.

4. **Knowledge compounds when it is native.** Discovered procedures were compiled into the ROM, so the same generic
   executor could call them. That made them usable both for construction (3D) and on a different cell (IM-T). This is
   the first evidence in the programme of *developmental accumulation*: a later capability was built from an earlier
   discovery.

5. **Where the intelligence currently lives.** In order of how much each component contributes:

   | component | who provides it |
   |---|---|
   | grammar G | supplied |
   | recursion schemas S1–S3 | supplied |
   | loop templates and compiler | supplied |
   | query policy | supplied (programmed) |
   | step functions | **found** |
   | base cases | **found** |
   | which schema applies to a target | **found**, by falsification |
   | which formula fits a target | **found**, by active querying |

   The supplied components are counted and labelled. The found components are real, but they sit within bounds the
   designers set.

---

## 5. Registered-prediction scorecard (Stages 2 and 3)

| | count |
|---|---|
| **met** | **24** |
| **partial** | **2**: 2A-P1, where IM-H certified only under the corrected alphabet; 3B-P4, where counterexamples rejected hypotheses but never repaired one into acceptance |
| **not met** | **8** |

The 8 misses:

| prediction | what was predicted | outcome |
|---|---|---|
| 2A-P3 | codebook ≤ 8 codes | 9 |
| 2A-R | the repair certifies | it did not |
| 2C-P2 | ROM ≤ 5,000 bits | 5,346 |
| 2E-P1 | 16/16 | 15/16 |
| 2E-P2 | ≥ 14 | 13 |
| 3B-R | a genuine recurrence | gamed |
| 3D-P1 | 7/7 | 6/7, with one target over the size limit (a registration error) |
| 3D-P2 | controls 4/4 | 3/4 before 3A-V |

Every miss is preserved in the records, and each one led to a registered correction or is listed as open.

---

## 6. Status against the owner's priorities

**Stage 2 priorities**

| priority | status |
|---|---|
| P1: exact closure | **done** for all three paradigms (certificates); robustness margins are thin |
| P2: native scheduling | **done** (in-model ROM); the generic executor is not minimised |
| P3: compositional representation | **done for execution**; it is a programmed interpreter, not a learned representation |

**Stage 3 priorities**

| priority | status |
|---|---|
| 1: discriminating observations | **established**, for construction (3A-1, 3A-V) |
| 2: discovery of reusable algorithms | **established within supplied schemas** (3B). Schema discovery is open |
| 3: native integration | **established** (3C, 3D) |
| 4: unfamiliar families | **first evidence** (3D) |
| 5: independent strategy construction | programmed strategies only; no learned strategy generation |
| 6: competition qualification | **0/30, by construction.** There is no natural-language or diagram interface, and AIME answer keys were not retrievable here |
| 7: compression | not started (by design: capability before compression) |

---

## 7. Distance to the frontier

Mathematics at competition level needs, at a minimum:
1. translation from text to a formal problem;
2. search over **solution shapes** (schemas, case splits, invariants, substitutions), not just over the contents of a
   fixed shape;
3. **multi-state** procedures (Fibonacci-like, remainder-carrying);
4. semantic hypothesis checks;
5. search at much larger scale than size-7 enumeration.

The system now has a **reliable substrate** for items 3–5, in the form of exact execution, falsification and
confirmation. It has **none** of items 1–2.

---

## 8. Recommended next steps (in order)

1. **A semantic acceptance rule.** Require the output to change when the recursive input is perturbed on the observed
   rows. This closes 3B-R.
2. **Schema search.** A small grammar of loop templates (folds, descents and counted loops with k-tuple state), using
   the same falsification loop. Targets: Fibonacci, ⌊b/3⌋, (a·b) mod m. This is the most direct test of discovering a
   procedure's *shape*.
3. **Robustness certificates.** ε-boxes around the projection codes, for IM-T (ratio 1.03) and IM-H (ratio 1.003).
4. **Competition track (3F, diagnostic only).**
   - A formal problem language that extends EXPR with equations, ranges and counting.
   - A clearly labelled subset translated by humans, to measure "solve once formalised" separately from "solve from
     text".
   - Answer keys must come from a reachable source, or from the owner.
5. **Learned proposal distributions over construction traces** (Priority 5), only after (2). The traces from 3A, 3B and
   3D are the training data.

---

## 9. Caveats

- **Small domains.** Construction and discovery used a, b ∈ [−16, 16] and m ∈ [1, 9]. Held-out execution reached
  32-bit operands; the number of observations needed at scale is untested.
- **Cost.** Counted-iteration procedures are slow (n! for n ≤ 31 takes minutes per model), because static widths grow.
- **Python executor.** The generic executor is written in Python. Its description length dominates the size of the
  complete system.
- **No independent replication yet.** The verification assignments for Agent V and ChatGPT are listed in the Stage-2
  results, §11; `PROP1_AUDIT.md` awaits Neon and Agent V.
