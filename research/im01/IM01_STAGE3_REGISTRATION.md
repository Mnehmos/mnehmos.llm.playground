# CIE-IM01 Stage 3: registration (before any Stage-3 run)

**Authority.** The owner's Stage-3 assessment, 29 November 2026. The Stage-2 directive says "continue through subsequent
stages autonomously". The governing distinction is *reliable mathematical execution* (largely established) versus
*reliable mathematical intelligence* (not established).

**Priorities, in the owner's order:**
1. autonomous generation of discriminating observations;
2. discovery of reusable algorithms;
3. native integration of discovered procedures;
4. generalisation across unfamiliar families;
5. independent strategy construction;
6. authentic competition qualification;
7. compression.

**Standing rules carried over from Stage 2:**
- register before execution;
- preserve negative results;
- each canonical version uses each qual panel once;
- no external mathematical strategy in execution infrastructure;
- programmed search procedures are labelled as programmed and counted.

**Every candidate value is computed by the neural machine.** The IM-P cell is used where a method is not specific to a
cell. Construction-time arithmetic is **neural**, as in 2E.

## 3A. Discriminating observations (Priority 1)

The question: can the system *choose its own observations* so that consistency with them implies correctness,
removing the two Stage-2 failure modes?
- **2E spurious construction:** too few examples to separate competing hypotheses.
- **2C-L shortcut:** a reward satisfied by accidental agreement.

### 3A-1. Active queries for construction (versus passive 2E)

**Hypothesis space.** The 2E grammar G, with sizes up to 7.

**Probe pool.** 72 inputs (a, b, m), seed 10101. The target's value on a probe is *unknown* until the system queries it.

**Seed examples.** 4 inputs, seed 10102, revealed at the start.

**Pool construction.** Bottom-up enumeration, deduplicated by the value vector on all 76 inputs (seeds + probes).
- Every value is neural.
- The pool depends only on the inputs, so it is shared across targets.
- Domain restriction: for the target a//b only, inputs are drawn with b ≠ 0, under seeds 10103 and 10104.

**Query loop.** For each target:
1. **Version space V:** the pool programs that agree with the target on every revealed input.
2. **Stop and return:** if V is empty, **abstain**. If every program in V agrees on all unrevealed probes, return the
   smallest program in V.
3. **Choose the next query:** the unrevealed probe that **maximises the number of distinct values among the 64
   smallest programs in V**. Ties go to the lowest index. Reveal the target at that probe and return to step 1.

**Budget.** At most 12 queries, so at most 16 revealed examples: the same order as 2E's 12.

**Ending the query loop.**
- **Budget spent, V still disagreeing:** return the smallest program in V, and report that the budget ran out.
- **Construction executed:** the returned program is executed on the 2E held-out panel (seeds 3xxxx, 256 inputs) by
  **IM-P v3 and IM-T v5**.

**Arms.**

| arm | description |
|---|---|
| **3A-1a** (active) | the query loop above |
| **3A-1p** (passive control) | the same pool, with 12 *random* probes revealed (the first 12 by index), then the smallest consistent program |

**Measures.**
- correct, wrong (spurious) and abstain counts;
- queries used;
- candidates executed;
- cell evaluations.

**Predictions.**
1. Active ≥ 16/16 in-grammar correct, with **0 spurious**. In particular, max(|a|,|b|) mod m is recovered.
2. Outside the grammar: 8/8 abstain, **or** spurious. Reported as observed. Any outside target whose values happen to
   be matched by a pool program on all probes is a spurious construction, and is counted as an error.
3. The median number of queries is at most 6.
4. Passive with 12 random examples gives at least 1 spurious construction, replicating 2E.

### 3A-2. Counterexample-driven example selection for procedure learning (versus 2C-L)

**Same machine and policy as 2C-L.** Same action space, GRU, REINFORCE, 3,000 updates on n ∈ {2, 3, 4}, seeds 0–2.

**The one change.** Training instances are chosen to **discriminate**: each batch of 256 consists of 128 random
instances plus 128 drawn from a **failure buffer**. The failure buffer holds:
- instances on which the current greedy policy's answer was wrong, refreshed every 50 updates from 2,048 random
  candidates;
- instances on which the shortcut hypotheses H = {b, a, 0, a + b, max(a, b)} disagree with a·b. This set is fixed,
  given in advance and registered here.

**Measures.**
- greedy exact accuracy at n = 2, 3, 4, 6, 8, 12 and 16;
- **shortcut agreement**: the fraction of policy outputs equal to each h ∈ H on instances where h ≠ a·b;
- the greedy trace.

**Predictions.**
1. Shortcut agreement on the "answer b" hypothesis falls below its 2C-L level.
2. Length generalisation is **still absent**: accuracy below 0.5 at n ≥ 8 for all seeds. Discriminating observations
   remove shortcuts but do not by themselves supply a procedure. That is Priority 2.

**Status.** Exploratory; not a canonical model.

## 3B–3G (outline; each will be registered in full before its run)

| | priority | what will be tested | when |
|---|---|---|---|
| **3B** | 2 | **Algorithm discovery:** counterexample-guided synthesis of *loop programs* in the ISA. A loop body with ≤ 4 instructions, repeated for each bit, is searched under observational-equivalence pruning on neural execution, and verified at n = 8 and n = 16 before acceptance. Target: multiplication from input/output examples alone | after 3A |
| **3C** | 3 | **Native integration:** an accepted discovered procedure is appended to the ROM as a callable subroutine, then used by the EXPR evaluator and by construction | after 3B |
| **3D** | 4 | **Unfamiliar families:** construction targets from families absent from G, such as gcd and floor-division compositions, which become reachable once discovered procedures are added to the grammar | after 3C |
| **3E** | 5 | **Strategy construction:** construction proposals learned from Stage-3 construction traces | after 3D |
| **3F** | 6 | **Competition track:** a formal problem language, and a clearly labelled human-translated diagnostic subset that measures the gap between "solve once formalised" and "solve from text" | in parallel, diagnostic only |
| **3G** | 7 | **Compression** | last |
