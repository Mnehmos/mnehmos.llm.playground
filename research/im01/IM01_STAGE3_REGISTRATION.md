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

## 3B. Algorithm discovery by recurrence discovery and falsification (Priority 2): full registration

Registered before any 3B code was run. 3A was still running; none of its results were used here.

**Why not search directly for loop bodies.** A 4-instruction loop body in the 2C-L action space spans about 200⁴
canonical candidates. Even with observational-equivalence pruning, that is on the order of 10⁸–10⁹ neurally executed
bodies. This is not feasible here, and is recorded as such.

**What is supplied, and labelled as programmed help.** Three **recursion schemas**. Supplying schemas is a real
inductive bias. The claim is limited to *discovering the step function and base case within a schema, and verifying
the result*. Discovering the schemas themselves is not claimed.

| schema | form | trip count and execution |
|---|---|---|
| **S1: fold over the bits of b** (b ≥ 0) | f(a, b) = g(f(a, ⌊b/2⌋), a, β, m), with β = b mod 2 and f(a, 0) = c(a, m) | runs MSB-first over the bits of b, fixed by the width |
| **S2: Euclidean descent** (a, b ≥ 0) | f(a, b) = g(f(b, a mod b), a, b) for b > 0, and f(a, 0) = c(a) | a bound of 2w + 2 steps, where w is the width, with predicated no-ops once b = 0 |
| **S3: counted iteration** (n ≥ 0) | f(a, n) = g(f(a, n − 1), a, n), with f(a, 0) = c(a) | a bound of 2^(w−1) − 1 steps, with predication on i ≤ n |

**Search grammar.**
- **Step function g:** the 2E grammar over its own variables, with constants 0, 1, 2 and size ≤ 7.
- **Base case c:** size ≤ 3, over (a, m) or a.
- Both are enumerated by the 2E engine on *observation rows*. **All values are neural.**

**Observations.** One observation = one oracle query of the target, f at a chosen input. An S1 row (x = f(a, ⌊b/2⌋),
a, β, m → y = f(a, b)) costs 2 queries. Base rows cost 1 query.

**Discovery loop (falsification, up to 4 rounds per schema).**
1. Start with 8 random recursion rows and 4 base rows, from seed range 1xxxx.
2. Find the smallest consistent (c, g). If there is none, the schema fails.
3. **Compile** (c, g) into a ROM procedure (see 3C below).
4. **Execute** it on the neural machine (IM-P v3 cell) on 32 fresh random inputs at 8-bit width.
5. Compare with oracle queries on those inputs. Every mismatch is a **counterexample**. Add the recursion rows along
   that input's descent chain and go back to step 2.
6. Accept the procedure once a round produces no mismatch.

**Schema order.** S1, then S2, then S3. The first accepted schema wins; if none is accepted, **abstain**.

**3C (native integration, executed together with 3B).** An accepted (c, g) is compiled by a programmed compiler (code
is counted) into ISA instructions **appended to the ROM** as a new procedure.
- **Step function g:** compiled to straight-line code, a specialisation of the EXPR handlers.
- **Loop:** the schema's loop template, with a neural counter, neural CMP/BR termination and neural SEL predication.

**Final verification.** One use of a fresh held-out panel, seeds 3xxxx, 256 inputs per width, on **IM-P v3 and IM-T
v5**.
- **S1 and S2:** b at widths 8, 16 and 32 bits; a ∈ [−16, 16] (S1) or a ≥ 0 at the same widths (S2); m ∈ [1, 9].
- **S3:** n ∈ [0, 31], given as 6-bit tapes.

### Targets (14)

**Expected to be expressible:**

| target | domain | schema | step function and base case |
|---|---|---|---|
| a·b | b ≥ 0 | S1 | g = 2x + β·a (size 7), c = 0 |
| popcount(b) | | S1 | g = x + β |
| parity(b) | | S1 | g = (x + β) mod 2 |
| b | | S1 | g = 2x + β |
| (a·b) mod m | | S1 | needs size 9, so a **failure is expected** at the size-7 limit |
| gcd(a, b) | a, b ≥ 0 | S2 | g = x, c = a |
| T(n) = n(n+1)/2 | | S3 | g = x + n |
| n! | | S3 | g = x·n, c = 1 |
| aⁿ | | S3 | g = x·a, c = 1 |
| 2ⁿ | | S3 | g = 2x, c = 1 |
| n² | | S3 | g = x + 2n − 1 (size 7) |

**Controls (no schema should be accepted):**

| control | why no schema fits |
|---|---|
| Fibonacci F(n) | needs two-state recursion, so it falls outside S3 |
| isqrt(b) | — |
| ⌊b/3⌋ | needs a remainder state, so it falls outside S1 |

### Measures

- accepted, wrong (accepted but failing held-out), and abstained counts;
- schema used, with c and g;
- falsification rounds and counterexamples;
- oracle queries;
- candidates executed and cell evaluations;
- ROM instructions added;
- held-out exactness per width.

### Predictions

1. 9 of the 10 targets other than (a·b) mod m are accepted and held-out exact on both models, at every width.
2. (a·b) mod m is not accepted (abstain).
3. All 3 controls abstain, **or** are accepted spuriously and then fail held-out. Each is reported as observed. A
   spurious acceptance that is *exact* held-out would be a finding in its own right.
4. At least one target needs a falsification round greater than 1, meaning a counterexample was used.
5. MUL is discovered, and its compiled procedure is exact at 32-bit b. This would contrast with 2C-L, where
   multiplication was never discovered.

## 3D. Unfamiliar families: discovered procedures as construction primitives (registered before any 3D code)

**Question.** The 2E and 3A-1 constructors correctly abstained on gcd(|a|,|b|) and popcount(|a|), because those targets
lie outside the grammar G. Once the system has **discovered** procedures, does adding them as primitives make these
targets, and new compositions of them, constructible? Does that hold without admitting spurious constructions on
targets that remain outside?

### New primitives, taken from the 3B records without modification

| primitive | definition | built from | native form |
|---|---|---|---|
| GCD(u, v) | gcd(\|u\|, \|v\|) | the S2 procedure (c = a, g = x) | neural ABS, then EQW width equalisation, then CALL |
| POPC(u) | popcount(\|u\|) | the S1 procedure (c = 0, g = x + β) | neural ABS, then CALL |

Both procedures are taken from the 3B records unchanged and compiled to callable ROM subroutines. The callable form
saves and restores the undefined flag around each call.

### Grammar G⁺

G plus the binary operator GCD and the unary operator POPC.

### Method

The 3A-1 **active-query** constructor:
- 4 seed inputs plus 72 probe inputs;
- budget of 12 queries; top-64 split rule.

Pool size is limited to **≤ 5**, for cost: each GCD application runs a full neural procedure. All values are neural.
Construction runs on the IM-P cell.

### Held-out execution

The constructed program is compiled to native code: the expression compiler plus CALLs to the procedure subroutines.
It is run by the generic executor on **IM-P v3 and IM-T v5** (cells), with 256 held-out inputs from seeds 3xxxx.

### Targets (11)

**Newly reachable, size ≤ 5 in G⁺:**
- gcd(|a|,|b|)
- popcount(|a|)
- gcd(|a|,|b|) mod m
- popcount(|a|) + popcount(|b|)
- gcd(|a|, m)
- popcount(|a·b|)
- max(gcd(|a|,|b|), popcount(|b|))

**Still outside G⁺ (controls):**
- a xor b
- isqrt(|a|)
- a//2
- Collatz step

### Predictions

1. **New targets:** 7/7 constructed and exact held-out on both cells, with 0 spurious constructions.
2. **Controls:** 4/4 abstain.
3. **Queries:** a median of ≤ 6.

## 3B-R. Stricter acceptance (registered before the run)

**Rule.** g must contain the recursive variable x, so degenerate recursions are excluded. Only the n² target, which was
degenerate in 3B, is re-run under this rule. All other 3B results stand.

**Prediction.** A genuine recurrence is accepted, for example S3 with g = x + 2n − 1 or an equivalent, and it is exact
held-out.

## 3A-V. Confirmation queries before acceptance (registered after 3D, before any 3A-V run)

**Finding that prompted it.** In 3D, isqrt(|a|) was returned on 0 queries: it was the only pool program consistent
with the 4 seed examples. Held-out it scored 131/256.

Uniqueness inside the version space implies correctness only when the target lies inside the space. Without any
check, a target that lies **outside** the space can be "identified" spuriously.

**Rule.** After the version space shrinks to one program, the system issues **k = 4 confirmation queries**:
- at random unrevealed probes, drawn with `random.Random(seed=44000 + target index)`;
- counted against the query budget.

The candidate is accepted only if it matches all 4. Otherwise the system **abstains**: once the version space is
empty, no pool program can fit.

**Applied to.**
1. **3A-1:** the saved pools and the same targets, so this costs only queries.
2. **3D:** the pool is rebuilt deterministically from the same inputs.

**Held-out execution.** As in 3A-1 and 3D.

**Predictions.**
1. 3A-1: the active arm's 16/16 correct constructions and 8/8 abstentions are unchanged.
2. 3D: isqrt(|a|) becomes an abstention, and the other results are unchanged.
3. Cost: 4 extra queries per constructed target.
