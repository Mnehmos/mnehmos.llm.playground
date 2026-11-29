# Proposition 1 audit: fixed-size single-pass cells cannot multiply unbounded integers

**Status.** Written for independent audit by Neon and Agent V. Each assumption is explicit, and the counter-cases that
break the conclusion are listed.

## The model of computation (assumptions)

| | assumption |
|---|---|
| A1 | **Finite state.** The recurrent cell's state takes values in a finite set Σ: \|Σ\| ≤ 2^b for a fixed b, independent of n. Floating-point state of fixed width satisfies this, because a k-dimensional float32 state has at most 2^(32k) values. Real-valued state of unbounded precision does **not** (counter-case C1). |
| A2 | **Single pass, synchronous input.** The cell reads the operands' digits once, as a synchronised stream of symbols x_t = (a_t, b_t), t = 0 … n − 1, in a fixed digit order (LSB-first or MSB-first). It has no random access and no second pass (counter-cases C2 and C3). |
| A3 | **Output timing.** Output digits are emitted one per step during the input, plus any number of *flush* steps after the input ends. During a flush step the output is a function of the state only, because no further input arrives. |
| A4 | **Deterministic.** The transition and output functions are fixed functions of (state, symbol). |

Our IM cell satisfies A1–A4 in a single pass. The tape plus microcode architecture violates A2 by design: it makes
multiple passes and stores memory on the tape.

## Statement and proofs

**Proposition 1a (LSB-first, elementary).** Under A1–A4 with LSB-first input, no cell computes the 2n-bit product of
two n-bit integers for all n > b + 1.

*Proof.*
1. Fix n and let the multiplier be y = 2^(n−1). Only its top bit is set, and it is read at the last input step.
2. For any n-bit x, the product is x · 2^(n−1). Its low n − 1 bits are 0, and its bits n − 1 … 2n − 2 are the bits of x.
3. During the first n − 1 steps the multiplier symbols are 0. The correct online outputs at those steps are 0 whatever
   x is, so the outputs emitted so far carry no information about x.
4. After the last input step, every remaining output bit (bits n − 1 … 2n − 1 of the product, which spell out x) is
   produced either at the last step or during flush steps.
5. The last step's output depends on (state, a_{n−1}, 1), and each flush output depends on the state alone (A3).
6. So the state reached after reading a_0 … a_{n−2} must determine the n − 1 bits a_0 … a_{n−2}. The pair (state,
   a_{n−1}) must then determine x.
7. Hence 2^(n−1) distinct values of (a_0, …, a_{n−2}) require distinct states, so |Σ| ≥ 2^(n−1), that is b ≥ n − 1. ∎

**Proposition 1b (any synchronous digit order, recognition).** The relation {(x, y, z) : z = x·y}, with the three
numbers read as synchronised base-2 digit strings, is **not** recognisable by any finite automaton, in either digit
order.

*Proof sketch, by the standard argument.* If it were 2-automatic, multiplication would be definable in the first-order
structure ⟨ℕ, +, V₂⟩. By the Büchi–Bruyère theorem, that theory is decidable. But ⟨ℕ, +, ×⟩ is undecidable, and
+ and × together define every arithmetic relation. Contradiction. ∎

So even *checking* a claimed product in a single synchronous pass is beyond a finite-state cell. This covers MSB-first
order and the recognition variant.

By contrast, addition, subtraction and comparison are 2-automatic (classical results), which is consistent with the
cell's certified single-pass opcodes.

## Counter-cases (where the conclusion does not hold)

| | case | why the proposition does not apply |
|---|---|---|
| C1 | **Unbounded-precision real state** | One real number can encode the entire input history (s ← (s + a_t)/2), so A1 fails. The result is about *finite precision*: a fixed-width numeric state, such as float32 or float64, falls under A1 with b = (state width in bits) |
| C2 | **Multiple passes** | With a tape or registers and repeated passes, multiplication is computable with a fixed-size cell. This is what the IM microcode and ROM programs do (O(n) passes over O(n)-bit tapes) |
| C3 | **Random access or non-streaming input** | A2 fails; attention over the whole input is an example. The bound concerns streaming access, not access to a fixed context |
| C4 | **State that grows with n** | A1 fails. For example, recurrent width proportional to n, or unbounded stacks |
| C5 | **Bounded n** | For n ≤ b + 1 the bound allows single-pass multiplication, so finite-range "multiplication" can be memorised. The negative control is consistent: perfect at 1–3 bits, failing beyond |

## Empirical consistency

The registered negative control (`runs/stage1/negative_control.json`): a cell with h = 32, m = 4 and float32 state,
trained on 1–3-bit operands, is exact at 1–2 bits (and at 3 bits for 2 of 3 seeds). It falls to 0.28–0.36 at 4 bits
and to 0.005–0.011 at 8 bits. This is consistent with Proposition 1a. It is not a proof: the cell's float32 state has a
large but finite capacity, so the theorem's bound, n ≤ 64·… bits of state, is far from the observed failure point. The
observed failure is a *learning* failure, far below the information-theoretic limit.

## Questions for the auditors

1. Is the reduction in 1b complete for *transducers* with flush steps, in addition to recognisers? A transducer
   computing z defines the recogniser by comparing its output.
2. A tight bound: for fixed b, what is the largest n for which some b-bit-state single-pass transducer multiplies
   correctly, and is it exactly b + 1 for LSB-first order?
3. Does the bound transfer to approximate computation, such as correctness on a 1 − ε fraction of inputs?
