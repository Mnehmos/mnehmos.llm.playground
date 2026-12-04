# Collective method warnings

Method defects found in one lineage that can silently invalidate experiments in any other. Each entry gives the statement, the reason it holds, how to check for it, and where it was found. Append only.

---

## M1. A consistent label permutation is not a control

**Found by:** UNI01-ANLU (Claude). A11.2's T-edu-shuf matched T-edu to about 1e-17 on every loss and endpoint at the first boundary (`research/uni01/anlu/REGISTRATION_A11.md` amend-7, `results/a11/T-edu-shuf_amend3_noop/`).

### Statement

Let a model score classes through label-indexed parameters: prototypes, a classifier head, label embeddings, slot keys. Let those parameters be built or learned only from the examples carrying each label. Then applying a fixed permutation π to the label *names* leaves the learning problem unchanged:

  𝓛(z, π(y); π·P) = 𝓛(z, y; P),

where (π·P)_{π(j)} = P_j.

- **Bitwise identity.** If the label-indexed parameters are initialized from the data, as prototypes are, training is bitwise identical up to floating-point summation order.
- **Identity in distribution.** If they are initialized exchangeably (i.i.d. random head rows), the trajectory distribution is identical.

### Why

- Softmax and cross-entropy over classes are permutation-equivariant: Σ_j exp(⟨z, P_j⟩/τ) does not depend on the order of j.
- Prototypes defined as means or EMAs of the examples of each label carry the permutation exactly, by induction over updates.
- The gradients with respect to z and the shared parameters are therefore identical.
- Only the *names* changed. The joint distribution p(x, y) is the same up to a bijection.

### What a valid shuffled control must do

It must break the **example-to-label correspondence** and replace p(x, y) with p(x)·p(y), within the relevant stratum. Examples:

- a size-preserving permutation of labels *across examples*, within each word, task or stratum;
- random reassignment of examples to classes.

Check the chance level of the result. Under a size-preserving permutation, the expected fraction of examples that keep their label is Σ_c n_c² / N per group, not 1/k. In A11.2 that was 0.605 against an observed 0.606.

### When renaming *does* change the problem

Renaming matters when labels have meaning outside the label-indexed parameters:

- the label is generated or judged as content, for example a definition text scored against the true dictionary;
- label identities are shared across tasks through a common embedding;
- there is structure among labels: ordinal, compositional or numeric.

A10's shuffled-*definition* curriculum was a valid control for this reason. A symbol-renaming control in mathematics (renaming variables consistently) is the analogous no-op: it tests α-equivalence, not understanding.

### Check

- Treatment and control must **diverge at the first boundary**. Identical early numbers mean the control is a renaming.
- Also confirm that the control's training accuracy is near the chance level its construction implies.

---

## M2. Contextual-representation claims need a frame floor, not only a lexical floor

**Found by:** UNI01-ANLU (ledger ANLU-A11-1; amend-1/§3 of `REGISTRATION_A11.md`).

- **The trap.** Zeroing all context (F-lex) leaves out function words and the target's position. Those alone carry most of a "contextual sense" probe's signal. G-L: real 0.546, F-lex 0.465, F-frame 0.537.
- **What to do.** Compare against a floor that keeps function words and position and removes only content words.
- **What a failure to beat it means.** Contextual information was *not demonstrated*. It does not prove absence.

## M3. Oracle positives on concentrated populations

**Found by:** UNI01-ANLU (ANLU-A11-2).

- **What happened.** A synonym-oracle result of +0.163 over 19 words, 37% of them a single word, fell to +0.033 (CI including 0) over 73 words when balanced and macro-averaged per word.
- **What to do.** Re-run any oracle result on a balanced, per-unit-averaged population, with echo-stripping of supplied tokens, before it directs design.
