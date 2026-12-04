# CIE-NEON-UNI01 — Dictionary-First Developmental Curriculum (`CURRICULUM.md`)

**Pedagogical Foundation:** Integrates ANLU's dictionary-first curriculum (Stages A–H), polysemy-from-step-1 (Amendment 9), dense balanced same-POS sense contrasts (fixing A9.3's POS confound), causal genus structure, native mathematical grounding, computational composition, multi-turn associative memory, and unfamiliar rule discovery — while keeping **autoregressive free-running language generation active from Update 0**.

---

## 1. Compact Vocabulary & Unseen-Word Handling

- **Base Vocabulary (`V = 256`):**
  - **Control / Structural (12):** `<PAD>`, `<BOS>`, `<EOS>`, `<SEP>`, `<Q>`, `<A>`, `<DEF>`, `<TURN>`, `<UNK>`, `.`, `,`, `?`
  - **Operators & Logic (14):** `plus`, `minus`, `times`, `mod`, `greater`, `less`, `equal`, `and`, `nand`, `not`, `if`, `then`, `else`, `is`
  - **Integers `0`–`63` (64):** `"0"`..`"63"` (native numeric tokens with clean whole-token identity; plus English number words `zero`..`twenty` for linguistic grounding!)
  - **Lexical, Conceptual & Polysemous Core (~110):**
    - **Ontology & Geometry (hierarchical `is-a` & properties):** `square`, `rectangle`, `polygon`, `shape`, `triangle`, `circle`, `quadrilateral`, `sides`, `equal`, `four`, `three`, `right`, `angles`, `round`, `dog`, `cat`, `mammal`, `animal`, `bird`, `fish`, `eagle`, `salmon`, `oak`, `pine`, `tree`, `plant`, `living`, `fur`, `wings`, `fins`, `bark`, `red`, `blue`, `color`, `copper`, `iron`, `metal`, `solid`, `water`, `liquid`.
    - **Synonymy & Antonymy pairs:** `big`/`large`, `small`/`tiny`, `fast`/`quick`, `slow`, `hot`/`warm`, `cold`/`cool`, `happy`/`glad`, `sad`, `begin`/`start`, `end`/`stop`, `tall`/`high`, `short`/`low`.
    - **Same-POS Polysemous Words (explicitly solving A9.3!):**
      - `bank` (noun-river: *edge of river water* vs. noun-money: *place holding money*)
      - `bat` (noun-animal: *flying night mammal* vs. noun-sport: *wood stick hitting ball*)
      - `ring` (noun-jewelry: *round metal band* vs. noun-sound: *clear bell sound*)
      - `root` (noun-plant: *plant part under soil* vs. noun-math: *number solving equation*)
      - `scale` (noun-weight: *tool measuring weight* vs. noun-fish: *flat plate on fish*)
      - `square` (noun-shape: *rectangle with four equal sides* vs. noun-math: *number times itself*)
    - **Function / Conversational / Binding words:** `a`, `an`, `the`, `of`, `with`, `has`, `have`, `does`, `do`, `what`, `who`, `which`, `why`, `because`, `yes`, `no`, `define`, `as`, `twice`, `number`, `let`, `be`, `if`, `true`, `false`, `opposite`, `same`, `means`, `kind`, `in`, `on`, `near`, `from`, `to`, `my`, `name`, `value`, `remember`, `now`, `change`, `still`, `not`, `all`, `every`, `x`, `y`, `z`, `dax`, `wug`, `blick`, `zorp`, `fep`, `kiv`.
- **Unseen Words (G2 / G6):** Any out-of-vocabulary word (e.g., `glim`, `tove`, `mep`, `snark` in sealed evaluation) receives a deterministic frozen orthogonal char-position hash vector in $\mathbb{R}^{64}$ (`CharHashFallback`), and can optionally be promoted to a dedicated vocabulary row via function-preserving row insertion.

---

## 2. Overlapping Developmental Stages (Autoregressive Throughout)

Every training example is a causal token sequence `<BOS> <Q> ... <A> ... <EOS>` where cross-entropy loss is computed over the response tokens (and optional language-modeling loss over context tokens), paired with:
1. **ANLU Auxiliary Functional-Type Loss** (`aux_only` on `W_type`, weight `0.15`) — zero inference cost.
2. **ANLU Conceptual Alignment & Within-Word Sense Contrast Loss** (on `W_concept`, weight `0.10`) — aligns word/definition/sense vectors and separates same-POS polysemous senses using their disambiguating context!
3. **Native Neural ALU Grounding Loss** (on math/logic/comparison examples, weight `0.20` during Stages C–D, annealed/optional in Stage G) — trains the register-read (`W_reg_read`) and opcode-routing (`W_op_gate`) interfaces so the exact compiled ReLU/bilinear ALU computes the true intermediate register value!

| Stage | Name | Content & Examples | Overlapping Dependency |
|---|---|---|---|
| **A** | **Lexical & Generative Foundations** | Whole-word identities, functional types, elementary definitions, basic autoregressive completion (`<DEF> dog : a mammal with fur .`, `<Q> what is a dog ? <A> a dog is a mammal with fur .`). | Active from Update 0. |
| **B** | **Conceptual Organization & Same-POS Polysemy** | Synonymy (`big means large`), antonymy (`hot is opposite of cold`), `is-a` hierarchy (`a square is a rectangle . a rectangle is a polygon .`), and **dense balanced same-POS polysemy** (`river bank means edge of water` vs `money bank means place holding money`; `flying bat` vs `wood bat`; `plant root` vs `math root`; `shape square` vs `math square`). | Starts **Update 1** (ANLU Amendment 9 lesson: never defer polysemy!). |
| **C** | **Mathematical & Relational Knowledge** | Native arithmetic (`what is 7 plus 5 ? → 7 plus 5 is 12 .`, `what is 14 minus 6 ?`, `what is 4 times 3 ?`, `what is 19 mod 16 ?`), comparison (`is 9 greater than 4 ? → yes .`, `is 5 equal to 5 ?`), Boolean logic (`1 and 0 is 0`, `1 nand 1 is 0`), conditional execution (`if 1 then 8 else 3 → 8`). | Overlaps with A & B from Update 1 so language and math co-develop. |
| **D** | **Computational Composition & Variable Binding** | Variable binding & substitution (`let x be 4 . what is twice x plus 3 ? → 11 .`), inline function definitions (`define dax as twice x plus 3 . what is dax of 4 ? → 11 .`), nested expressions (`what is 3 plus 4 times 2 ?`), shared intermediate results stored in workspace. | Introduced once M1/M2 competence emerges (or jointly in unified training). |
| **E** | **Grounded Language Generation & Conceptual Inference** | Multi-hop syllogistic generation from definitions (`a square is a rectangle with four equal sides . a rectangle has four right angles . does a square have four right angles ? → yes . a square has four right angles because it is a rectangle .`), genus-grounded explanations, verbalized math answers (`what is seven plus five ? → seven plus five is twelve .`). | Active continuously; verified by causal genus & ALU patching. |
| **F** | **Conversational Multi-Turn Memory** | Turn 1: `let x be 9 .` / `remember dax is 6 .` → Turn 2 (carrying persistent workspace `(K, V, u)`!): `what is x plus 4 ? → 13 .` / `change x to 12 . what is x ? → 12 .` | Tests true workspace state persistence across turns. |
| **G** | **Unfamiliar Computational Discovery** | Unsupplied mathematical relationships whose exact formula is NOT single-op compiled (e.g., `zorp(a, b) = (a + b) mod 16` or `blick(x) = (3*x + 2) mod 16` or `fep(a, b) = max(a, b)`), requiring autonomous discovery in the 4-pathway `RoutedComputeBlock` + `PreservingAdamW` without forgetting Stages A–F! | Evaluated under strict retention verification (`>= 95%` incumbent preservation). |
| **H** | **Broader Structured Language** | Short multi-sentence textbook facts, counterfactual corrections (`no , x is 5 . what is twice x ? → 10 .`), and compositional combinations of unseen concepts & operations. | Structural held-out evaluation (`G2`–`G8`). |

---

## 3. Structural Train / Held-Out Split Design (Generality `G0`–`G8`)

Development and sealed evaluation are separated by **meaningful structural factors**, never mere random draws:
- **`G0` (Memorization):** Exact training items (baseline sanity only; never sufficient).
- **`G1` (Unfamiliar Inputs):** Held-out operand pairs `(a, b)` whose unordered pair was **never seen in training** (e.g., all `(a, b)` with `(a + 3b) mod 5 == 0` held out structurally!).
- **`G2` (Unfamiliar Phrasing & Vocabulary):** Held-out question phrasings (`compute 7 plus 5`, `sum of 7 and 5`, `tell me 7 plus 5`) and unseen OOV entity/function names (`glim`, `tove`, `mep`).
- **`G3` (Unfamiliar Combinations):** Novel compositions of known concepts (`an eagle is a bird . a bird has wings . does an eagle have wings ?` held out from training!) and novel compositions of known ops (`define wug as twice x plus 5 . what is wug of 6 ?` with held-out `(c, x)` pairs).
- **`G4` (Range & Depth Extrapolation):** Larger numbers (`a, b in [16..31]` when trained on `[0..15]`) and deeper 2-hop chains tested after 1-hop training.
- **`G5` (Cross-Family Transfer):** Verbalized number-word arithmetic (`seven plus five`) ↔ digit arithmetic (`7 plus 5`), and arithmetic ↔ logical comparison transfer.
- **`G6` (Online Acquisition of Newly Introduced Rules):** Novel user-defined rule `define <novel_fn> as <a_coeff> x plus <b_coeff>` bound in context/turn-1 and queried on unseen arguments.
- **`G7` (Discovery of Unspecified Intermediate Computation):** Learning unfamiliar `blick(x) = (3x + 2) mod 16` (or `fep(a, b) = (2a + b) mod 16`) from input-output examples alone without telling the model the internal formula, while preserving all incumbent skills.
- **`G8` (Reusable Procedure Composition):** Reusing acquired `dax` / workspace registers inside multi-turn dialogue updates (`change x to 7 . what is dax of x ?`).
