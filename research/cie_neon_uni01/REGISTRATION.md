# CIE-NEON-UNI01 — Experimental Registration (`REGISTRATION.md`)

**Date:** 2026-12-03  
**Branch:** `research/cie-neon-uni01`  
**Canonical Learner:** `NEON-UNI01 v0` (`99,173` trainable `float64` parameters, freshly initialized with deterministic seed `20261203`).  
**Supervision Cadence:** Active human/principal-scientist supervision **every 25 optimizer updates** (`step 0, 25, 50, 75, 100, 125, 150, ...`). No unsupervised thousand-step blind training.

---

## 1. Registered Hypotheses

- **H1 (Unified Autoregressive + Native Neural Computation):** A single ~100K-parameter autoregressive network integrating causal self-attention, a persistent associative workspace, a directed transport bridge (`W_tr`), exact compiled ReLU/bilinear neural ALU primitives, and 4 learnable routed pathways can simultaneously generate coherent free-running language and execute exact native mathematical/logical computations — with generated tokens **causally driven** by internal ALU registers and workspace states.
- **H2 (Causal Necessity of Directed Transport & Workspace):** Ablating `W_tr = 0` (directed transport) or `workspace_open = False` (associative workspace) or `alu_open = False` (native neural ALU) produces measurable degradation on compositional math, variable binding, multi-turn memory, and range extrapolation (`G1`, `G3`, `G4`, `G6`) relative to the full unified architecture at matched training exposure.
- **H3 (Dictionary-First Curriculum & Same-POS Polysemy):** Under causal self-attention + ANLU `aux_only` typing + within-word sense contrast, the dictionary-first curriculum produces trunk-carried conceptual geometry, causal genus-following inference (`>= 0.70`), and above-control **same-POS** polysemy disambiguation — whereas `C-shuffle` (shuffled definitions) and `C-conv` (conventional autoregressive LM without dictionary/compute structure) fail comprehension and causal genus substitution.
- **H4 (Hybrid Compilation + Autonomous Discovery):** Hybrid execution (compiled exact ReLU/bilinear ALU + learnable 4-pathway routed compute) achieves higher `G1`/`G4` arithmetic extrapolation than purely learned compute alone (`alu_open=False`), while remaining able to acquire unfamiliar non-compiled rules (`G7`, Stage G) that compiled-only arithmetic cannot express.
- **H5 (Cumulative Preservation & Exact Split-Transaction Rollback):** When acquiring an unfamiliar Stage-G operation (`G7`) after Stages A–F, `PreservingAdamW` (complete-displacement projection + anchor-centered WD + momentum write-back + deadband barrier) plus 9-component `SplitTransaction` rollback retains incumbent competence (`>= 0.90`–`0.95` retention) where unconstrained AdamW suffers catastrophic forgetting, and aborted transactions achieve exact `0.000e+00` parameter/trajectory diff (unlike weight-only rollback).

---

## 2. Registered Controls & Matched Ablations

All matched controls share the identical random seed family, vocabulary (`V=256`), optimizer schedule, and training exposure (FLOPs and optimizer steps metered explicitly):

| Control ID | Description | Tests |
|---|---|---|
| **`UNI01-CANONICAL`** | Full `NEON-UNI01 v0` (`99,173` params): Attention + Workspace + `W_tr` + Compiled ALU + 4-Pathway Routed Compute + ANLU Curriculum + Active Supervision | Primary flagship learner |
| **`CTRL-CONV-LM`** | Conventional 2-layer causal Transformer LM of matched parameter count (~`99K` params: no ALU, no associative workspace, no `W_tr`, no routed slots, plain next-token CE only) | H1, H3 (unified vs conventional autoregressive LM) |
| **`CTRL-NO-ALU`** | `NEON-UNI01 v0` with `alu_open=False` (purely learned routed compute, no compiled neural ALU) | H2, H4 (hybrid vs purely learned math) |
| **`CTRL-NO-TRANSPORT`** | `NEON-UNI01 v0` with `W_tr = 0` (`transport_open=False`) | H2 (`NEON08-E1` directed transport necessity) |
| **`CTRL-NO-WORKSPACE`** | `NEON-UNI01 v0` with `workspace_open=False` (no persistent `(K, V, u)` slot memory) | H2 (workspace causal role in binding & multi-turn memory) |
| **`CTRL-SHUFFLE-DEF`** | `NEON-UNI01 v0` trained with within-POS shuffled definitions (`C-shuffle`) | H3 (rules out surface word-string memorization) |
| **`CTRL-PROG-ONLY`** | `NEON-UNI01 v0` with `RoutedComputeBlock` frozen/zeroed (only compiled ALU + attention) | H4 (programmed vs hybrid discovery on Stage G) |
| **`CTRL-UNCONSTR-ADAMW`** | Stage-G continuation from canonical checkpoint using standard AdamW (no projection, standard WD) | H5 (preservation vs catastrophic forgetting) |
| **`CTRL-WEIGHT-ROLLBACK`** | Aborted Stage-G probe restoring only weights `theta` (leaving `m, v, step` polluted) vs `TXN_FULL` | H5 (`NEON10-F1` / `NEON11` rollback integrity) |

---

## 3. Qualification Instruments & Failure Criteria

All linguistic and mathematical qualification MUST use **free-running greedy autoregressive generation** from `<BOS> <Q> ... <A>` until `<EOS>` (no teacher-forced answer prefixes, no future tokens, no external symbolic calculator).

1. **Step-0 Verification Gate (`M0`):**
   - Analytical vs. central finite-difference gradient check across ALL 47 parameter tensors: max relative error `< 1e-6`.
   - Exact causal invariance check: modifying future tokens `x_{t+k}` (`k >= 1`) changes logits at position `t` by exact `0.000e+00`.
   - Exact Native Neural ALU unit verification: `100%` exactness across all 10 primitives on exhaustive integer test grid (`a, b in [0..31], s in {0,1}`).
   - Free-running generation smoke test (variable length, `<EOS>` termination, multi-turn workspace carryover).
   - Complete 9-component checkpoint save/load & Split-Transaction rollback exactness (`max |theta - theta'| == 0.0`, exact loss & logit bit-identity).
2. **Active Supervision Boundary Protocol (every 25 updates):**
   - Log free-running generated text samples (language, definitions, polysemy, math, variable binding, syllogism, multi-turn).
   - Measure held-out exact-match generation (`G0, G1, G2, G3, G4, G5, G6, G7`) and Native ALU register/opcode accuracy.
   - Run **live causal interventions** at key milestones:
     - **CI-ALU (Register Patching):** Patch internal neural register `r_a` inside `NativeNeuralALU` during free-running generation (`"what is 7 plus 5 ?"` with `r_a` patched `7 → 9` → verify generated token shifts `12 → 14`!).
     - **CI-WS (Workspace Counterfactual Patching):** Swap persistent workspace `(K, V, u)` between two dialogue bindings (`x=4` vs `x=9`) and verify Turn-2 generated output flips accordingly!
     - **CI-TR (Directed Transport Ablation):** Toggle `W_tr = 0` at inference and measure compositional/binding drop.
     - **CI-GENUS (ANLU Genus Substitution):** Substitute genus word in definition (`square is a circle` vs `square is a rectangle`) and verify conceptual representation & inferred property shift!
   - Inspect representation geometry: embedding/hidden effective rank, `||E||` norm, functional-type accuracy (`W_type`), same-POS polysemy cosine separation, routing entropy `H(g_route)`, gradient norms, optimizer moment norms, and retained incumbent metrics.
   - Record an explicit developmental diagnosis & decision (continue, adjust curriculum/LR/WD, intervene, expand/reclaim pathway, or rollback) and persist the complete checkpoint.

---

## 4. Expenditure Accounting

Every experiment meters and reports:
- Stored, trainable, active, and protected parameter counts.
- Persistent workspace bytes and optimizer state bytes.
- Forward, backward, generation, observation, causal-intervention, verification, and rollback FLOPs and wall-clock seconds.
- Total cumulative developmental expenditure across all boundaries, controls, and Lean 4 formal verification builds.
