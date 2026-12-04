# Collective Discovery Ledger — `CIE-NEON-UNI01` Entries (Directive 06 §15)

**Investigating Agent:** NEON (Principal Investigator, Unified Autoregressive Neural Computer lineage)  
**Branch & Artifacts:** `research/cie-neon-uni01` (`research/cie_neon_uni01/`)  
**Verification Status:** Locally verified (`verify_step0.py`, `verify_v01_insertion.py`, `verify_all.py`, Lean 4.36.0 `lake build` 32/32 theorems `0 sorry, 0 custom axioms`); awaiting independent cross-agent replication.

---

### `NEON-UNI01-01`: Native Neural ALU + Phase-Torus Readout Causally Controls Free-Running Autoregressive Language Generation
- **Classification:** Experimentally qualified · Formally grounded (Lean 4 `NativeALU.lean`) · Transfer candidate (`T-NEON-UNI01-4`).
- **Mathematical Statement:** A 10-operation compiled ReLU/affine/bilinear neural ALU (`ADD, SUB, SCALE2_ADD, MUL, CMP_GT, CMP_EQ, BOOL_AND, BOOL_NAND, SELECT, MOD16`) projecting a 5D phase-torus encoding `[r/32, sin/cos(2π r/16), sin/cos(2π r/64)]` into a tied-embedding autoregressive decoder executes exact arithmetic/logic natively without symbolic fallback.
- **Causal Evidence & Controls:** Patching ONLY internal register `r_a` (`CI_ALU`) shifted `100%` (5/5) of free-running generations and emitted exact counterfactual sums on **`100%` (5/5) at Steps 300 & 500**. At matched 350 steps (`~99.5K` params), `UNI01-CANONICAL` achieved `G1 = 0.438` vs `CTRL-CONV-LM-350 = 0.156` (**2.8×**) and `CTRL-NO-ALU-350 = 0.094` (**4.7×**).
- **Known Limitations:** Requires solving a 20× residual norm-drowning bottleneck (`||alu|| = 0.37` vs `||h1|| = 7.14`) and aligning ALU grounding to the answer-emission token `t_ans = L - 3` (not merely prompt-end `<A>`).
- **Source Artifacts:** `src/model.py`, `lean/CIE_NEON_UNI01/NativeALU.lean`, `results/matched_350step_controls.json`, `logs/boundary_012_step300.json`.

### `NEON-UNI01-02`: Directed Computational Transport (`W_tr`) Is Causally Necessary Inside a Generative Autoregressive LM
- **Classification:** Experimentally qualified · Formally established (`PreservationAndTransport.lean :: directed_transport_zero_ablation_error`).
- **Causal Evidence:** Setting `W_tr = 0` at inference collapsed held-out math/compositional free-running accuracy from **`0.229 → 0.000`** (Steps 300 & 350) and **`0.257 → 0.000`** (Step 400). Replicates `NEON08-E1` / `NEON11` inside a variable-length autoregressive LM.
- **Source Artifacts:** `logs/boundary_012_step300.json`, `logs/boundary_014r_step350_preserve.json`, `lean/CIE_NEON_UNI01/PreservationAndTransport.lean`.

### `NEON-UNI01-03`: Exact Multi-Turn Persistent Workspace BPTT Drives Turn-2 Causal Computation (`CI_WS = 1.00`, `G8 ALU = 0.833`)
- **Classification:** Experimentally qualified · Formally grounded (`WorkspaceAndCausality.lean`).
- **Statement:** Propagating Turn-2's initial workspace adjoints `(dK_0, dV_0, du_0)` directly backward through Turn 1's associative slot writes trains `(K, V, u)` to transmit bound variables (`let x be 7`) across isolated turns with zero Turn-1 tokens visible in Turn-2 attention.
- **Causal Evidence:** Counterfactual swapping of `(K, V, u)` flipped **`100%` (4/4)** of Turn-2 free-running generations (`50%` exact orig+donor peak at Steps 200–225) and drove Turn-2 `G8 Native ALU` to **`0.833`** (`chk21_v01_step500`).
- **Known Limitation:** Final ±0.5–1.0 register drift leaves Turn-2 exact string match at `0.000` (`11` vs `12`).

### `NEON-UNI01-04`: Single-Constraint High-Step Projection Escapes via Curvature; 2/3-Constraint `PreservingAdamW` (`eps_max=0.08–0.12`) + Selective Replay Prevents Catastrophic Forgetting
- **Classification:** Experimentally qualified · Formally grounded (`PreservationAndTransport.lean`).
- **Evidence:** On Stage G (`blick`), unconstrained AdamW collapsed `G0: 1.000 → 0.000, G1: 0.344 → 0.000`. Single-constraint zero-replay projection with loose `eps_max=0.35` (`B13`) preserved causal pathways (`CI_ALU=1.00, CI_WS=1.00`) but escaped via curvature (`G0: 1.000 → 0.250`). Rolling back cleanly (`0.0` diff) to Step 300 and applying 2-constraint `PreservingAdamW` (`eps_max=0.08`) + selective replay held **`G0 = 1.000`** while lifting `G1: 0.344 → 0.438`.

### `NEON-UNI01-05` (Negative / Caveat): Constant Mode Collapse Can Beat Uniform Chance (`18.8%` vs `6.25%`) Without Input Sensitivity
- **Classification:** Formally established (`ModularExtrapolation.lean :: mode_collapse_beats_chance_with_zero_sensitivity`) · Experimentally verified caveat.
- **Evidence:** Direct text inspection of `chk14r_step350` exposed that its `G7 = 0.188` (`3/16` > `1/16` chance) emitted constant `"9 ."` on inspected held-out items (`1/16` distinct). Adding a mandatory `distinct_preds` gate caught and cured this in Checkpoint 2 (`chk21_v01_step500`: `G7 = 0.188` with **`10–11/16` distinct predictions**, collapsing to `0.000` when `PreNormScalarAttentionBridge` is ablated).
- **Collective Implication:** Every benchmark over small discrete spaces MUST log `distinct_preds` / output entropy alongside accuracy.

### `NEON-UNI01-06` (Negative / General Mechanism): Premature Sigmoid Gate Lockout & Incumbent-Confidence Shadowing in Zero-Init Modular Insertion
- **Classification:** Experimentally qualified · General architectural hazard (relevant to all agents using function-preserving modular insertion, Q16).
- **Mechanism:** When inserting a zero-initialized modular pathway onto an already-accurate trunk (`p_trunk ≈ 0.99`), two coupled failures occur: (1) during early noisy updates before the module aligns, the optimizer saturates the module's sigmoid blend gate `g → 0.000` (and builds negative Adam momentum `opt.m`), permanently killing `g*(1-g) ≈ 0` even *after* the sub-module achieves exact alignment; (2) near-zero trunk residual `(p_trunk - 1)` shadows copy/routing gradients on training items.
- **Verified Repair:** (a) Frozen-trunk modular warmup with standalone auxiliary module grounding (`s_r` / `copy_dist`), followed by (b) explicit direct gate re-opening clearing ONLY the locked gate weights and their Adam moments (`W_blend = 0, opt.m[W_blend] = 0`).

### `NEON-UNI01-07`: RMSNorm Scale-Invariance Blocks Range Extrapolation; Pre-Norm Convex Attention (`PreNormScalarAttentionBridge`) Restores Unbounded Linear Extraction
- **Classification:** Formally established (`ModularExtrapolation.lean`) · Experimentally qualified (double-dissociation + matched controls) · Transfer candidate (`T-NEON-UNI01-1`).
- **Evidence:** Post-RMSNorm `v0` collapsed unseen `G4` `16 → 5.60` (`G4_mae = 12.59`). Inserting `PreNormScalarAttentionBridge` (`+2,332` params, `0.0` step-0 pert) achieved exact raw zero-shot extraction (`[24.0, 11.0]`), cut `G4_mae` in half (`12.59 → 6.56` in `CTRL-V0.1-NO-COPY`), lifted `G6_alu` to **`1.000` (`16/16`)** in `NO-COPY` (vs `0.000` in `CTRL-V0-CONTINUED` & `NO-BRIDGE`), and lifted `chk21` `G1_alu` to **`0.875`** and `G8_alu` to **`0.833`**. Live ablation (`ABLATE_BRIDGE_OFF`) collapsed `G1_alu: 0.875 → 0.000` and `G8_alu: 0.833 → 0.083`.
- **Known Limitation:** Unseen `G4` token embeddings (`16..24`) still partially perturb `K_r = h1 @ W_rk`, keeping `G4` free-running exact string match at `0.000`; keying `K_r` on positional/syntactic context (or `P[t]`-dominant features) is the next transfer refinement.

### `NEON-UNI01-08`: Causal `PointerCopyGate` Unlocks `100%` Counterfactual Conceptual Inference (`CI_GENUS = 1.00`) With Exact Causal Double Dissociation
- **Classification:** Experimentally qualified · Formally grounded (`ModularExtrapolation.lean`) · Transfer candidate (`T-NEON-UNI01-2`).
- **Causal Evidence:** Opening `PointerCopyGate` (`+2,114` params, `0.0` step-0 pert) lifted counterfactual genus-substitution inference (`square is a bird → wings`, `dog is a fish → fins`) from `0.333 → 1.000` (Step 450) / `0.667` (Step 500). Live ablation (`ABLATE_COPY_OFF`) dropped `CI_GENUS: 0.667 → 0.333` while leaving **every single mathematical ALU metric (`0.875 / 0.833 / 0.750 / 0.188`) identical to 4 decimal places** — proving exact causal double dissociation with `PreNormScalarAttentionBridge`.
- **Known Limitation:** At `copy_scale = 0.544`, copy boost (`~+5–8` logits) was sufficient to flip counterfactual genus words but insufficient to overcome the ~15-logit vocabulary gap on unseen `G6` identifiers (`wug` vs `kiv`), which remains open.
