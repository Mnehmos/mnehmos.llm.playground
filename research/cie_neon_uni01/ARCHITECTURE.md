# CIE-NEON-UNI01 — Architecture Specification (`NEON-UNI01 v0`)

**Lineage:** New flagship unified neural computer lineage (`research/cie-neon-uni01`), freshly initialized, independent of `NEON11`, `GLM01–03`, and `UNI01-ANLU`.  
**Implementation Substrate:** Pure NumPy (`float64`) with exact analytical backpropagation (finite-difference verified to `< 1e-6`), 100% deterministic CPU execution, exact 9-component Split-Transaction rollback, and direct Lean 4 correspondence.

---

## 1. Unified Functional Architecture

Rather than bolting separate language and symbolic modules together, `NEON-UNI01 v0` integrates all nine functional responsibilities into **one persistent, strictly causal, autoregressive neural network** of **99,173 trainable parameters** (within the ~100K initial budget):

```
Tokens x_{0..T-1}  (+ optional persistent workspace state W_0 = (K_0, V_0, u_0))
   │
   ▼  [Layer 0] Tied Whole-Word Embedding E (256×64) + Positional P (64×64)
   │            (+ zero-param frozen orthogonal char-hash OOV fallback)
   ▼  [Layer 1] Multi-Head Causal Self-Attention (H=4, d_head=16) + RMSNorm
   │            ├──► [Aux Training-Only] ANLU Functional Type Head W_type (64→12)
   │            └──► [Aux / Geometry]    ANLU Conceptual Geometry W_concept (64→32) + Low-Rank Rel
   ▼  [Layer 2] Persistent Associative Workspace + Directed Transport + Hybrid Neural Computer
   │            (Executed causally for t = 0..T-1):
   │            1. Workspace Read: q_t = L2Norm(h1_t W_q) → attn_r → m_read_t ∈ R^32
   │            2. Directed Transport Bridge (NEON08-E1):
   │                 z1_tr_t = h1_t W_tr (64×64),   m_tr_t = m_read_t W_tr_ws (32×64)
   │                 u_in_t  = [z1_tr_t ; m_tr_t] ∈ R^128
   │            3. Native Compiled Neural ALU (CPU01 / EDI exact ReLU+bilinear core):
   │                 regs_t  = 16 · (h_comb_t W_reg_read + b_reg_read) ∈ R^4  (r_a, r_b, r_c, r_cond)
   │                 alu_raw = ExactNeuralALU(r_a, r_b, r_c, r_cond) ∈ R^10
   │                 g_op_t  = softmax(u_in_t W_op_gate + b_op_gate) ∈ Δ^9
   │                 r_out_t = ⟨g_op_t, alu_raw⟩
   │                 alu_δ_t = σ(h_comb_t w_alu + b_alu) · (tanh([alu_raw; r_out_t]/16) W_alu_out + b_alu_out)
   │            4. Adaptive 4-Pathway Routed Learnable Compute Block (NEON11 / CIE-FV02):
   │                 g_route = softmax(h1_t W_g + b_g) ∈ Δ^3
   │                 rte_δ_t = Σ_{k=0}^3 g_route[k] · (GELU(u_in_t W_in[k] + b_in[k]) W_out[k]) + b_out
   │            5. Compute-Enriched Residual State:
   │                 h2_t    = RMSNorm(h1_t + rte_δ_t + alu_δ_t)
   │            6. Workspace Writeback (GLM01 Asymmetric Slot Allocation):
   │                 a_free  = softmax(-12 u_t - 2 · slot_idx)
   │                 a_match = softmax(β_m (K_t k_w))
   │                 w_eff   = g_w · (g_ov a_match + (1 - g_ov) a_free)
   │                 K_{t+1}, V_{t+1} ← (1 - w_eff)(K_t, V_t) + w_eff (k_w, v_w)
   │                 u_{t+1} ← u_t + w_eff (1 - u_t)   ∈ [0, 1]^8
   ▼  [Layer 3] Layer 2 Compositional Causal Self-Attention (H=4, d_head=16) + RMSNorm
   ▼  [Layer 4] Compact Residual FFN (64→64→64, GELU) + RMSNorm → h_final_t
   ▼  [Decoder] GLM01 Norm-Aligned Autoregressive Decoder (Tied E):
                g_mem = σ(h_final_t w_dec + b_dec)
                o_t   = g_mem · RMSNorm(m_read_t W_ws_dec) + (1 - g_mem) · RMSNorm(h_final_t)
                logits_t = exp(log_temp) · (o_t · L2Norm(E)^T) + b_vocab  ∈ R^256
```

---

## 2. Exact Native Compiled Neural ALU (`NativeNeuralALU`)

Grounded in `CPU01` (`repo_core.py`), `EDI` (`O01_Nand.lean`), and `CIE Phase VIII` (`60_phase8_results.md`), all 10 native operations are executed strictly via **exact neural affine, ReLU, and bilinear layers** with zero Python conditional branching and zero symbolic fallback:

| Index | Op | Neural Realization (Exact on Integers $a, b, c \in [0, M],\; s \in \{0,1\}$, $M=64$) | Provenance |
|---|---|---|---|
| 0 | `ADD` | $\mathrm{ReLU}(a + b) - \mathrm{ReLU}(-(a + b))$ | Exact 2-ReLU identity |
| 1 | `SUB` | $\mathrm{ReLU}(a - b) - \mathrm{ReLU}(-(a - b))$ | Exact 2-ReLU difference |
| 2 | `SCALE2_ADD` | $\mathrm{ReLU}(2a + b) - \mathrm{ReLU}(-(2a + b))$ | Affine composition primitive ($2x + c$) |
| 3 | `MUL` | $a \odot b$ (2nd-order neural bilinear gate) | CIE-FV02 `M4` bilinear composition |
| 4 | `CMP_GT` | $\mathrm{ReLU}(a - b) - \mathrm{ReLU}(a - b - 1)$ | CPU01 piecewise-linear strict `>` |
| 5 | `CMP_EQ` | $\mathrm{ReLU}(a - b + 1) - 2\,\mathrm{ReLU}(a - b) + \mathrm{ReLU}(a - b - 1)$ | CPU01 piecewise-linear exact `=` hat |
| 6 | `BOOL_AND` | $\mathrm{ReLU}(a + b - 1)$ | Exact Boolean AND on $\{0,1\}^2$ |
| 7 | `BOOL_NAND` | $\mathrm{ReLU}(2 - a - b) - \mathrm{ReLU}(1 - a - b)$ | EDI `O01` exact NAND on $\{0,1\}^2$ |
| 8 | `SELECT` | $\mathrm{ReLU}(a + M s - M) + \mathrm{ReLU}(b - M s)$ | CPU01 `mask` exact conditional select |
| 9 | `MOD16` | $a - 16 \sum_{k=1}^{4} \big(\mathrm{ReLU}(a - 16k + 1) - \mathrm{ReLU}(a - 16k)\big)$ | CPU01 exact modulo reduction on $[0, 64]$ |

- **Hybrid Execution:** Compiled ALU weights are protected constants; its register-read (`W_reg_read`), opcode-routing (`W_op_gate`), output projection (`W_alu_out`), and residual injection gate (`w_alu_gate`) are fully trainable. Meanwhile, the parallel 4-pathway `RoutedComputeBlock` learns unfamiliar or non-compiled relationships (e.g., novel functions, contextual compositions, and semantic transformations) directly from experience.
- **Ablation & Causal Hooks:** The model exposes exact runtime toggles (`alu_open`, `transport_open`, `workspace_open`, `pathway_mask`) and causal intervention hooks (`patch_alu_regs`, `patch_workspace`, `patch_h1`, `patch_z1_tr`) without altering parameter layout.

---

## 3. Exact Parameter & Memory Accounting

| Component | Parameter Tensors | Shape(s) | Trainable Params |
|---|---|---|---|
| Embeddings (tied decoder) | `E`, `P` | `(256,64)`, `(64,64)` | `20,480` |
| Layer 1 Causal Attention | `W_Q1, W_K1, W_V1, W_O1, gamma_1` | `4×(64,64)`, `(64,)` | `16,448` |
| Associative Workspace | `W_q_ws, W_k_ws, W_v_ws, w_gw, b_gw, w_gov, b_gov, W_tr_ws, log_beta_r, log_beta_m` | `(64,16)×2, (64,32), 2×65, (32,64), 2` | `6,276` |
| Directed Transport Bridge | `W_tr` | `(64,64)` | `4,096` |
| Native Neural ALU Interface | `W_reg_read, b_reg_read, W_op_gate, b_op_gate, W_alu_out, b_alu_out, w_alu_gate, b_alu_gate` | `(64,4)+4, (128,10)+10, (11,64)+64, 65` | `2,383` |
| Routed Compute Block (`K=4, r=24`) | `W_g, b_g, W_in, b_in, W_out, b_out, gamma_2` | `(64,4)+4, (4,128,24)+96, (4,24,64)+64, 64` | `18,916` |
| Layer 2 Compositional Attention | `W_Q2, W_K2, W_V2, W_O2, gamma_3` | `4×(64,64)`, `(64,)` | `16,448` |
| Layer 2 Compact FFN | `W_f1, b_f1, W_f2, b_f2, gamma_4` | `(64,64)+64, (64,64)+64, 64` | `8,384` |
| Norm-Aligned Decoder | `W_ws_dec, w_dec_gate, b_dec_gate, log_temp, b_vocab` | `(32,64), 65, 1, 256` | `2,370` |
| ANLU Auxiliary Heads | `W_type, b_type, W_concept, b_concept, U_rel, V_rel` | `(64,12)+12, (64,32)+32, 2×(32,8)` | `3,372` |
| **Total Trainable** | **47 tensors** | `float64` (`793.4 KB` raw weights) | **`99,173`** |

- **Protected Compiled Parameters:** Exact integer/piecewise-linear constants inside `NativeNeuralALU` (0 drift).
- **Persistent Workspace State (per conversation):** `(K, V, u)` = `8×16 + 8×32 + 8` = `392` float64 scalars (`3.14 KB`).
- **Optimizer State (`PreservingAdamW`):** First moment `m` (`99,173`), second moment `v` (`99,173`), anchor `theta_anc` (`99,173`) = `297,519` float64 scalars (`2.38 MB`).
- **Forward / Backward Compute:** ~`0.24 MFLOPs` forward, ~`0.48 MFLOPs` backward per token (~`0.72 MFLOPs/token` total; explicitly metered per forward, backward, observation, verification, and rollback call).

---

## 4. Persistent Developmental & Preservation Mechanisms

1. **`PreservingAdamW` (CIE-FV02 + GLM02 Exp 1):**
   - Computes complete candidate displacement $u^{\text{cand}} = -\eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda (\theta_t - \theta_{\text{anc}})$ (anchor-centered decoupled weight decay, zero drift at $\theta_{\text{anc}}$!).
   - Projects $u^{\text{cand}}$ onto incumbent non-interference constraints $\langle g_i, \delta \rangle \le -s_i$ (with deadband curvature barrier slack $s_i = \frac{L_K}{2} \epsilon_{\max}^2$ when incumbent loss nears budget $B_{\text{inc}}$) and trust-region ball $\|\delta\|_2 \le \epsilon_{\max}$.
   - Synchronizes first-moment buffer $m_t$ back onto the safe halfspace to prevent momentum windup (`CIE_NEON_GLM01_FiniteStep` P2b).
2. **9-Component `SplitTransaction` Manager (NEON10-F1 + NEON11 §3.4):**
   - Snapshots and restores all 8 execution state components (`params`, `m`, `v`, `step`, `lr_state`, `rng_state`, `curriculum_cursor`, `workspace_buffers`) bit-for-bit (`0.000e+00` diff), while preserving the append-only 9th component `K_dev` (negative certificates and supervision history) across rollbacks.
3. **Function-Preserving Modular Expansion (CIE-FV02 `RenewableFreedom` + GLM02 Exp 3):**
   - **Asymmetric Pathway Insertion/Reactivation:** New or reclaimed routed pathway $k^*$ initialized with $W_{\text{out}}[k^*] = 0, W_{\text{in}}[k^*] \neq 0$ yields `0.00e+00` step-0 logit perturbation while maintaining strictly nonzero new-task gradients.
   - **Function-Preserving Vocabulary Expansion:** Appending a new token row $e_{\text{new}}$ initialized via frozen orthogonal char-hash projection leaves all existing token probabilities strictly invariant on existing sequences.
