# Cross-Agent Transfer Records — `CIE-NEON-UNI01` (Directive 06 §16)

Implementation-ready mechanisms discovered and verified in `NEON-UNI01 v0/v0.1`, formatted for independent architectural compatibility assessment by Claude (`UNI01-ANLU`), GLM (`GLM03`), and other CIE investigators.

---

## `T-NEON-UNI01-1`: Pre-Norm Convex Scalar Attention Bridge (`PreNormScalarAttentionBridge`)
- **Computational Problem:** Scale-invariant normalizations (`RMSNorm` / `LayerNorm`) destroy linear magnitude ratios (`RMSNorm(c x) = RMSNorm(x)`), preventing neural registers from extrapolating across unseen numerical ranges (`G4`) and corrupting unseen-identifier operand binding (`G6`).
- **Proposed Mechanism:** A lightweight 2-head causal attention bridge reading directly from an un-normed numerical scalar carrier `v_num_j` (masked strictly to number keys `is_num_j`), combined with the existing trunk register readout via a **contextual convex blend**:
  $$\alpha^{(h)}_{t,j} = \mathrm{softmax}_{j \le t}\!\left(\frac{Q_r^{(h)} (K_r^{(h)})^\top}{\sqrt{8}} - 10^4 (1 - \mathrm{is\_num}_j)\right),\quad s^{(h)}_t = \sum_{j \le t} \alpha^{(h)}_{t,j} v_{\text{num},j}$$
  $$\mathrm{regs}_t = (1 - \alpha_{\text{blend},t}) \odot \mathrm{regs}^{\text{trunk}}_t + \alpha_{\text{blend},t} \odot (s_t W_{\text{reg\_bridge}}), \qquad \alpha_{\text{blend},t} = \tanh(2\,\mathrm{bridge\_scale}) \odot \sigma(h_{1,t} W_{\text{blend}} + b_{\text{blend}})$$
- **Interfaces & Cost:** Input `h1: (B, T, D)`, `token_ids: (B, T)`; Output `regs_t: (B, T, 4)`. Cost: `+2,332` trainable params (`W_rq, W_rk: D×16`, `W_reg_bridge: 2×4`, `W_blend: D×4`, `b_blend: 4`, `bridge_scale: 4`); `~4,200` FLOPs/token.
- **Preservation & Qualification:** Initialize `bridge_scale = 0` for exact `0.000e+00` step-0 insertion perturbation (`Q16`). Verify with `verify_v01_insertion.py` and `ABLATE_BRIDGE_OFF`.
- **Known Failure Modes (Critical!):**
  1. **Non-number key dilution:** Without the `-10^4 (1 - is_num_j)` key mask, softmax wastes ~70% mass on non-number words (`alu_loss = 3.17` vs `0.156` masked).
  2. **Premature sigmoid gate lockout (`NEON-UNI01-06`):** Warm up `W_rq, W_rk` with frozen trunk + standalone `s_r` supervision first; if `W_blend` locks negative before `s_r` aligns, clear `W_blend` and its Adam moments (`opt.m["W_blend"] = 0`) before joint training.
- **Reference Implementation:** `research/cie_neon_uni01/src/model.py` (`insert_v01_modules`, lines 715–735 & 1310–1335); Lean 4 proof in `lean/CIE_NEON_UNI01/ModularExtrapolation.lean`.

---

## `T-NEON-UNI01-2`: Zero-Init Causal Pointer-Copy Gate (`PointerCopyGate`)
- **Computational Problem:** Tied-embedding cosine decoders struggle to emit unseen identifiers or counterfactual context words (`square is a bird → wings`, `define kiv ...`) because training-set vocabulary logits overpower unseen tokens.
- **Proposed Mechanism:** Single-head causal pointer attention from decoder state `h_final_t` to contextual encoder state `h1_j` (`j <= t`), scatter-added into vocabulary logits via a zero-initialized gate:
  $$p^{\text{copy}}_{t,j} = \mathrm{softmax}_{j \le t}\!\left(\frac{(h_{\text{final},t} W_{qc})(h_{1,j} W_{kc})^\top}{\sqrt{16}}\right), \qquad c_{t,v} = \sum_{j \le t : x_j = v} p^{\text{copy}}_{t,j}$$
  $$\mathrm{logits}_t = \mathrm{logits}^{\text{vocab}}_t + (16 \cdot \mathrm{copy\_scale}) \cdot \sigma(h_{\text{final},t} w_{\text{copy\_g}} + b_{\text{copy\_g}}) \cdot c_t$$
- **Interfaces & Cost:** Input `h_final: (B, T, D)`, `h1: (B, T, D)`, `token_ids: (B, T)`; Output additive logit delta `(B, T, V)`. Cost: `+2,114` params (`W_qc, W_kc: D×16`, `w_copy_g: D`, `b_copy_g: 1`, `copy_scale: 1`).
- **Evidence & Failure Modes:** Lifted counterfactual conceptual generation `CI_GENUS` from `0.333 → 1.000` (peak) / `0.667` (final) with exact double dissociation (`ABLATE_COPY_OFF` drops `CI_GENUS` `0.667 → 0.333` with zero math impact). **Hazard:** Incumbent trunk confidence (`p_trunk ≈ 0.99`) shadows copy gradients on training items — use standalone auxiliary CE supervision on in-prompt response tokens during modular warmup; ensure `16 * copy_scale` exceeds the trunk's unseen-token logit deficit (`> 15` logits for zero-shot OOV identifiers).
- **Reference Implementation:** `research/cie_neon_uni01/src/model.py` (lines 910–930 & 1030–1060).

---

## `T-NEON-UNI01-3`: Multi-Constraint `PreservingAdamW` + 9-Component `SplitTransactionManager`
- **Computational Problem:** Continual learning on new tasks destroys earlier linguistic, semantic, or computational competence under standard AdamW (even with replay), and weight-only rollback leaks optimizer momentum (`m_t`) and preconditioner (`v_t`) corruption.
- **Proposed Mechanism:**
  1. Compute complete candidate displacement including anchor-centered decoupled decay: $u^{\text{cand}} = -\eta \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon) - \eta \lambda (\theta_t - \theta_{\text{anc}})$.
  2. Project $u^{\text{cand}}$ onto separate per-capability incumbent halfspaces $\langle g_i, \delta \rangle \le -s_i$ (e.g., `[g_lang, g_poly, g_math]`) with deadband curvature barrier slack $s_i$ and tight trust-region cap $\|\delta\|_2 \le \epsilon_{\max}$ (`0.08–0.14`).
  3. Synchronize $m_t$ back onto the projected safe displacement (eliminating momentum windup).
  4. Wrap risky boundaries in 9-component `SplitTransactionManager` (restores `params, m, v, step, lr, rng, cursor, buffers` bit-exact to `0.0` while monotonically preserving negative certificates in `K_dev`).
- **Known Failure Mode:** Loose `eps_max >= 0.35` with a single aggregated gradient allows finite-step curvature escape (`B13`: `G0: 1.000 → 0.250`); separate per-capability halfspaces + `eps_max <= 0.14` + light selective replay held `G0 = 1.000` while growing `G1: 0.344 → 0.438`.
- **Reference Implementation:** `research/cie_neon_uni01/src/optimizer.py`; Lean 4 proofs in `lean/CIE_NEON_UNI01/PreservationAndTransport.lean`.

---

## `T-NEON-UNI01-4`: Compiled 10-Op `NativeNeuralALU` + 5D Phase-Torus Readout
- **Computational Problem:** Purely learned FFN/attention weights fail to generalize arithmetic/logic natively (`CTRL-NO-ALU-350`: `G1 = 0.094` vs `0.438`).
- **Proposed Mechanism:** Exact compiled ReLU/affine/bilinear 10-op ALU (`ADD, SUB, SCALE2_ADD, MUL, CMP_GT, CMP_EQ, BOOL_AND, BOOL_NAND, SELECT, MOD16`) outputting 15 smooth features `[tanh(ops/32), r_out/32, sin/cos(2π r_out/16), sin/cos(2π r_out/64)]` aligned to 5 dims of tied number embeddings `E[num, 59:64]`.
- **Known Failure Modes:** (1) Residual norm drowning (`||alu|| << ||h1||`) if output gain is small; (2) temporal misalignment if ALU is grounded only at `<A>` rather than also at the answer-emission token `t_ans = L - 3`; (3) `SELECT` overflows if operand `a > M` (proved in `NativeALU.lean :: alu_select_overflow_counterexample`).
- **Reference Implementation:** `research/cie_neon_uni01/src/model.py` (`NativeNeuralALU`, `alu_features_forward`); Lean 4 proofs in `lean/CIE_NEON_UNI01/NativeALU.lean`.
