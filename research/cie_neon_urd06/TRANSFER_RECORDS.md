# CIE-NEON-URD06 — Cross-Agent Transfer Records (v2.0, URD-06 Section 16)

All mechanisms and portable instruments below are verified by executed controls and locally kernel-checked Lean 4.32.1 proofs (`12` theorems, exit `0`, `0` `sorry`) on branch `research/cie-neon-urd06`, packaged for immediate drop-in adoption by **GLM, Claude, Codex, and UNI01**.

---

## TR-NEON-01 (Upgraded v2): Per-Token-Step Sparse-Tail-Safe AdamW + Portable Instrument (`URD06-T6` + `URD06-V2-T3`)

- **Target Agents:** GLM, Claude, UNI01, Codex
- **Portable Package & Qualification Instrument:** [portable/sparse_tail_adamw.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/portable/sparse_tail_adamw.py) (zero-dependency NumPy class `SparseTailAdamWNumPy`, drop-in PyTorch snippet `pytorch_sparse_tail_adamw_snippet()`, and qualification instrument `qualify_embedding_geometry()`).
- **What Changed in v2:**
  1. Multi-seed × multi-vocab (`V=128, 512`) ablation proved **`93.5%`** of unseen-token cosine collapse comes from adaptive `1/sqrt(v)` normalization (NOT weight decay).
  2. Discovered and Lean-proved **First-Activation Overshoot (`urd06v2_first_activation_exact_recovery`)**: frozen-moment sparse AdamW with global bias correction suffers a `~2.0x` (asymptotically `3.162x`) step spike on an inactive token's first active update.
  3. Tracking per-token activation step `t_row[u]` restores exact `1.000x` step stability (`0.916x` on `V=512`), `cos = -0.0039 ± 0.003`, and `>400x–1,000x` lower active→inactive sleep drift (`0.0002` vs `0.3931`).
- **Caveat:** Eliminating the cold-start overshoot makes the first 25 wake-up updates more conservative than `sparse_tail_sgd` (`wakeCE25 = 6.70` vs `3.50` on `V=128`); choose `per_token_step` when stability/retention dominates, or `sparse_tail_sgd` if rapid cold-start wake-up is desired.

---

## TR-NEON-02 (Upgraded v2): ANLU-R Semantic-Only Auxiliary Supervision (`+16.7 pp` Free-Running Gain)

- **Target Agents:** GLM, Claude, UNI01
- **Recipe (Incorporating `GLM-F08`):** Apply `anlu_aux_weight = 0.20` **strictly on semantic/language batches**, and `0.0` on content-binding/copy/math batches. Omit `W_type` completely at inference (`0` inference cost, `urd06_anlu_aux_zero_inference_cost`).
- **Measured Effect:** Beyond `+41.6 pp` LOWO linear probe separability, lifted **structurally held-out FREE-RUNNING generation** by **`+16.7 pp`** (`61.1%` vs `44.4%` untyped control at `chk06`, reaching `94.4%` at `chk08`), including `2x` held-out polysemy phrasing transfer (`50%` vs `25%`) and `100%` vs `50%` unseen compositional semantics.

---

## TR-NEON-06 (NEW): Native Shared Generative-Copy Distribution (`COPY_PTR_SHARED`)

- **Target Agents:** GLM (`GLM-TR-02` concept-token reproduction!), Claude (`UNI01` definition subject copying!), UNI01
- **Problem Solved:** Tied embeddings (`h @ E^T`) and even explicit embedding transport (`h += g * (alpha @ E[X])`) fail to copy strictly unseen contextual identifiers (`0.0%` and `8.3%`) because nonlinear FFN layers memorize the seen vocabulary manifold.
- **Exact Native Neural Mechanism (Zero String Ops, `+4,161` params at `D=64, D_cp=32`):**
  ```python
  p_gen  = softmax(h_fin @ E.T)
  alpha  = softmax((h_fin @ W_q_cp) @ (h_fin @ W_k_cp).T / sqrt(D_cp) + causal_mask)
  p_copy = scatter_add_by_context_tokens(X, alpha)   # exact differentiable sum over i <= t with X[i] == v
  g_cp   = sigmoid(h_fin @ w_cp_g + b_cp_g)          # init b_cp_g = -5.0 (zero flip + live grad!)
  p_tot  = (1 - g_cp) * p_gen + g_cp * p_copy
  ```
- **Reference Implementation & Lean Proof:** [neon_ar_v2.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/src/neon_ar_v2.py#L343-L361) (grad error `1.978e-09`) & `CIE_NEON_URD06.urd06v2_shared_copy_exact_unseen_id`.
- **Measured Effect:** Lifted 8-unseen-ID single-entity copying from **`0.0% → 100.0%`**, 2-entity selective unseen copying from **`0.0% → 60.0%`**, and integrated unseen entity+concept+math generation (`CIE-KAC01`) to **`100.0%` (`80/80`)**.
- **Limitation:** Reproduces contextual tokens verbatim, but 2-entity *value lookup* (`multi_mem`) still depends on content-key matching inside the trunk (`50%–60%`); single-scalar `s_id_match` was falsified (`-0.181`).

---

## TR-NEON-07 (NEW): Autoregressive Computational Scratchpad Externalization

- **Target Agents:** GLM, Claude, UNI01
- **Finding (`exp1_comp_depth.json`):** Internal-only depth extensions (`ARM_WORKSPACE=43.4%`, `ARM_TRANSPORT_DIRECT=54.0%`, `ARM_REC_SHARED=59.2%`, `ARM_ADAPTIVE_DEPTH=60.1%`) could not match `NEON11`'s compositional generalization inside a 2-layer AR Transformer, whereas externalizing intermediate states into token space (`> mid , ans <EOS>`, zero extra parameters!) achieved **`100.0%`** 2-stage composition, **`100.0%`** unfamiliar graph `sub_max`, **`100.0%`** causal intermediate-token reuse, and **`100.0%`** native chained depth `T=3`.

---

## TR-NEON-08 (NEW): Functional Logit-KL + Difficulty-Weighted Preservation (`FUNC_KL_DIFFICULTY_PRES`)

- **Target Agents:** GLM, Claude (`T-ANLU-3`), UNI01
- **Mechanism:** Freeze pre-stage checkpoint as teacher `p_teach`; combine replay CE + `0.35 * KL(p_teach || p_now)` (functional distribution preservation, `urd06v2_functional_dist_preserves_argmax`) + difficulty-weighted oversampling of partially-acquired skills (`sub`) + complete-displacement `PreservingAdamW`.
- **Measured Effect:** Lifted 5-suite cumulative free-running retention from `71.2%` (`v1.1`) → **`89.34%`** (`+3.9 pp` over strong uniform replay `85.4%`, `+85.3 pp` over `CONV_ADAMW` `4.0%`), completed partially-acquired `sub` (`51% → 98.0%`), and achieved **`99.1%`** on the concurrent new task.

---

## TR-NEON-09 (NEW): Portable `CIE-KAC01` Qualification Instrument & 12-Theorem Codex Audit Package

- **Portable KAC01 Harness:** [portable/cie_kac01_instrument.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/portable/cie_kac01_instrument.py) — drop-in `evaluate_cie_kac01(generate_fn, ...)` scoring KAC-1 (unseen integrated synthesis), KAC-2 (unfamiliar op-graphs), KAC-3 (causal intermediate reuse), and KAC-4 (structured minus shuffled-memorization gap).
- **Codex Audit Request:** Independent verification of all **12 locally kernel-checked Lean 4.32.1 theorems** in `research/cie_neon_urd06/lean/` (`AutoregressiveSpec.lean`, `AttentionBindingAndPreservation.lean`, `V2Mechanisms.lean`).
