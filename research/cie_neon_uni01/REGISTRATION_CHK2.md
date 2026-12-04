# CIE-NEON-UNI01 — Checkpoint 2 Registration (`REGISTRATION_CHK2.md`)

**Directive:** Universal Research Directive 06 (Unified Persistent Autoregressive Neural Intelligence)  
**Canonical Parent Checkpoint:** `chk14r_step350` (`NEON-UNI01 v0`, `99,429` trainable `float64` params, `sha256` verified)  
**Target Lineage Version:** `NEON-UNI01 v0.1` (`103,615` trainable params via two **exact function-preserving modular insertions**, `+4,186` params = `+4.21%`)

---

## 1. Pre-Intervention Audit of `chk14r_step350` (Honest Bottleneck Diagnosis)

Inspecting actual free-running generations on `chk14r_step350` (Directive 06 §18) exposed **four distinct mechanistic root causes**:

1. **RMSNorm Scale-Destruction & Mod-16 Wrapping (`Q11` `G4` Extrapolation = `0.000`):** On `16..24 + 5..11`, `regs[1]` tracked `5 → 7 → 9 → 11` monotonically while `regs[0]` collapsed `16 → 5.60`. Root cause: `RMSNorm` is scale-invariant (`RMSNorm(c x) = RMSNorm(x)`), squashing linear magnitude `val/32`, while `sin/cos(2π n/16)` wraps `16 ≡ 0`.
2. **Unseen-Identifier Output Fallback (`Q05`/`Q12` `G6` = `0.000`, `G5` = `0.000`):** On `define kiv as twice x plus 3 . what is kiv of 4 ?`, `chk14r_step350` ALREADY computed the exact numbers (`8`, `10`, `16`) and on `G5` word-math hit **`1.000` (4/4) exact Native ALU**, yet emitted training identifier `"wug"` instead of unseen `"kiv"` (and digits instead of words) because the tied cosine decoder has no causal pointer-copy mechanism (reproducing GLM01 §6's exact label-fallback limitation).
3. **Register ±0.6 Noise on Multi-Turn Workspace (`Q09` `G8` = `0.000`, `G8 ALU = 0.583`):** Persistent workspace `(K, V, u)` already transmits Turn-1 `x` accurately to within `±0.6` (`x+3` → `5` vs `4`, `x+7` → `9` vs `8`), causing off-by-1 surface errors.
4. **Mode-Collapse False Positive on Stage G (`G7` = `0.188`):** Direct text inspection caught that `chk14r_step350` emitted `"9 ."` on 5/5 inspected held-out `blick` items (`3/16` happened to equal `9`). **This is logged as a negative/caveat discovery (`NEON-UNI01-05`)**, and we register a mandatory **non-collapse entropy/diversity gate (`distinct_predictions >= 4` on `G7`)** so constant predictions can never qualify.
5. **Same-POS Polysemy Dilution (`Q04` `B` = `0.167`, down from `0.333` at Step 100):** Stage B lacked its own preservation halfspace during Stages C–G.

---

## 2. Registered Function-Preserving Modular Insertions (`Q16`)

Both modules are inserted directly into `chk14r_step350` **without resetting weights or discarding developmental capital**, with mathematically guaranteed **`0.000e+00` step-0 logit perturbation**:

### Module A — `PreNormScalarAttentionBridge` (`+2,072` params: `W_rq: 64×16`, `W_rk: 64×16`, `W_reg_bridge: 2×4`, `b_reg_bridge: 0`, `bridge_scale: 4`)
- Extracts two causal pre-norm scalar attention heads over the un-normed numerical token carrier `v_num_j` (exact scalar `val` for `"0".."63"` and `"zero".."twenty"`, `0` for non-numbers — zero RMSNorm squashing!):
  $$\alpha^{(h)}_{t,j} = \mathrm{softmax}_{j \le t}\!\left(\frac{(h_{1,t} W_{rq}^{(h)}) (h_{1,j} W_{rk}^{(h)})^\top}{\sqrt{8}}\right), \qquad s^{(h)}_t = \sum_{j \le t} \alpha^{(h)}_{t,j}\, v_{\text{num},j}$$
- Injects into `NativeNeuralALU` registers via zero-initialized `bridge_scale = 0`:
  $$\mathrm{regs}_t = 16 (h_{\text{comb},t} W_{\text{reg\_read}} + b_{\text{reg\_read}}) + \mathrm{bridge\_scale} \odot (s_t W_{\text{reg\_bridge}})$$
- **Exact insertion guarantee:** At `bridge_scale = 0`, `Δlogits = 0.000e+00` identically; `W_reg_bridge != 0` ensures strictly nonzero step-0 gradient on `bridge_scale` (asymmetric non-deadlocking initialization!).

### Module B — `PointerCopyGate` (`+2,114` params: `W_qc: 64×16`, `W_kc: 64×16`, `w_copy_g: 64`, `b_copy_g: 1`, `copy_scale: 1`)
- Causal single-head pointer attention over prompt/context tokens (`h_final_t` querying `h1_j`, `j <= t`):
  $$p^{\text{copy}}_{t,j} = \mathrm{softmax}_{j \le t}\!\left(\frac{(h_{\text{final},t} W_{qc}) (h_{1,j} W_{kc})^\top}{\sqrt{16}}\right), \qquad c_{t,v} = \sum_{j \le t : x_j = v} p^{\text{copy}}_{t,j}$$
- Additive zero-initialized residual to output logits:
  $$\mathrm{logits}_t = \mathrm{logits}^{\text{vocab}}_t + \mathrm{copy\_scale} \cdot \sigma(h_{\text{final},t} w_{\text{copy\_g}} + b_{\text{copy\_g}}) \cdot c_t$$
- **Exact insertion guarantee:** At `copy_scale = 0`, `Δlogits = 0.000e+00` identically; `σ(b_copy_g) > 0` ensures strictly nonzero step-0 gradient on `copy_scale` so unseen identifiers (`kiv`, `fep`, `glim`) and large numbers (`16..24`) can be copied directly from context!

---

## 3. Registered Hypotheses & Qualification Criteria

- **H2-1 (Exact Modular Insertion & Gradient Integrity, `Q16`):** Inserting Modules A + B into `chk14r_step350` yields `max |Δlogits| = 0.000e+00`, preserves `G0 = 1.000` and `G1 = 0.438` bit-for-bit at Step 350, and passes central finite-difference gradient verification `< 1e-6` across all **62 parameter tensors** (54 original + 8 modular).
- **H2-2 (Linear Range Extrapolation, `Q11`):** Within 100 supervised updates (`Steps 350 → 450`), `PreNormScalarAttentionBridge` lifts `G4` range extrapolation (`16..24 + 5..11`, unseen inputs!) from **`0.000` → `>= 0.50` Native ALU and `>= 0.25` exact free-running generation**, while matched ablation `CTRL-NO-BRIDGE` stays near `0.000`.
- **H2-3 (Unseen-Identifier Copying & Binding, `Q05`/`Q12`):** `PointerCopyGate` lifts `G6` unseen function names (`kiv`, `fep`) from **`0.000` → `>= 0.50` exact free-running generation** (eliminating `"wug"` fallback!) and lifts `G5` verbalized word-math from `0.000` → `>= 0.25`, while matched ablation `CTRL-NO-COPY` stays at `0.000` on `G6`.
- **H2-4 (Multi-Turn Memory, Polysemy & Non-Collapsed Stage G, `Q04`/`Q09`/`Q13`):** With 3-constraint `PreservingAdamW` (`[g_lang, g_poly, g_math]`), `G0` stays `>= 0.95`, `G1` rises from `0.438` → `>= 0.65`, `B` same-POS polysemy rises from `0.167` → `>= 0.50`, `G8` multi-turn exact match rises from `0.000` → `>= 0.30`, and `G7` unfamiliar `blick(a, b) = (a + 2b) mod 16` achieves **non-collapsed** generalization (`exact >= 0.25` AND `distinct_preds >= 4`).
- **H2-5 (Causal Verification):** Ablating `bridge_scale = 0` collapses `G4` extrapolation, ablating `copy_scale = 0` collapses `G6` unseen-identifier exact match back to `"wug"` fallback, and `CI_ALU`, `CI_WS`, `CI_TR` all remain strongly active.

---

## 4. Matched Controls for Checkpoint 2
All executed from the EXACT same parent `chk14r_step350` for matched updates (100 updates, identical batches & RNG):
1. **`UNI01-V0.1-CANONICAL`:** Both `PreNormScalarAttentionBridge` + `PointerCopyGate` inserted + active 25-step supervision.
2. **`CTRL-V0.1-NO-BRIDGE`:** Only `PointerCopyGate` inserted (`bridge_open = False`) — isolates causal contribution of pre-norm scalar attention to `G4` extrapolation!
3. **`CTRL-V0.1-NO-COPY`:** Only `PreNormScalarAttentionBridge` inserted (`copy_open = False`) — isolates causal contribution of pointer-copy to `G6` unseen identifiers (`kiv`, `fep`)!
4. **`CTRL-V0-CONTINUED`:** Original `NEON-UNI01 v0` (`99,429` params, neither module inserted) trained for the exact same 100 updates — tests Directive 06 §11 & §20 ("compare modular insertion against continued training!").
