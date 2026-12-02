# CIE-NEON-GLM01.2 — Finite-Step, Optimizer-State-Aware Computational Preservation with Sustained Plasticity

**Research Lineage:** Independent Mathematical Lineage `CIE-NEON-GLM01` (Phase 2 extension; preserves `CIE_NEON_GLM01.lean` byte-identical).  
**Lean 4 Kernel Proof Module:** [`lean/CIE_NEON_GLM01_FiniteStep.lean`](lean/CIE_NEON_GLM01_FiniteStep.lean) (Lean 4.32.1 Core `Init` only; 17 new theorems + `instOrderedFieldRat`, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).  
**Verification Suite:** [`verify_finite_step.py`](verify_finite_step.py) $\to$ [`finite_step_verification.json`](finite_step_verification.json) (3,000 exact-rational `fractions.Fraction` tests + 5-arm minimal synthetic finite-step AdamW dynamical witness).  
**Evidentiary Discipline:** All formal proofs are Lean 4.32.1 kernel-checked and stress-tested over exact rationals plus a minimal 8D synthetic dynamical witness. **No empirical neural training on GLM 5.4's `CCCRNet` was executed**; Experiment `M9` and `PreservingAdamW` integration are strictly **`[PROSPECTIVE — NOT EXECUTED]`**.

---

## 1. Why First-Order Gradient Surgery Fails Over $H$ Finite AdamW Steps

In `CIE-NEON-GLM01` (Phase 1), we proved that Euclidean PCGrad fed into preconditioned AdamW violates first-order non-interference and derived one-step **Metric-PCGrad**. However, closing the gap between infinitesimal algebraic guarantees and actual multi-step neural development requires overcoming **five coupled dynamical failure modes** that break *even gradient-only Metric-PCGrad* over $H$ finite steps:

1. **Decoupled Weight-Decay Drift (Theorem P1):** Standard AdamW applies $-\eta_t \lambda_t \theta_t$ even when $g_t = m_t = 0$, shrinking incumbent weights exponentially as $(1-\eta\lambda)^H \theta_0$ and pulling $\theta_t$ **away** from the incumbent basin $\theta_{\text{anc}}$.
2. **Preconditioner-Varying Momentum Leakage & Windup (Theorem P2):** Even if momentum $m_{t-1}$ was $M_{t-1}^{-1}$-orthogonal to $g_{\text{old}}$ at step $t-1$, updating AdamW's second moment $v_{t-1} \to v_t$ shifts $M_{t-1}^{-1} \to M_t^{-1}$, reintroducing first-order harm $\langle g_{\text{old}}, -(M_t^{-1} - M_{t-1}^{-1}) m_{t-1} \rangle > 0$ even at $g_t = 0$. Moreover, projecting only the emitted step without synchronizing AdamW's stored buffer $m_t$ causes forbidden components to wind up as $(1 - \beta_1^H) g_{\text{forb}}$.
3. **Nonlinear Curvature Escape & Stationary-Point Blindness (Theorem P3):**
   - Even with *exact* first-order orthogonality $\langle \nabla L_{\text{old}}(\theta_t), \Delta\theta_t \rangle = 0$ at every step $t = 0, \dots, H-1$, curvature causes monotonic secular drift (on $L_{\text{old}}(\theta) = \frac{1}{2}\|\theta\|^2$: $\|\theta_H\|^2 = \|\theta_0\|^2 + H\epsilon^2$).
   - At a **converged incumbent checkpoint** $\theta_0$ where $\nabla L_{\text{old}}(\theta_0) \approx 0$, scalar-loss gradient projection is **identically blind** at step 1: without a trust-region step-norm cap $\frac{L_K}{2}\|\Delta\theta\|^2 \le B_{\text{inc}}$ (or nonzero Gauss-Newton/Fisher protection), a single step can jump straight outside the safe budget $B_{\text{inc}}$.
4. **Recurrent Error Amplification (Theorem P4):** Over a $T$-step recurrent rollout of `CCCRNet`, parameter drift $\|\Delta\theta\|$ compounds by $G_T(L_h) = \sum_{k=0}^{T-1} L_h^k$, exponentially shrinking safe displacement if $L_h > 1$ unless damped by mode routing purity $\varepsilon_{\text{route}}$ and contractive/RMSNorm dynamics.
5. **Dimensional Exhaustion & Routing-Leakage Plasticity Squeeze (Theorem P5):** Once incumbent constraints saturate $\ker(J_K)$, *no* optimizer-side preservation rule can produce first-order plasticity without **renewable developmental freedom** (reclaiming asymmetric zero-perturbation slots). Even with free slots, leaky routing ($\varepsilon_{\text{route}} > 0$) couples free-slot travel back into incumbent curvature and strictly caps reachable new-task competence.

---

## 2. Core Mathematical Theorems (Lean 4 Kernel-Checked in `CIE_NEON_GLM01_FiniteStep.lean`)

### P1 — Weight-Decay Drift vs. Anchor-Centered Lyapunov Trust-Region Trap
- **Counterexample P1 (`std_weight_decay_zero_grad_drift`, `std_weight_decay_harms_incumbent`):** Under standard decoupled AdamW decay with $g_t = m_t = 0$ and $\alpha = \eta\lambda \in (0, 1)$, $\theta_H = (1-\alpha)^H \theta_0 \neq \theta_0$, injecting strictly negative/nonzero first-order drift $-\alpha\langle g_{\text{old}}, \theta_0\rangle$ whenever $\langle g_{\text{old}}, \theta_0\rangle \neq 0$.
- **Theorem P1 (`anchor_centered_decay_exact_invariance`, `anchor_centered_decay_lyapunov_trap`):** Replacing $-\eta\lambda\theta_t$ with **Anchor-Centered Weight Decay** $-\eta\lambda(\theta_t - \theta_{\text{anc}})$ (with $\theta_{\text{anc}} = \theta_0$ on incumbent parameters and small $\lambda_{\text{free}} \ll \lambda_{\text{inc}}$ on reclaimed free slots):
  1. Guarantees **exact zero drift** when $\delta_t^{\text{opt}} = 0$: $\theta_{t+1} = \theta_{\text{anc}}$ identically.
  2. For any bounded optimizer step norms $\|\delta_t^{\text{opt}}\| \le \delta_{\max}$ and $0 < \alpha \le 1$, traps parameter displacement inside an **infinite-horizon Lyapunov trust-region ball** for ALL $H \in \mathbb{N}$:
     $$\|\theta_H - \theta_{\text{anc}}\| \le \delta_{\max} \sum_{k=0}^{H-1} (1-\alpha)^k = \frac{\delta_{\max}}{\alpha}\big(1 - (1-\alpha)^H\big) \le \frac{\delta_{\max}}{\alpha}.$$

### P2 — Preconditioner-Drift Leakage, Total-Update-Space Surgery & Momentum Sync
- **Counterexample P2 (`ce_p2_preconditioner_drift_momentum_leakage`):** With $m = (1,1)^\top$, $g_{\text{old}} = (1,-1)^\top$, $M_0^{-1} = I_2 \to M_1^{-1} = \operatorname{diag}(1,2)$, we have $\langle g_{\text{old}}, M_0^{-1} m\rangle = 0$ yet $\langle g_{\text{old}}, -M_1^{-1} m\rangle = +1 > 0$ even at $g_t = 0$.
- **Theorem P2a (`total_update_safe_proj_optimal`):** Form the **complete** candidate AdamW displacement *after* momentum accumulation, $M_t^{-1}$ preconditioning, and anchor-centered weight decay:
  $$u_t^{\text{cand}} := -\eta_t \left( M_t^{-1} \hat{m}_t^{\text{cand}} + \lambda_{\text{vec}} \odot (\theta_t - \theta_{\text{anc}}) \right),$$
  and project $u_t^{\text{cand}}$ directly in **update space** onto the curvature-slacked half-space $\{\Delta : \langle g_{\text{old}}, \Delta \rangle \le -s_t\}$:
  $$\Delta\theta_t^{\text{safe}} := u_t^{\text{cand}} - \frac{\max\!\big(0,\, \langle g_{\text{old}}, u_t^{\text{cand}} \rangle + s_t\big)}{\|g_{\text{old}}\|_2^2}\, g_{\text{old}}.$$
  Then for **arbitrary** $(\beta_1, \beta_2, M_t, \lambda_t, m_{t-1})$: (i) $\langle g_{\text{old}}, \Delta\theta_t^{\text{safe}} \rangle \le -s_t$ with zero optimizer-state leakage, and (ii) $\Delta\theta_t^{\text{safe}}$ uniquely minimizes squared distortion $\|\Delta - u_t^{\text{cand}}\|_2^2$ over all safe steps.
- **Theorem P2b (`momentum_windup_exact`):** Without synchronizing AdamW's stored momentum buffer $m_t$, a blocked forbidden component $g_{\text{forb}}$ winds up as $m_H = (1 - \beta_1^H) g_{\text{forb}}$. Writing back the synchronized momentum
  $$m_t \leftarrow (1 - \beta_1^t)\, M_t \left(-\frac{1}{\eta_t} \Delta\theta_t^{\text{safe}} - \lambda_{\text{vec}} \odot (\theta_t - \theta_{\text{anc}})\right)$$
  eliminates forbidden-direction momentum windup identically.

### P3 — Nonlinear Curvature Escape, Deadband Curvature Barrier & Stationary-Point Cap
- **Counterexample P3 (`ce_p3_exact_tangent_curvature_escape`):** On $L_{\text{old}}(\theta) = \frac{1}{2}\|\theta\|_2^2$, taking $H$ consecutive steps of squared norm $\epsilon^2$ strictly orthogonal to $\nabla L_{\text{old}}(\theta_t) = \theta_t$ produces exact monotonic escape $\|\theta_H\|_2^2 = \|\theta_0\|_2^2 + H \epsilon^2$.
- **Theorem P3a (`multistep_curvature_drift_bound`):** For any $L_K$-smooth incumbent loss with per-step first-order safety $\langle g_{\text{old}}(\theta_t), \Delta\theta_t \rangle \le 0$, $L_{\text{old}}(\theta_H) - L_{\text{old}}(\theta_0) \le \frac{L_K}{2} \sum_{t=0}^{H-1} \|\Delta\theta_t\|_2^2$.
- **Theorem P3b (`deadband_curvature_barrier_invariant` — Zero-Axiom Lean Proof):** Given allowable incumbent loss budget $B_{\text{inc}} \ge \frac{L_K}{2} \epsilon_{\max}^2$ and step-norm cap $\|\Delta\theta_t\|_2 \le \epsilon_{\max}$, the **Deadband Curvature Barrier** enforces:
  $$s_t = \begin{cases} 0 & \text{if } L_{\text{old}}(\theta_t) \le L_{\text{old}}(\theta_0) + B_{\text{inc}} - \frac{L_K}{2}\epsilon_{\max}^2, \\[4pt] \frac{L_K}{2}\epsilon_{\max}^2 & \text{otherwise.} \end{cases}$$
  By induction on $t \in \mathbb{N}$, **$L_{\text{old}}(\theta_t) \le L_{\text{old}}(\theta_0) + B_{\text{inc}}$ for ALL $t = 0, 1, 2, \dots, \infty$** (zero secular drift!).
- **Theorem P3c (`stationary_point_blindness_and_tr_cap`, `restoring_step_feasibility_iff`):**
  1. At a converged stationary incumbent ($g_{\text{old}}(\theta_0) = 0$), scalar-loss projection is blind; step-1 safety requires the trust-region cap $\frac{L_K}{2}\|u^{\text{cand}}\|_2^2 \le B_{\text{inc}}$ (e.g., $\epsilon_{\max} = \sqrt{B_{\text{inc}} / L_K}$).
  2. At the deadband boundary, achieving restoring slack $s_t = \frac{L_K}{2}\epsilon_{\max}^2$ within step norm $\epsilon_{\max}$ is feasible **if and only if** $s_t^2 \le \epsilon_{\max}^2 \|g_{\text{old}}(\theta_t)\|_2^2$ (i.e., $\|g_{\text{old}}(\theta_t)\|_2 \ge \frac{L_K}{2} \epsilon_{\max}$). Under a local $\mu_K$-PL incumbent basin ($\frac{1}{2}\|g_{\text{old}}\|_2^2 \ge \mu_K (L_{\text{old}} - L_{\text{old},0})$), feasibility at the boundary $L_{\text{old}} - L_{\text{old},0} \ge B_{\text{inc}} - \frac{L_K}{2}\epsilon_{\max}^2$ holds automatically whenever $\epsilon_{\max} \le \sqrt{\frac{2 \mu_K B_{\text{inc}}}{\frac{1}{4} L_K^2 + \mu_K L_K}}$.

### P4 — Recurrent Parameter-to-State Accumulation & Unified Global Margin Certificate
- **Theorem P4a (`recurrent_error_accumulation_bound`, `recurrent_contractive_uniform_horizon_bound`):** Under per-step state Lipschitz $L_h \ge 0$, mode routing leakage $\varepsilon_{\text{route}}$, and parameter sensitivity $L_\theta$, after $T$ recurrent ticks:
  $$\|h_T(\theta_H) - h_T(\theta_0)\| \le (\varepsilon_{\text{route}} L_\theta \|\Delta\theta\|) \cdot \sum_{k=0}^{T-1} L_h^k,$$
  which is **uniformly bounded for all sequence lengths $T \in \mathbb{N}$** by $\frac{\varepsilon_{\text{route}} L_\theta \|\Delta\theta\|}{1 - L_h}$ in the contractive regime $0 \le L_h < 1$.
- **Theorem P4b (`unified_finite_step_recurrent_preservation`):** Combining Anchor-Centered Decay ($\|\Delta\theta\| \le \delta_{\max}/\alpha$), Routing Purity ($\varepsilon_{\text{route}}$), Recurrent Amplification ($G_T$), Readout Lipschitz ($L_{\text{read}}$), and Global Incumbent Margin ($\gamma_{\min}$):
  $$2\, L_{\text{read}} \cdot \varepsilon_{\text{route}} \cdot L_\theta \cdot \frac{\delta_{\max}}{\alpha} \cdot G_T < \gamma_{\min} \implies \tilde{\ell}_{\text{other}} < \tilde{\ell}_{\text{true}}$$
  provably across **every** incumbent trajectory (including unvisited rare/nuisance trajectories!).

### P5 — Mathematical Limitations & Exact Necessity/Sufficiency of Renewable Freedom
- **Theorem P5a (`dimensional_exhaustion_zero_plasticity`):** When incumbent constraints saturate capacity so $P_{\mathcal{N}} g_{\text{new}} = 0$, **every** tangent-safe update $\delta \in \operatorname{im}(P_{\mathcal{N}})$ achieves **identically zero** first-order progress on the new task ($\langle g_{\text{new}}, \delta \rangle = 0$).
- **Theorem P5b (`reclaimed_slot_simultaneous_safety_and_plasticity`):** Reclaiming an asymmetric slot $(u = 0, v \neq 0)$ via Theorem 7.2–7.3 yields **identically zero** incumbent gradient w.r.t. $v$ ($\nabla_v L_{\text{old}} = 0$), zero step-0 incumbent perturbation, and **strictly negative** first-order new-task loss change $-\eta \|g_{\text{new}, u}\|_2^2 < 0$.

### Fundamental Limitations of `PreservingAdamW` (Explicit Characterization)
Even with all mechanisms P1–P5 active, finite-step preservation faces **five sharp mathematical walls**:
1. **Curvature Estimation Wall:** If true local smoothness $L_K$ exceeds the estimated $\hat{L}_K$ by $>2\times$, step-1 or boundary steps can briefly overshoot $B_{\text{inc}}$; requires online Lipschitz/secant estimation $\hat{L}_K \leftarrow \max\!\big(\hat{L}_K,\, \frac{2(L_{\text{old}}(\theta_{t+1}) - L_{\text{old}}(\theta_t) - \langle g_{\text{old}}, \Delta\theta_t \rangle)}{\|\Delta\theta_t\|_2^2}\big)$ with step rollback on overshoot!
2. **Flat-Basin Restoring-Feasibility Wall:** If the incumbent loss has a wide flat plateau where $L_{\text{old}} - L_{\text{old},0} \approx B_{\text{inc}}$ yet $\|g_{\text{old}}\|_2 < \frac{L_K}{2}\epsilon_{\max}$, Theorem P3c's restoring step cannot fit inside $\epsilon_{\max}$ — forcing step-size shrinkage $\epsilon_{\max} \leftarrow \min(\epsilon_{\max}, \frac{2\|g_{\text{old}}\|_2}{L_K})$.
3. **Stochastic Minibatch Gradient Noise Wall:** Using a noisy minibatch estimate $\hat{g}_{\text{old}}$ instead of exact $g_{\text{old}}$ introduces variance leakage $\propto \eta \|\hat{g}_{\text{old}} - g_{\text{old}}\|$; incumbent anchor gradients must be computed on a **fixed, low-variance stratified anchor panel** $\mathcal{D}_{\text{anc}}$ (which also serves as the exact deadband monitor $L_{\text{old}}(\theta_t)$).
4. **Expansive-Recurrence Wall ($L_h > 1$):** If `CCCRNet` operates in an expansive regime ($L_h > 1$), $G_T(L_h) = O(L_h^T)$ exponentially squeezes allowable $\delta_{\max}/\alpha$ on long dialogues; spectral/RMSNorm stabilization keeping $L_h \le 1$ is structurally necessary.
5. **Routing-Leakage Plasticity Squeeze:** As verified in `verify_finite_step.py`, raising routing leakage from $\varepsilon_{\text{route}} = 0.01 \to 0.08$ preserves safety (`max_L_old_drift = 0.0091 <= 0.02`) yet caps free-subspace convergence (`free_L_new = 0.643` vs `0.00016` at $\varepsilon_{\text{route}} = 0.01$). Sharp routing ($\tau \to 0$) and column-space orthogonality ($U_r^\top U_s = 0$) are therefore **prerequisites** for high-plasticity preservation.

---

## 3. Verification Results (Executed Mathematical & Synthetic Dynamical Witness)

From [`finite_step_verification.json`](finite_step_verification.json) (Python 3 + `fractions.Fraction` + NumPy, CPU):
- **Exact-Rational Suite:** **3,000 / 3,000 passed** (`600` each for P1, P2, P3, P4, P5; zero floating-point rounding).
- **Minimal 8D Curved Nonlinear Finite-Step AdamW Witness ($H = 180$ steps, $B_{\text{inc}} = 0.02$, $L_{\text{new},0} = 5.785$):**

| Arm | Sharp Routing ($\varepsilon = 0.01$): Max $L_{\text{old}}$ Drift | Sharp Routing: Free-Subspace $L_{\text{new}}$ | Leaky Routing ($\varepsilon = 0.08$): Max $L_{\text{old}}$ Drift | Leaky Routing: Free-Subspace $L_{\text{new}}$ |
| --- | ---: | ---: | ---: | ---: |
| `std_adamw` | `21.573769` (destroyed) | `0.007703` | `22.747314` (destroyed) | `0.007703` |
| `euc_pcgrad_adamw` | `9.518643` (destroyed) | `0.007958` | `6.618145` (destroyed) | `0.011905` |
| `metric_pcgrad_only_adamw` | `9.986026` (destroyed) | `0.007937` | `9.608559` (destroyed) | `0.010315` |
| `preserving_adamw_no_tr` (no P3c cap) | `0.026276` (**violates `0.02`!**) | `0.000013` | `0.058478` (**violates `0.02`!**) | `0.545296` |
| **`preserving_adamw_full` (P1–P3c)** | **`0.002540`** ($\le 0.02$ ✅) | **`0.000157`** (99.996% drop) | **`0.009111`** ($\le 0.02$ ✅) | **`0.643436`** (P5a squeeze) |

*(Reminder: this is a minimal 8D synthetic dynamical witness verifying the mathematical separation between arms, NOT an empirical neural training result on `CCCRNet`.)*

---

## 4. Drop-In Specification for GLM 5.4: `PreservingAdamW` & Prospective Experiment `M9` `[PROSPECTIVE — NOT EXECUTED]`

### 4.1 Minimal Implementable PyTorch Wrapper (`PreservingAdamW`)
For `research/cie_glm01/src/train_utils.py`, wrap AdamW on a persistent checkpoint $\theta_{\text{anc}}$ (`chk02_canonical_ccsr.pt`) with:
1. **Anchor snapshot:** Store frozen $\theta_{\text{anc}}$ (`4P` bytes FP32; for $P \approx 85\text{k}$ in `EquivariantCCCRNet`: $340\text{ KB}$, strictly accounted in `ResourceLedger.optimizer_bytes`!) and stratified incumbent anchor batch $\mathcal{D}_{\text{anc}}$ (drawn ONLY from `train` + `dev_diag`, never `val_select`/`sealed_qual`).
2. **Per-step algorithm (exact P1 + P2 + P3b + P3c):**
   - Compute $g_{\text{new}} = \nabla L_{\text{new}}(\theta_t)$ on new-task minibatch, and $(L_{\text{old}}(\theta_t), g_{\text{old}})$ on $\mathcal{D}_{\text{anc}}$.
   - Compute candidate AdamW moments $(m^{\text{cand}}, v^{\text{cand}})$, diagonal preconditioner $M_t = \sqrt{\hat{v}^{\text{cand}}} + \epsilon$, and **anchor-centered candidate displacement** $u^{\text{cand}} = -\eta_t (M_t^{-1} \hat{m}^{\text{cand}} + \lambda_{\text{vec}} \odot (\theta_t - \theta_{\text{anc}}))$ with $\lambda_{\text{inc}} \ge 10^{-2}$ on incumbent params and $\lambda_{\text{free}} = 10^{-4}$ on reclaimed asymmetric slots.
   - Clip $\|u^{\text{cand}}\|_2 \le \epsilon_{\max} = \sqrt{B_{\text{inc}} / \hat{L}_K}$ (Theorem P3c stationary-point guard).
   - Compute Deadband Curvature Barrier slack $s_t = 0$ if $L_{\text{old}}(\theta_t) - L_{\text{old}}(\theta_0) \le B_{\text{inc}} - \frac{\hat{L}_K}{2}\epsilon_{\max}^2$ else $\frac{\hat{L}_K}{2}\epsilon_{\max}^2$ (Theorem P3b).
   - Apply Total-Update-Space Surgery: $\Delta\theta^{\text{safe}} = u^{\text{cand}} - \frac{\max(0, \langle g_{\text{old}}, u^{\text{cand}}\rangle + s_t)}{\|g_{\text{old}}\|_2^2} g_{\text{old}}$ (Theorem P2a), re-clip to $\epsilon_{\max}$, commit $\theta_{t+1} = \theta_t + \Delta\theta^{\text{safe}}$, and **synchronize momentum** $m_t \leftarrow (1-\beta_1^t) M_t (-\frac{1}{\eta_t}\Delta\theta^{\text{safe}} - \lambda_{\text{vec}}\odot(\theta_t - \theta_{\text{anc}}))$ (Theorem P2b).
   - Online secant smoothness update: every $K_{\text{sec}} = 5$ steps (or on overshoot), update $\hat{L}_K$ from observed quadratic residual; if $L_{\text{old}}(\theta_{t+1}) > L_{\text{old}}(\theta_0) + B_{\text{inc}}$, halve $\epsilon_{\max}$ and rollback that single step (charging `failed_acquisition_updates += 1`).

### 4.2 Prospective Experiment `M9` — Cumulative 7th-Task Acquisition Under Finite-Step Preservation `[PROSPECTIVE — NOT EXECUTED]`
- **Starting State:** Converged `EquivariantCCCRNet` checkpoint on the 5 conversational + 1 math families (`<= 100,000` params), with $k_{\text{free}} = 4$ mode columns reclaimed per mode via Theorem 7.2–7.3 (`u = 0, ||v|| = 1`, isolated moments).
- **Task:** Acquire a genuinely new 7th task family (e.g., 2-hop relational transfer or unseen modular parity rule) over $H = 300$ updates at **strictly fixed parameter count**.
- **Six Matched Arms (identical seed, data, parameter count, and total FLOP/update accounting):**
  1. `M9_std_adamw` (unprotected AdamW)
  2. `M9_euc_pcgrad` (Euclidean PCGrad + AdamW)
  3. `M9_metric_pcgrad_only` (gradient-only Metric-PCGrad + standard AdamW)
  4. `M9_preserving_no_reclaim` (`PreservingAdamW` on saturated weights without reclaimed slots — tests Theorem P5a dimensional exhaustion!)
  5. `M9_preserving_leaky` (`PreservingAdamW` + reclaimed slots at high routing temp $\tau = 1.5$ — tests Theorem P5a routing-leakage plasticity squeeze!)
  6. `M9_preserving_full` (`PreservingAdamW` + reclaimed slots + sharp routing $\tau = 0.45$ + block-Gram $\mathcal{L}_{\text{col-orth}}$)
- **Falsifiable Pre-Registered Predictions:**
  - `M9_preserving_full` retains $\ge 98\%$ incumbent `sealed_qual` exact accuracy (including rare/adversarial slices) while achieving strong 7th-task acquisition;
  - `M9_metric_pcgrad_only` exhibits measurable incumbent drift over $H = 300$ steps (due to standard weight decay, preconditioner drift, and curvature escape);
  - `M9_preserving_no_reclaim` retains incumbent competence yet underperforms `M9_preserving_full` on 7th-task acquisition (confirming Theorem P5a);
  - `M9_preserving_leaky` retains incumbent competence yet underperforms `M9_preserving_full` on 7th-task acquisition (confirming the routing-leakage plasticity squeeze).
- **Resource Accounting:** Extra memory $= 4P$ bytes (anchor copy $\theta_{\text{anc}}$); extra compute per step $= 1$ anchor forward/backward pass on $\mathcal{D}_{\text{anc}}$ ($+1.0\times$ batch compute, strictly billed against a $2\times$-step plain AdamW control in `ResourceLedger`).
