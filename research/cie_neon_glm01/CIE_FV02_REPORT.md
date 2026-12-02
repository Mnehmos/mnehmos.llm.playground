# CIE-FV02 — Finite-Step Preservation, Plasticity and Neural Development

**Directive:** Universal Formal Verification Directive `CIE-FV02` (continuing `CIE-FV01`).  
**Lineage:** Independent Mathematical & Formal Verification Lineage `CIE-NEON-GLM01`.  
**Toolchain:** `Lean (version 4.32.1, x86_64-w64-windows-gnu, commit f054605aea4b840552cca2e725580bffd1e1b704, Release)` / `Lake version 5.0.0-src+f054605`.  
**Evidentiary Boundary:** All Lean 4 proofs (`CIE_NEON_GLM01.lean`, `CIE_NEON_GLM01_FiniteStep.lean`, and the consolidated `CIE_FV02` Lake library) were **actually kernel-executed** in Lean 4.32.1 with `0` errors, `0` warnings, `0` `sorry`, and `0` custom axioms. Executable correspondence tests (`cie_fv02_correspondence.py`) verify mathematical witnesses and synthetic cells ONLY — **no empirical neural training on GLM 5.4's `CCCRNet` was executed.**

---

## 1. Independent Kernel Verification & Statement-vs-Interpretation Audit

Both original historical files were preserved **byte-identical** and independently kernel-checked:

| Preserved Original File | SHA-256 | Exit Code | Warnings | `theorem` Decls | Audited `#print axioms` | `sorryAx` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `lean/CIE_NEON_GLM01.lean` | `CED2D6AB645D02707DE61AF087B23B969D1E6F75CF4C854F56729705CF06DA9F` | `0` | `0` | `149` | `39` (`38` thms + `Rat`) | `0` |
| `lean/CIE_NEON_GLM01_FiniteStep.lean` | `9437EC871533DC88058541F9C21E8D125840D0897139468F1511EAACA90E44FE` | `0` | `0` | `88` | `18` (`17` thms + `Rat`) | `0` |
| **Combined Historical Total** | *(both unchanged)* | **`0`** | **`0`** | **`237`** | **`57`** (`55` principal + `2` `Rat`) | **`0`** |

### Statement vs. Advertised Interpretation Audit
Every single theorem in both files is **formally valid in Lean's kernel**, yet independent auditing identified **five scope discrepancies** where the accompanying prose claimed more than the formal statement actually proved:

1. **Discrepancy 2.1 (`std_weight_decay_harms_incumbent` — Sign Error in Prose):** The Lean theorem proved `0 < g_old * θ0 → g_old * (-(α * θ0)) < 0`. For a loss function $L_{\text{old}}$, a negative first-order inner product $\langle g_{\text{old}}, \Delta\theta\rangle < 0$ is a **loss decrease** (weight decay *helps* $L_{\text{old}}$ when $g_{\text{old}}$ and $\theta_0$ are aligned, e.g., $L_{\text{old}}(\theta) = \frac{1}{2}\theta^2$!). Harm requires either $\langle g_{\text{old}}, \theta_0\rangle < 0$ (first order) or a nonzero stationary minimum $\theta^* \neq 0$ (second order).
2. **Discrepancy 2.2 (`total_update_safe_proj_optimal` — Missing Uniqueness):** Proved weak inequality `normSq (Δ - u) ≤ normSq (v - u)`, leaving strict optimality (`<`) and uniqueness (`v = Δ`) unproved.
3. **Discrepancy 2.3 (`anchor_centered_decay_lyapunov_trap` — Displacement $\neq$ Behavior):** Bounding parameter displacement $\|\theta_H - \theta_{\text{anc}}\| \le \delta_{\max}/\alpha$ does **not** imply discrete argmax preservation unless paired with a positive global margin $\gamma_{\min} > 2 L_{\text{read}} \varepsilon$.
4. **Discrepancy 2.4 (`reclaimed_slot_simultaneous_safety_and_plasticity` — Step-0 $\neq$ Multi-Step):** Proved step-0 output invariance and step-0 zero incoming gradient at $u_0 = 0$; did **not** prove preservation at step $t \ge 1$ once $u_1 \neq 0$.
5. **Discrepancy 2.5 (`recurrent_error_accumulation_bound` — Conditional Recurrence vs. Actual Neural Semantics):** Assumed the error recurrence `e (t+1) ≤ L_h * e t + ...` as a hypothesis rather than deriving it from an explicit neural cell or handling free-running autoregressive token feedback where a single token flip invalidates teacher-forced state comparisons.

---

## 2. Consolidated Reusable Lean 4 Library (`lean/cie_fv02/`)

Eliminating the parallel duplicated definitions between `CIE_NEON_GLM01.lean` and `CIE_NEON_GLM01_FiniteStep.lean`, we built a clean, modular, zero-dependency Lake library (`lake build CIE_FV02` $\to$ **9/9 jobs succeeded, exit code 0, 0 warnings, 0 `sorry`**):

- **`CIE_FV02.Foundations`** — Single unified `OrderedField K`, `OrderedField Rat` non-vacuity instance, finite sums/products/powers/geometric sums, vector/matrix algebra, **exact Cauchy-Schwarz** (`dot_sq_le_normSq_mul_normSq`), and **exact Parallelogram identity** (`parallelogram_identity`).
- **`CIE_FV02.AuditCorrections`** (Section 2):
  - `ce21_weight_decay_helps_when_grad_aligned_with_param`: formal counterexample showing `0 < g_old * θ0` strictly *decreases* $L_{\text{old}}$.
  - `weight_decay_first_order_harm_iff`: exact N&S $\langle g_{\text{old}}, -\alpha \theta_0\rangle > 0 \iff \langle g_{\text{old}}, \theta_0\rangle < 0$.
  - `weight_decay_second_order_harm_at_minimum`: strict second-order harm at any nonzero $\mu$-strongly convex minimum $\theta^* \neq 0$.
  - `total_update_safe_proj_strict_unique`: strong Pythagorean gap $\|\Delta - u\|^2 + \|v - \Delta\|^2 \le \|v - u\|^2$, strict inequality for $v \neq \Delta$, and exact uniqueness.
  - `ce23_bounded_displacement_not_behavioral_preservation`: for *any* $\varepsilon > 0$, margin $\gamma = \varepsilon/2$ flips under $|\Delta\theta| = \varepsilon$.
  - `ce24_asymmetric_slot_fails_at_step_one`: step-0 exact preservation ($L_{\text{old}}(u_0)=0$) yet strict degradation at step 1 ($L_{\text{old}}(u_1) > 0$) whenever $a_{\text{old}} \neq 0$.
- **`CIE_FV02.MultiConstraint`** (Section 3):
  - Formalizes $\mathcal{C} = \{\delta \in K^P : (\forall i \in \mathrm{Fin}\, m,\; \langle g_i, \delta\rangle \le -s_i) \land \|\delta\|^2 \le R^2\}$.
  - `feasibleC_midpoint`: convexity (midpoint closure) of $\mathcal{C}$ via parallelogram identity.
  - `multi_constraint_projection_unique`: strict uniqueness of any minimum-distortion projection onto $\mathcal{C}$.
  - `multi_constraint_kkt_sufficient`: exact KKT sufficiency certificate (stationarity + complementary slackness $\implies$ unique global optimum with Pythagorean gap).
  - `farkas_conic_infeasibility` & `ball_coupled_infeasibility`: dual infeasibility certificates proving $\mathcal{C} = \emptyset$ under conic conflict ($\sum \lambda_i g_i = 0, \sum \lambda_i s_i > 0$) OR ball-coupled conflict ($R^2 \|\sum \lambda_i g_i\|^2 < (\sum \lambda_i s_i)^2$).
  - `ce35a_conflicting_constraints_empty` & `ce35b_ball_infeasible_empty`: concrete empty-region witnesses.
  - `two_constraint_active_closed_form`: exact Cramer closed-form 2-constraint active projection ($D = \|g_1\|^2\|g_2\|^2 - \langle g_1, g_2\rangle^2 > 0$).
  - `new_task_descent_blocked_by_incumbent_cone`: whenever $-g_{\text{new}} = \sum \lambda_i g_i$ ($\lambda_i \ge 0, s_i \ge 0$), every $\delta \in \mathcal{C}$ has $\langle g_{\text{new}}, \delta\rangle \ge 0$, proving **mandatory abstention or structural reorganization**.
  - `complete_adamw_displacement_multi_safe`: full AdamW displacement accounting (momentum + $M_t^{-1}$ + anchor-centered decay).
- **`CIE_FV02.NonlinearPreservation`** (Section 4):
  - `deadband_boundary_feasible_iff`: exact N&S feasibility of deadband boundary policy inside $\|\delta\|^2 \le \epsilon_{\max}^2 \iff (\frac{L_K}{2})^2 \epsilon_{\max}^2 \le \|g_{\text{old}}\|^2$.
  - `pl_basin_deadband_feasibility` (**zero axioms**): closed-form sufficient step cap $((\frac{L_K}{2})^2 + 2\mu_K \frac{L_K}{2})\epsilon_{\max}^2 \le 2\mu_K B_{\text{inc}}$ under a $\mu_K$-PL incumbent basin.
  - `ce43_positive_curvature_impossibility`: at a $\mu$-strongly convex minimum $\theta^*$, **every** nonzero acquisition step $\delta \neq 0$ strictly increases $L_{\text{old}}$ (refuting exact zero-degradation learning under positive curvature!).
  - `simultaneous_nonlinear_improvement_and_preservation`: exact sufficient conditions guaranteeing $L_{\text{new}}(\theta+\delta) < L_{\text{new}}(\theta)$ AND $L_{\text{old}}(\theta+\delta) \le L_{\text{old}}(\theta_0) + B_{\text{inc}}$.
- **`CIE_FV02.RenewableFreedom`** (Section 5):
  - `reclaimed_pathway_zero_interference_iff`: exact N&S condition for all-step zero incumbent interference on a routed slot $\alpha_{\text{old}} \cdot \mathrm{act}_{\text{old}} \cdot W_{\text{out}} u$: holds for all $u \in S$ **iff** **(I1) Routing Isolation** ($\alpha_{\text{old}} = 0$) OR **(I2) Activation Nullspace Isolation** ($\mathrm{act}_{\text{old}} = 0$) OR **(I3) Output-Channel Nullspace Isolation** ($\forall u \in S, W_{\text{out}} u = 0$).
  - `reclaimed_pathway_meaningful_plasticity_iff`: exact N&S for nonzero new-task response ($\alpha_{\text{new}} \neq 0 \land \mathrm{act}_{\text{new}} \neq 0 \land \exists u \in S, W_{\text{new}} u \neq 0$).
  - `multi_wave_sustained_zero_drift_acquisition`: constructive multi-wave acquisition with identically zero prior-wave drift across all finite updates $t \in \mathbb{N}$.
  - `level1_level2_not_implies_level3`: formal separation of Preservation Levels 1–2 (step-0 functional + tangent) from Level 3 (finite-step $t \ge 1$).
- **`CIE_FV02.RecurrentSemantics`** (Section 6):
  - Explicit `RoutedRNNCell` structure ($h_{t+1} = A h_t + \sum_r \alpha_r U_r \phi_r(h_t, x_t) + \rho_t$) with numerical rounding error $\rho_t$.
  - `routed_cell_step_discrepancy_verified`: **proves** the $L_\infty$ state-discrepancy recurrence directly from explicit matrix row-$L_1$ norms, bounded activations, routing weights, parameter change $\Delta U_r$, and rounding error $\rho_{\text{err}}$.
  - `autoregressive_prefix_preservation`: **strong induction over generated prefix length $t < T$** proving that valid per-step output-margin certificates ($2(L_{\text{read}} e_t + \rho_{\text{read}}) < \gamma_t$) preserve BOTH state bounds AND every free-running argmax token identically.
  - `ce64_single_token_flip_invalidates_state_bound`: counterexample with identically zero teacher-forced discrepancy ($e_{\text{tf}} = 0$) where a single token flip at $t = 0$ causes arbitrarily large free-running state divergence $M > 0$ at $t = 1$.

---

## 3. Executable Experimental Correspondence for GLM 5.4 (`cie_fv02_correspondence.py`)

Executed [`cie_fv02_correspondence.py`](cie_fv02_correspondence.py) $\to$ [`cie_fv02_correspondence.json`](cie_fv02_correspondence.json) (all 5 test suites passed, `exit 0`):
- Exposes reusable drop-in utilities for GLM 5.4's `CCCRNet`: `solve_two_constraint_active_proj` (exact closed-form 2-constraint KKT/Farkas solver, residual `0.0`) and `check_ball_coupled_infeasibility` (fast pre-step abstention gate).
- Verifies every counterexample (`T2.1`–`T2.4`, `T3.1`, `T4.1`, `T5.1`, `T6.1`), including an 8-step free-running `RoutedRNNCell` rollout with rounding (`derived L_h_eff = 1.3596`, certified `e_bound = 0.0881`, `100%` token agreement, and single-token-flip divergence `10.0`).
- **Actionable GLM 5.4 Counterexample-Driven Experiments (`[PROSPECTIVE — NOT EXECUTED]`):**
  1. Test `solve_two_constraint_active_proj` on `CCCRNet` holding *both* conversational-prefix and value-retrieval incumbent anchor gradients simultaneously while acquiring a 7th task; log every `INFEASIBLE_FARKAS_CONFLICT` / `BALL_INFEASIBLE` event as a **mandatory abstention / slot-reclamation trigger**.
  2. Test `ce24` vs. `Theorem 5.1` on `CCCRNet`: compare asymmetric reclaimed slots WITHOUT I1/I2/I3 isolation (predict: step-0 exact retention, immediate step-1 incumbent drift!) against slots WITH routing isolation ($\alpha_{\text{old}} \approx 0$) or ReLU activation-nullspace isolation.
  3. Test `ce64` on `CCCRNet` free-running generation: monitor per-token base margin $\gamma_t$ along generated prefixes and verify that free-running exact failures concentrate strictly at steps where $2(L_{\text{read}} e_t + \rho_{\text{read}}) \ge \gamma_t$.

---

## 4. Answer to Central Research Question (Section 9)

> *Under what necessary and sufficient conditions can a finite persistent neural network acquire new computational competence while preserving previously acquired competence across repeated nonlinear optimizer interventions?*

CIE-FV02 establishes **both constructive possibility conditions and exact impossibility boundaries**:

1. **Impossibility Boundaries (When NO Optimizer Intervention Can Succeed):**
   - *Positive-Curvature Wall (`ce43`):* Exact zero-degradation ($B_{\text{inc}} = 0$) is **impossible** for any nonzero step at a strict positive-curvature incumbent minimum.
   - *Multi-Constraint Conflict Wall (`farkas_conic_infeasibility`, `ball_coupled_infeasibility`):* When incumbent constraints conflict conically or exceed the trust-region ball $R$, $\mathcal{C} = \emptyset$; **no** update exists.
   - *Incumbent-Cone Plasticity Wall (`new_task_descent_blocked_by_incumbent_cone`):* When $-g_{\text{new}}$ lies in the non-negative cone of active incumbent gradients, **every** feasible update has $\langle g_{\text{new}}, \delta\rangle \ge 0$; the system **must abstain or reorganize structure**.
   - *Step-1 Non-Isolated Reclaimed-Slot Failure (`ce24`, `level1_level2_not_implies_level3`):* Asymmetric zero-output initialization ($u_0 = 0$) guarantees only step-0 safety; without **(I1) routing**, **(I2) activation-nullspace**, or **(I3) output-channel** isolation, learning degrades incumbents at step 1.
   - *Autoregressive Margin Breach (`ce64`):* A single prefix token flip invalidates teacher-forced state bounds immediately.

2. **Joint Sufficient (and Locally Necessary) Constructive Conditions:**
   Sustained multi-intervention acquisition with guaranteed behavioral preservation is achievable when:
   - **(a) Structural Isolation or Positive Margin Budget:** Either new capacity enters via a reclaimed pathway satisfying **(I1 $\lor$ I2 $\lor$ I3)** on incumbents and **$(\alpha_{\text{new}} \neq 0 \land \mathrm{act}_{\text{new}} \neq 0 \land W_{\text{new}} u \neq 0)$** on the new task (allowing zero-drift finite-step learning), OR incumbents possess a strictly positive behavioral margin budget $B_{\text{inc}} > 0$ compatible with $\mu_K$-PL deadband feasibility (`pl_basin_deadband_feasibility`).
   - **(b) Complete-Displacement Multi-Constraint Projection:** Every optimizer step projects the **complete** AdamW displacement (momentum + $M_t^{-1}$ + anchor-centered decay) into $\mathcal{C}$ with KKT optimality (`multi_constraint_kkt_sufficient`), momentum synchronization, and automatic abstention/reorganization whenever dual certificates prove $\mathcal{C} = \emptyset$ or conic blockage.
   - **(c) Verified Recurrent & Autoregressive Prefix Margins:** Explicit cell parameter drift and rounding satisfy `routed_cell_step_discrepancy_verified` with $2(L_{\text{read}} e_t + \rho_{\text{read}}) < \gamma_t$ at every generated prefix position (`autoregressive_prefix_preservation`).

---

## 5. Unresolved Obligations & Open Mathematical Questions for Next NEON Phase

1. **Existence over Complete Fields ($\mathbb{R}$) vs. Ordered Fields ($\mathbb{Q}$):** `CIE_FV02.MultiConstraint` proves uniqueness, KKT sufficiency, Farkas/ball infeasibility, and exact constructive existence for $m \in \{1, 2\}$; proving existence of the projection onto arbitrary $m$-constraint $\mathcal{C}$ requires completeness of $\mathbb{R}$ (Cauchy completeness / Weierstrass compactness).
2. **Coupled Dynamic Routing & Normalization Semantics:** `routed_cell_step_discrepancy_verified` fixes shared routing weights $\alpha$ across `cell0`/`cell1`; next NEON phase should formalize **coupled routing perturbation** $\Delta\alpha(z_t) = \alpha(z_t') - \alpha(z_t)$ and **RMSNorm Jacobian Lipschitz bounds** on the sphere $\|h\|_2 = \sqrt{d_h}$.
3. **Stochastic Minibatch Anchor Concentration:** Formalizing high-probability preservation tubes when `g_old` is estimated from a finite anchor sample $\hat{\mathcal{D}}_{\text{anc}}$ rather than the full incumbent domain.
4. **Empirical Neural Qualification (GLM 5.4):** Integrating `PreservingAdamW` + 2-constraint active projection + I1/I2/I3 reclaimed slots into `research/cie_glm01/` and running sealed qualification (`M1`–`M9`) remains unexecuted.
