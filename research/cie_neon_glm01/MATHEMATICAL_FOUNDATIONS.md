# CIE-NEON-GLM01 — Mathematical Foundations of Context-Conditioned Computational Organization

**Research Lineage:** Independent Mathematical Lineage `CIE-NEON-GLM01` (counterpart to GLM 5.4's experimental lineage `CIE-GLM01`).  
**Foundational Ancestors:** Agent L (prefix/value interference & L11–49 probes), Constructed Neural Processor (CNP), NRI (`docs/08, 12, 15`), G05 (`S08, S12–S15`), CDC (`B12, C12`), NEON (`C01.V1, C03.V1, C04.V1, C05.V1, B04.1`), and CIE (`V01.12`).  
**Evidentiary Discipline:** All mathematical proofs and constructed algebraic counterexamples/witnesses are verified symbolically and numerically in [`verify_theorems.py`](verify_theorems.py) (exact results recorded in [`theorem_verification.json`](theorem_verification.json)). **No empirical neural training experiments on `CCCRNet` or `CanonicalCCCRNet` were executed in this document; all translated GLM 5.4 experiments (`M1`–`M8`) are strictly `[PROSPECTIVE — NOT EXECUTED]`.**

---

## 0. Unified Formalism & The Five-Level Epistemic-Computational Hierarchy

### 0.1 Persistent Context-Conditioned Neural Dynamical System (PCCNDS)

Let a finite persistent neural network be parameterized by $\theta \in \Theta \subseteq \mathbb{R}^P$ ($P \le P_{\max}$, e.g. $P_{\max} = 10^5$ in `CCCRNet`). Over a discrete token/observation alphabet $\mathcal{X}$ with embedding map $E: \mathcal{X} \to \mathbb{R}^{d_e}$, the network maintains a composite internal state
$$s_t = (h_t, W_t, z_t) \in \mathcal{S}_{\text{int}} := \mathbb{R}^{d_h} \times \mathcal{W} \times \mathbb{R}^{d_z},$$
where $h_t \in \mathbb{R}^{d_h}$ is the fast residual state, $W_t = (K_t, V_t, u_t) \in \mathbb{R}^{M \times d_k} \times \mathbb{R}^{M \times d_v} \times [0,1]^M$ is an optional differentiable key-value workspace (with $\mathcal{W} = \{0\}$ in monolithic architectures), and $z_t \in \mathbb{R}^{d_z}$ is the internally inferred context state. Evolution and native readout obey:
$$h_{t+1} = \Phi_\theta(h_t, W_t, x_t, z_t), \qquad W_{t+1} = \Omega_\theta(h_t, W_t, x_t, z_t), \qquad z_{t+1} = \Psi_\theta(h_{t+1}, z_t), \qquad \ell_t = R_\theta(h_{t+1}, W_t, z_{t+1}) \in \mathbb{R}^{|\mathcal{Y}|}.$$

In GLM 5.4's `CCCRNet` (`research/cie_glm01/src/model.py`), the canonical residual-specialization transition is:
$$\Delta_r(u_t) = M_r \odot \big(U_r \tanh(V_r u_t + b_{V,r}) + b_{U,r}\big), \qquad u_t = [h_t;\, x_t;\, m_t] \in \mathbb{R}^{d_h + d_e + d_v},$$
$$h_{t+1} = \mathcal{N}\!\left(h_t + g_t \odot \sum_{r=1}^R \alpha_r(z_t)\, \Delta_r(u_t)\right), \qquad \alpha(z_t) = \operatorname{softmax}\!\left(\frac{W_{\text{route}} z_t + b_{\text{route}}}{\tau}\right) \in \Delta^{R-1},$$
with native output vector $o_t = g_{\text{mem},t}\, m_t + (1 - g_{\text{mem},t})\, W_{\text{out}}[h_{t+1}; z_{t+1}]$ and tied cosine-scaled logits $\ell_t = s_{\text{logit}} E_{\text{out}} \frac{o_t}{\|o_t\|_2} + b_{\text{out}}$.

A **target computational distinction** is a map $q: \mathcal{X}^* \to \mathcal{Y}$ evaluated at a designated decision step $t^* = t_0 + L$, where $t_0 = T_{\text{prompt}}$ is the end of the input prompt and $L \ge 0$ is the length of the generated syntactic prefix $p_1, \dots, p_L$ preceding the answer value.

### 0.2 The Five-Level Hierarchy (Strict Containment & Non-Implication)

We separate five mathematically distinct levels of competence for a network $\theta$ on a distinction $q$ and task stream $\mathcal{T} = (T_1, T_2, \dots)$:

| Level | Name | Formal Definition | Necessary vs. Sufficient Relation |
| --- | --- | --- | --- |
| **L1** | **Information Presence** | At encoding time $t_0$, $\exists$ measurable decoder $D: \mathcal{S}_{\text{int}} \to \mathcal{Y}$ such that $\mathbb{P}[D(s_{t_0}(X)) = q(X)] \ge 1 - \varepsilon$ (exact finite domain: $q(x) \neq q(x') \implies s_{t_0}(x) \neq s_{t_0}(x')$, the G05 S08 fiber condition). | Necessary for L2–L3; **not sufficient** for L2. |
| **L2** | **Computational Accessibility** | Along the *native* trajectory $t_0 \to t^*$, counterfactual variation in $q$ survives prefix transport into $s_{t^*}$ **and** has strictly positive projection onto the native downstream consumer's active sensitivity cone $C_{t^*} = \frac{\partial \ell_{t^*}}{\partial s_{t^*}}$. | Implies L1 (by data-processing inequality); **not sufficient** for L3 (nuisance/sign obstruction). |
| **L3** | **Native Causal Utilization** | Intervening on the $q$-encoding state component at $t_0$ or $t^*$ (counterfactual entity swap or donor state patching) flips the *free-running* native argmax $\arg\max_y \ell_{t^*, y}$ to track $q$ with positive margin $\gamma > 0$, without probes or teacher forcing. | Implies L2 and L1 on the tested support; **not sufficient** for L4 (domain/codomain mismatch). |
| **L4** | **Compositional Closure** | Independently acquired native primitives $\mathcal{F} = \{f_1, \dots, f_m\}$ in $\theta$ combine via internal context dynamics $z_\tau$ to execute previously unfamiliar procedures ($f \circ f$, $g \circ f$, iteration $f^{(k)}$, conditional branching) with zero retraining and zero external host control flow. | Requires L3 on each primitive plus canonical carrier endomorphism; **not sufficient** for L5 (economic/dilution drag). |
| **L5** | **Developmental Improvement** | Acquiring/reorganizing structure into $\theta_n \to \theta_{n+1}$ (or updating developmental operator $\mathcal{D}_k \to \mathcal{D}_{k+1}$) strictly lowers **total certified lifecycle expenditure** (observations + updates + diagnostics + verification + rollbacks) on prospectively held tasks while preserving incumbent invariants $K(\theta)$ under an independently locked verifier. | Strictly stronger than L1–L4; requires soundness non-erosion + positive held-out marginal savings + break-even amortization. |

**Theorem 0.1 (Strict Separation of Levels L1–L5).** *In finite PCCNDS models, every reverse implication $\text{L1} \not\Rightarrow \text{L2}$, $\text{L2} \not\Rightarrow \text{L3}$, $\text{L3} \not\Rightarrow \text{L4}$, and $\text{L4} \not\Rightarrow \text{L5}$ fails by explicit finite counterexample.*

*Proof sketch (witnesses detailed in Sections 1, 4, 5, and 8):*
- $\text{L1} \not\Rightarrow \text{L2}$: Orthogonal value subspace contracted by LayerNorm prefix flooding (Lemma 1.2) or lying in $\ker(C_{t^*})$ (Obstruction O2, Section 1).
- $\text{L2} \not\Rightarrow \text{L3}$: Nonzero consumer projection dominated by opposite-sign bias or distractor entity binding (Obstruction O3, Section 1; empirically mirrored by G05 S12/S15 sign-folded models).
- $\text{L3} \not\Rightarrow \text{L4}$: Token-to-logit single-step realization with incompatible input/output carriers ($\mathcal{V}_{\text{in}} \neq \mathcal{V}_{\text{out}}$, Counterexample 4.1).
- $\text{L4} \not\Rightarrow \text{L5}$: Exact compositional closure whose memory/search/verification overhead exceeds task savings (Theorem 5.2 dilution ceiling and Theorem 8.1 break-even violation). $\square$

---

## 1. Problem 1 — Computational Accessibility

### 1.1 Definitions and Assumptions

Fix a persistent network $\theta$ and a counterfactual pair $(x, x')$ sharing identical prompt template, syntactic prefix $p_1, \dots, p_L$, and non-target entities, while differing in the queried target value $q(x) = y \neq y' = q(x')$. Define:
- **Initial state displacement:** $\delta_0 := s_{t_0}(x) - s_{t_0}(x') \in \mathbb{R}^{D_s}$ (where $D_s = d_h + M(d_k+d_v+1) + d_z$).
- **Prefix transport operator** (exact in piecewise-linear regions; locally along the segment $s(x') + \lambda \delta_0$, $\lambda \in [0,1]$, via the Fundamental Theorem of Calculus):
  $$\bar{T}_{t_0 \to t^*} := \int_0^1 \frac{\partial s_{t^*}}{\partial s_{t_0}}\Big|_{s_{t_0}(x') + \lambda \delta_0} d\lambda = \prod_{k=0}^{L-1} J_{\text{step}}(t_0 + k) \quad (\text{locally linearized}).$$
- **Native consumer sensitivity (readout Jacobian):**
  $$\bar{C}_{t^*} := \int_0^1 \frac{\partial \ell_{t^*}}{\partial s_{t^*}}\Big|_{s_{t^*}(x') + \lambda \delta_{t^*}} d\lambda \in \mathbb{R}^{|\mathcal{Y}| \times D_s}, \qquad \delta_{t^*} := s_{t^*}(x) - s_{t^*}(x') = \bar{T}_{t_0 \to t^*} \delta_0.$$
- **Contrast vector:** $e_{y, y'} := e_y - e_{y'} \in \mathbb{R}^{|\mathcal{Y}|}$.
- **Accessibility Gramian:** $A_{t_0 \to t^*} := (\bar{C}_{t^*} \bar{T}_{t_0 \to t^*})^\top (\bar{C}_{t^*} \bar{T}_{t_0 \to t^*}) \succeq 0$.

### 1.2 Necessary and Sufficient Conditions

**Theorem 1.1 (Exact Path-Integrated Accessibility & Three-Factor Obstruction Decomposition).**  
*Assume $s_{t^*}$ and $\ell_{t^*}$ are piecewise continuously differentiable (satisfied by `CCCRNet` with `tanh`, `sigmoid`, `softmax`, `LayerNorm`/`RMSNorm`, and `ReLU` networks).*
1. *The exact counterfactual logit-contrast shift between $x$ and $x'$ is:*
   $$\Delta \mu_{y, y'}(x, x') := \big(\ell_{t^*, y}(x) - \ell_{t^*, y'}(x)\big) - \big(\ell_{t^*, y}(x') - \ell_{t^*, y'}(x')\big) = e_{y, y'}^\top \bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0.$$
2. *Necessary and Sufficient Condition for Native Computational Accessibility (L2) with contrast sensitivity $\gamma > 0$:*
   $$\Delta \mu_{y, y'}(x, x') \ge \gamma \iff e_{y, y'}^\top \bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0 \ge \gamma.$$
   *In particular, if $\delta_0 \in \ker(\bar{C}_{t^*} \bar{T}_{t_0 \to t^*})$ (equivalently $\delta_0^\top A_{t_0 \to t^*} \delta_0 = 0$), native accessibility is identically zero regardless of how accurately an external probe decodes $q$ from $s_{t_0}$.*
3. *Necessary and Sufficient Condition for Simultaneous Native Utilization (L3) on the pair $(x, x')$:*  
   Let $b_{y,y'}^{\text{base}}(x') := \ell_{t^*, y}(x') - \ell_{t^*, y'}(x')$ be the baseline logit contrast on $x'$. Both $x$ and $x'$ are natively resolved in the $(y, y')$ pairwise margin iff:
   $$b_{y,y'}^{\text{base}}(x') < 0 \quad \text{and} \quad e_{y,y'}^\top \bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0 > -b_{y,y'}^{\text{base}}(x') > 0.$$
4. *Exhaustive Three-Factor Obstruction Taxonomy:* Whenever L1 holds ($\delta_0 \neq 0$) yet L3 fails, at least one of three mutually distinguishable mechanisms must occur:
   - **(O1) Prefix Transport Erasure:** $\|\bar{T}_{t_0 \to t^*} \delta_0\|_2 \ll \|\delta_0\|_2$ (prefix dynamics overwrite or contract the value subspace).
   - **(O2) Consumer-Nullspace Misalignment:** $\|\bar{T}_{t_0 \to t^*} \delta_0\|_2 = \Omega(1)$, yet $\bar{T}_{t_0 \to t^*} \delta_0$ lies near $\ker(\bar{C}_{t^*})$ (external probe at $t^*$ succeeds, native readout fails).
   - **(O3) Nuisance/Sign Domination (Binding Failure):** $\|\bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0\|_2$ is large, yet $e_{y,y'}^\top \bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0 \le -b_{y,y'}^{\text{base}}(x')$ (wrong sign, distractor swap, or syntactic bias dominates).

*Proof.* By the fundamental theorem of calculus for locally Lipschitz piecewise-$C^1$ maps along the straight-line homotopy $s(\lambda) = s_{t_0}(x') + \lambda \delta_0$, $\delta_{t^*} = \bar{T}_{t_0 \to t^*} \delta_0$ and $\ell_{t^*}(x) - \ell_{t^*}(x') = \bar{C}_{t^*} \delta_{t^*} = \bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0$. Contracting with $e_{y, y'}^\top$ yields (1) and (2). Pairwise correct decision on $x'$ requires $b_{y,y'}^{\text{base}}(x') < 0$, and on $x$ requires $b_{y,y'}^{\text{base}}(x') + \Delta \mu_{y,y'} > 0$, yielding (3). By Cauchy-Schwarz, $|\Delta\mu_{y,y'}| \le \sqrt{2}\, \|\bar{C}_{t^*} \bar{T}_{t_0 \to t^*} \delta_0\|_2 \le \sqrt{2}\, \|\bar{C}_{t^*}\|_2 \|\bar{T}_{t_0 \to t^*} \delta_0\|_2$, so failure with $\delta_0 \neq 0$ forces (O1), (O2), or (O3). $\square$

### 1.3 Constructive Lemma: LayerNorm Prefix-Flooding Contraction

Why does a monolithic residual network (`B1_conventional` in `CCCRNet`) suffer severe (O1) erasure even when the residual connection is an **identity** map on the value subspace?

**Lemma 1.2 (LayerNorm Prefix-Flooding Contraction).**  
*Let $h \in \mathbb{R}^d$ evolve via $h_{k+1} = \mathrm{LN}(h_k + \Delta_k^{\text{pref}})$ for $k = 0, \dots, L-1$, where $\mathrm{LN}(u) = \sqrt{d}\, \frac{P_{\mathbf{1}^\perp} u}{\|P_{\mathbf{1}^\perp} u\|_2}$. Suppose at $k=0$, $h_0$ is zero-mean with $\|h_0\|_2 = \sqrt{d}$ and encodes value signal $v_q$ ($\|v_q\|_2 = 1$, $\mathbf{1}^\top v_q = 0$) with projection $\langle h_0, v_q \rangle = \sqrt{d}\,\epsilon_0$. If each prefix step adds an orthogonal zero-mean syntactic update $\Delta_k^{\text{pref}} \perp \operatorname{span}(h_k, v_q)$ of norm $\sqrt{d}\,\eta_k$, then despite zero direct overwrite ($\langle \Delta_k^{\text{pref}}, v_q \rangle = 0$), the value projection decays exponentially with prefix length $L$:*
$$\langle h_L, v_q \rangle = \langle h_0, v_q \rangle \prod_{k=0}^{L-1} \frac{1}{\sqrt{1 + \eta_k^2}}.$$

*Proof.* By orthogonality and zero-mean invariance of $P_{\mathbf{1}^\perp}$, $\|h_k + \Delta_k^{\text{pref}}\|_2^2 = \|h_k\|_2^2 + \|\Delta_k^{\text{pref}}\|_2^2 = d(1 + \eta_k^2)$. Dividing by $\|h_k + \Delta_k^{\text{pref}}\|_2 / \sqrt{d} = \sqrt{1 + \eta_k^2}$ rescales $\langle h_k, v_q \rangle$ by $(1 + \eta_k^2)^{-1/2}$ at every step $k$. Induction over $k = 0, \dots, L-1$ completes the proof. $\square$

*Constructive Verification (`verify_theorems.py`):* For $d=16$, $L=5$ prefix steps with $\eta = [1.5, 2.0, 1.0, 2.5, 1.5]$, the value signal collapses to $3.6137\%$ of its initial amplitude (`abs_error = 2.08e-17` between exact simulation and closed-form product).

### 1.4 Diagnostic Critique & Minimal Neural Construction

**Counterexample 1.1 (False-Positive & False-Negative Failure of `diagnostics.py` Linear-Probe Accessibility).**  
In `research/cie_glm01/src/diagnostics.py` (line 288), `comp_accessibility_probe` fits a ridge probe to $h(t^*)$ alone:
1. *False Positive (O2 Blindness):* In `verify_theorems.py`, 4 value classes occupy coordinates $(0,1)$ of $h_{t^*} \in \mathbb{R}^4$ while $W_{\text{read}}$ reads only coordinates $(2,3)$. Linear probe accuracy on $h_{t^*}$ is $100\%$, yet native logit margin is identically $0.0$.
2. *False Negative (Workspace Blindness):* In `CCCRNet`, when $g_{\text{mem}, t^*} \to 1$, the value travels through workspace $V_{t^*}$ into $m_{t^*}$, bypassing $h_{t^*}$. Probing $h_{t^*}$ alone reports low accessibility even at $100\%$ native free-running accuracy.

**Exact Repair — Native Consumer-Projected Accessibility (NCPA):**  
Replace the $h$-only probe with the **Native Consumer-Projected Margin**:
$$\mathrm{NCPA}(x, x') := e_{y, y'}^\top \left(\frac{\partial \ell_{t^*}}{\partial h_{t^*}} \Delta h_{t^*} + \frac{\partial \ell_{t^*}}{\partial m_{t^*}} \Delta m_{t^*} + \frac{\partial \ell_{t^*}}{\partial z_{t^*}} \Delta z_{t^*}\right),$$
evaluated alongside the **transport survival ratio** $\rho_{\text{trans}} = \|\Delta s_{t^*}\|_2 / \|\Delta s_{t_0}\|_2$ and **consumer alignment cosine** $\cos(\Delta s_{t^*}, \operatorname{row}(C_{t^*}))$.

**Minimal Implementable Neural Construction (Protected Value Bypass):**  
To eliminate (O1) independent of prefix length $L$, decouple normalization on the value carrier from the syntactic state: either (a) route value storage through an unnormalized/separately-normalized key-value workspace $(K, V)$ read via $g_{\text{mem}, t^*}$ (already present in `CCCRNet`, requiring only $0$ extra parameters when $g_{\text{mem}}$ is decoupled from `h_norm`), or (b) allocate a $d_{\text{val}}$-dimensional **split-RMSNorm** value lane inside $h = [h_{\text{syn}};\, h_{\text{val}}]$ normalized independently so $\eta_k^{\text{syn}}$ never contracts $h_{\text{val}}$ (cost: $0$ extra parameters, $2$ scalar norms instead of $1$).

### 1.5 Falsifiable Predictions, Matched Controls & Resource Accounting

- **Prediction P1.1:** On `B1_conventional` (`CCCRNet` monolithic arm), measuring $\rho_{\text{trans}}(L)$ across prefix lengths $L \in \{1, 2, 4, 8\}$ will exhibit monotonic exponential decay predicted by Lemma 1.2 ($\ln \rho_{\text{trans}}(L) \approx -\frac{1}{2}\sum_{k<L} \ln(1 + \eta_k^2)$), while `B4_learned_ccsr` with active workspace read $g_{\text{mem}, t^*} > 0.7$ will maintain $\rho_{\text{trans}}(L) \approx 1$ with slope $\approx 0$ in $L$.
- **Prediction P1.2:** Injecting a synthetic (O2) perturbation (rotating $h_{t^*}$ into $\ker(W_{\text{out}})$) leaves `comp_accessibility_probe` unchanged while driving $\mathrm{NCPA} \to 0$ and free-running value accuracy to chance.
- **Matched Control:** Compare monolithic `B1_conventional` + **Split-RMSNorm** (exact same parameter count as `B1_conventional`, zero workspace) vs. standard global `LayerNorm` `B1_conventional` vs. workspace `B4_learned_ccsr` under identical seed, data, and update budget.
- **Resource Accounting:** Computing $\mathrm{NCPA}$ over $n_{\text{pair}}$ counterfactual pairs costs $2 n_{\text{pair}}$ forward passes + $n_{\text{pair}}$ single-step backward passes at $t^*$ (no BPTT through the prompt!), i.e. $O(n_{\text{pair}} \cdot (T \cdot F_{\text{step}} + F_{\text{read}}))$ FLOPs, $0$ stored parameters, $0$ optimizer bytes.

---

## 2. Problem 2 — Context-Conditioned Specialization

### 2.1 Definitions and Assumptions

Suppose a network with fixed parameters $\theta$ must realize $K$ distinct computational regimes (contexts/phases) $\mathcal{C}_1, \dots, \mathcal{C}_K$ (e.g., prompt-encoding, correction-update, syntactic prefix emission, semantic value retrieval) conditioned solely on internally inferred context $z_t \in \mathcal{Z}_c$. Let $L_c(\theta)$ denote the loss on context $\mathcal{C}_c$, with gradient $g_c = \nabla_\theta L_c(\theta)$.

### 2.2 Forward Non-Interference: Tensor Rank & True Column-Space Orthogonality

**Counterexample 2.1 (Failure of Flattened Frobenius Orthogonality in `CCCRNet.orthogonality_loss`).**  
`CCCRNet.orthogonality_loss()` (`model.py:498-504`) normalizes each `mode_U[r]` $\in \mathbb{R}^{d_h \times k}$ into a flat vector $\mathrm{vec}(U_r) \in \mathbb{R}^{d_h k}$ and penalizes $\sum_{r \neq s} \langle \mathrm{vec}(\hat{U}_r), \mathrm{vec}(\hat{U}_s) \rangle^2$. Take $d_h = 2, k = 2, R = 2$:
$$U_1 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, \qquad U_2 = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}.$$
Then $\langle \mathrm{vec}(U_1), \mathrm{vec}(U_2) \rangle = \operatorname{tr}(U_1^\top U_2) = 0$ (`orthogonality_loss = 0.0`!), yet $\|U_1^\top U_2\|_F = \sqrt{2}$ and $\operatorname{im}(U_1) = \operatorname{im}(U_2) = \mathbb{R}^2$ (100% state-space overlap; verified in `verify_theorems.py`).

**Theorem 2.1 (Exact Necessary & Sufficient Conditions for Shared-Parameter Forward Specialization).**
1. *(Shared-Matrix Bilinear Context Modulation — Exact CP-Rank Characterization):* Let $A_1, \dots, A_K \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ be target linear transformations across $K$ contexts. There exist **identical** shared factor matrices $U \in \mathbb{R}^{d_{\text{out}} \times r}$, $V \in \mathbb{R}^{d_{\text{in}} \times r}$ and context-inferred diagonal gains $d(z_c) \in \mathbb{R}^r$ such that
   $$U \operatorname{diag}(d(z_c)) V^\top = A_c \qquad \forall c \in \{1, \dots, K\}$$
   **if and only if** the 3-way operator tensor $\mathcal{A} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}} \times K}$ with frontal slices $\mathcal{A}_{:,:,c} = A_c$ satisfies $\operatorname{rank}_{\mathrm{CP}}(\mathcal{A}) \le r$.
2. *(Multi-Mode Subspace Non-Interference):* For nonlinear mode operators $\Delta_r(u) = U_r \sigma(V_r u)$ ($U_r \in \mathbb{R}^{d_h \times k}$, $r = 1, \dots, R$) with arbitrary activations $\sigma(V_r u) \in [-1, 1]^k$, the images $\operatorname{im}(\Delta_r)$ and $\operatorname{im}(\Delta_s)$ are mutually orthogonal for all inputs $u$ **if and only if**:
   $$U_r^\top U_s = 0 \in \mathbb{R}^{k \times k} \qquad \forall r \neq s.$$
   A necessary dimensional condition is $\sum_{r=1}^R \operatorname{rank}(U_r) \le d_h$. (In `CCCRNet`, $R = 4, k = 18, d_h = 80 \implies \sum_{r=1}^R k = 72 \le 80$, leaving exactly $8$ free dimensions for a shared residual highway!)

*Proof.* (1) Expanding $U \operatorname{diag}(d^{(c)}) V^\top = \sum_{j=1}^r d_j^{(c)} u_j v_j^\top$ expresses $\mathcal{A} = \sum_{j=1}^r u_j \otimes v_j \otimes d_j$, which is by definition a CP decomposition of rank $\le r$. (2) $\langle U_r a, U_s b \rangle = a^\top (U_r^\top U_s) b = 0$ for all $a, b \in [-1,1]^k$ (which contains an open ball around $0$) iff $U_r^\top U_s = 0$. Mutual orthogonality of subspaces $\operatorname{im}(U_r) \subseteq \mathbb{R}^{d_h}$ forces $\sum_r \dim \operatorname{im}(U_r) \le d_h$. $\square$

### 2.3 Backward (Learning) Non-Interference: Metric-Consistent Gradient Surgery

**Counterexample 2.2 (Euclidean PCGrad + AdamW Violates First-Order Non-Interference).**  
In `research/cie_glm01/src/train_utils.py` (lines 168–188), `use_pcgrad=True` projects $g_{\text{pref}}$ against $g_{\text{val}}$ in the **Euclidean** inner product $\langle g_{\text{pref}}, g_{\text{val}} \rangle$, then passes the result to **AdamW**, which applies diagonal preconditioner $M_t^{-1} = \operatorname{diag}(\sqrt{\hat{v}_t} + \epsilon)^{-1}$.  
Take $\theta \in \mathbb{R}^2$, $g_{\text{pref}} = (1, 1)^\top$, $g_{\text{val}} = (1, -1)^\top$, and $M_t^{-1} = \operatorname{diag}(1, 10)$.
- Euclidean dot product: $\langle g_{\text{pref}}, g_{\text{val}} \rangle = 0 \implies$ Euclidean PCGrad leaves $g_{\text{pref}}$ **unmodified**!
- Actual preconditioned prefix update: $\Delta\theta = -\eta M_t^{-1} g_{\text{pref}} = -\eta (1, 10)^\top$.
- First-order change in value loss: $\langle g_{\text{val}}, \Delta\theta \rangle = -\eta(1 - 10) = +9\eta > 0$ — **strict first-order degradation of $L_{\text{val}}$**! (Verified in `verify_theorems.py`.)

**Theorem 2.2 (Metric-Consistent PCGrad & Momentum Non-Interference).**  
*Let an optimizer apply step $\Delta\theta = -\eta M_t^{-1} \tilde{g}_t$ with symmetric positive-definite preconditioner $M_t \succ 0$.*
1. *(Necessary & Sufficient First-Order Non-Interference):* The step $-\eta M_t^{-1} \tilde{g}_1$ causes non-positive first-order change on $L_2$ ($\langle g_2, -\eta M_t^{-1} \tilde{g}_1 \rangle \le 0$) **if and only if** $\langle \tilde{g}_1, M_t^{-1} g_2 \rangle \ge 0$.
2. *(Optimal Metric-PCGrad Projection):* The unique solution to $\min_{v \in \mathbb{R}^P} \frac{1}{2}\|v - g_1\|_{M_t^{-1}}^2$ subject to $\langle v, M_t^{-1} g_2 \rangle \ge 0$ is:
   $$g_1^{\perp_{M_t}} = g_1 - \frac{\min\!\big(0,\, \langle g_1, M_t^{-1} g_2 \rangle\big)}{\langle g_2, M_t^{-1} g_2 \rangle}\, g_2.$$
   Moreover, unless $g_1$ and $g_2$ are positively anti-collinear ($g_1 = -c g_2, c > 0$), $-\eta M_t^{-1} g_1^{\perp_{M_t}}$ strictly decreases $L_1$ while keeping $\langle g_2, \Delta\theta \rangle = 0$.
3. *(Momentum Leakage Corollary):* Under AdamW with first-moment decay $\beta_1 > 0$, $\Delta\theta_t = -\eta M_t^{-1}\big(\beta_1 m_{t-1} + (1-\beta_1)\tilde{g}_t\big)$. Even when $\langle \tilde{g}_t, M_t^{-1} g_2 \rangle = 0$, first-order interference equals $-\eta \beta_1 \langle g_2, M_t^{-1} m_{t-1} \rangle$, which vanishes iff the **post-momentum direction** $m_t$ itself is projected in the $M_t^{-1}$ inner product.
4. *(Soft-Routing Cross-Mode Gradient Bound):* In `CCCRNet`, if routing purity on context $c$ is $\alpha_{r^*}(z) = 1 - \varepsilon$, the gradient norm leaking into any inactive mode $s \neq r^*$ obeys:
   $$\|\nabla_{U_s} L_c\|_F \le \varepsilon\, \sqrt{k}\, \|g_{\Delta h}\|_2, \qquad \|\nabla_{V_s} L_c\|_F \le \varepsilon\, \|U_s\|_2 \|u\|_2 \|g_{\Delta h}\|_2.$$

*Proof.* (1) Immediate from $\langle g_2, -\eta M_t^{-1} v \rangle = -\eta \langle v, M_t^{-1} g_2 \rangle$. (2) Form the Lagrangian $\mathcal{L}(v, \mu) = \frac{1}{2}(v - g_1)^\top M_t^{-1} (v - g_1) - \mu v^\top M_t^{-1} g_2$ with $\mu \ge 0$. Stationarity gives $M_t^{-1}(v - g_1 - \mu g_2) = 0 \implies v = g_1 + \mu g_2$. Complementary slackness gives $\mu = -\min(0, g_1^\top M_t^{-1} g_2) / (g_2^\top M_t^{-1} g_2)$. For strict decrease of $L_1$: $g_1^\top M_t^{-1} g_1^{\perp_{M_t}} = \|g_1\|_{M_t^{-1}}^2 - \frac{\min(0, \langle g_1, M_t^{-1} g_2\rangle)^2}{\|g_2\|_{M_t^{-1}}^2} > 0$ by strict Cauchy-Schwarz whenever $g_1 \neq -c g_2$. (3) Follows by linearity of $\langle g_2, M_t^{-1}(\cdot)\rangle$. (4) Since $\Delta h = \sum_r \alpha_r \Delta_r$, $\frac{\partial L_c}{\partial \Delta_s} = \alpha_s g_{\Delta h}$ with $\alpha_s \le \varepsilon$, and $\|\tanh(\cdot)\|_2 \le \sqrt{k}$, $|\tanh'(\cdot)| \le 1$. $\square$

### 2.4 Minimal Neural Construction, Predictions, Controls & Resource Accounting

- **Minimal Construction (True Column-Space Orthogonality + Metric-PCGrad):**
  1. Replace `CCCRNet.orthogonality_loss()` with the **Block-Gram Column-Space Loss**:
     $$\mathcal{L}_{\text{col-orth}}(U) = \frac{1}{R(R-1)} \sum_{r \neq s} \left\| \tilde{U}_r^\top \tilde{U}_s \right\|_F^2, \qquad \tilde{U}_r = U_r \operatorname{diag}(\|u_{r,j}\|_2^{-1}),$$
     requiring **$0$ extra parameters** and $O(R^2 d_h k^2)$ FLOPs per update (for $R=4, d_h=80, k=18$: $414{,}720$ FLOPs — $<0.5\%$ of a single batch forward/backward pass!).
  2. Replace Euclidean PCGrad in `train_utils.py` with **Metric-PCGrad** using AdamW's existing `exp_avg_sq` buffer $v_t$ ($0$ extra memory bytes, $O(P)$ elementwise ops per update) + optional projected momentum.
- **Falsifiable Predictions:**
  - **P2.1:** Under `B4_learned_ccsr`, standard `orthogonality_loss()` will converge to near-$0$ Frobenius overlap while retaining high principal-angle overlap $\| \tilde{U}_r^\top \tilde{U}_s \|_F \gg 0$; replacing it with $\mathcal{L}_{\text{col-orth}}$ will drive principal-angle overlap $\to 0$ and reduce cross-phase repair damage in the Agent L interference probe (`run_agent_l_interference_probe`).
  - **P2.2:** On AdamW steps where $\langle g_{\text{pref}}, g_{\text{val}} \rangle > 0$ yet $\langle g_{\text{pref}}, M_t^{-1} g_{\text{val}} \rangle < 0$, Euclidean PCGrad will yield positive measured $\Delta L_{\text{val}} > 0$ on small-$\eta$ probes, whereas Metric-PCGrad will hold $\Delta L_{\text{val}} \le O(\eta^2)$ and improve value retention across 500 updates.
- **Matched Controls:** Same `CCCRNet` seed, data, LR, and budget comparing (i) Frobenius `orthogonality_loss` + Euclidean PCGrad, (ii) $\mathcal{L}_{\text{col-orth}}$ + Euclidean PCGrad, (iii) $\mathcal{L}_{\text{col-orth}}$ + Metric-PCGrad, and (iv) no surgery + plain AdamW with the extra backward-pass FLOP budget converted into additional standard AdamW steps.
- **Resource Accounting:** Metric-PCGrad requires $1$ extra backward pass per step (cost: $\approx 1.0\times$ backward FLOPs, matching existing Euclidean PCGrad) and $0$ extra optimizer bytes.

---

## 3. Problem 3 — Developmental Geometry

### 3.1 Definitions and Assumptions

A **representational geometry** on $\mathcal{H} = \mathbb{R}^{d_h}$ is a choice of coordinate frame / invertible chart $T \in GL(d_h)$ (or orthogonal frame $Q \in O(d_h)$) together with a subspace decomposition $\mathcal{H} = \bigoplus_{c=1}^K \mathcal{V}_c$. A geometry is **observationally discovered** if $T$ and $\{\mathcal{V}_c\}$ are computed strictly from input-output observations $\mathcal{D}$ and internal network gradients/activations, with zero researcher-supplied semantic or geometric templates.

### 3.2 Identifiability, Gauge-Equivariance, and Exact Discovery Theorems

**Theorem 3.1a (Observational Uniqueness Obstruction & Generalized Eigen-Geometry Discovery).**
1. *(Uniqueness Obstruction):* For any unconstrained invertible map $T \in GL(d_h)$, the conjugated network $(\Phi_\theta^T, R_\theta^T) := (T \Phi_\theta T^{-1}, R_\theta T^{-1})$ implements the exact same input-output function on all $\mathcal{X}^*$. Hence representational geometry is **unidentifiable from input-output behavior alone**; it becomes operationally meaningful **if and only if** the architecture or optimizer breaks $GL(d_h)$ symmetry (e.g., diagonal AdamW, axis-aligned masks, elementwise nonlinearities, or low-rank mode factorization).
2. *(Constructive Discovery via Per-Phase Sensitivity Covariances — AGOP / Generalized Eigen-Geometry):*  
   Let $\Sigma_P := \frac{1}{N_P} \sum_{i \in \mathcal{C}_P} J_h(x_i)^\top J_h(x_i)$ and $\Sigma_V := \frac{1}{N_V} \sum_{i \in \mathcal{C}_V} J_h(x_i)^\top J_h(x_i)$ be the empirical average gradient outer products (AGOP) with respect to $h$ for two computational regimes (e.g., syntactic prefix vs. semantic value), with $\Sigma_{\text{tot}} := \Sigma_P + \Sigma_V$ of rank $r_{\text{act}}$.
   - *General case (Exact Simultaneous Diagonalization):* Let $\Sigma_{\text{tot}} = U_{\text{act}} S_{\text{act}} U_{\text{act}}^\top$ and let $W_V := S_{\text{act}}^{-1/2} U_{\text{act}}^\top \Sigma_V U_{\text{act}} S_{\text{act}}^{-1/2} = W \Lambda W^\top$ with eigenvalues $0 \le \lambda_1 \le \dots \le \lambda_{r_{\text{act}}} \le 1$. Then the congruence map $T := W^\top S_{\text{act}}^{-1/2} U_{\text{act}}^\top$ simultaneously diagonalizes $T \Sigma_V T^\top = \Lambda$ and $T \Sigma_P T^\top = I - \Lambda$.
   - *Exact Orthogonal Recovery (Necessary & Sufficient):* If the true latent computation decomposes into orthogonal subspaces $\mathcal{V}_P \perp \mathcal{V}_S \perp \mathcal{V}_V$ rotated by an unknown $Q \in O(d_h)$, then the eigenspaces of $W_V$ for $\lambda = 0$, $0 < \lambda < 1$, and $\lambda = 1$ **uniquely recover** $Q\mathcal{V}_P$, $Q\mathcal{V}_S$, and $Q\mathcal{V}_V$ (up to within-block rotations) **if and only if** the latent phase variances are non-degenerate ($\Sigma_P|_{\mathcal{V}_P} \succ 0$, $\Sigma_V|_{\mathcal{V}_V} \succ 0$, and no shared direction has $\lambda \in \{0, 1\}$).

*Proof.* Under $\Sigma_P = Q \operatorname{diag}(d_P) Q^\top$ and $\Sigma_V = Q \operatorname{diag}(d_V) Q^\top$, $\Sigma_{\text{tot}} = Q \operatorname{diag}(d_P + d_V) Q^\top$, so the generalized eigenvalue problem $\Sigma_V v = \lambda \Sigma_{\text{tot}} v$ reduces in the $Q$-basis to $d_{V,j} \tilde{v}_j = \lambda (d_{P,j} + d_{V,j}) \tilde{v}_j$. Thus $\lambda_j = \frac{d_{V,j}}{d_{P,j} + d_{V,j}} \in [0, 1]$, cleanly partitioning $\lambda = 0$ (pure $P$), $0 < \lambda < 1$ (shared $S$), and $\lambda = 1$ (pure $V$). Conversely, if $d_{P,j} = 0$ on some direction of $\mathcal{V}_P$, that direction falls into $\ker(\Sigma_{\text{tot}})$ and is observationally invisible. $\square$  
*(Verified to `proj_err = 1.64e-15` in `verify_theorems.py`!)*

**Theorem 3.1b (Exact $O(d_h)$-Gauge-Equivariance & LayerNorm Obstruction in `CCCRNet`).**  
*Consider a residual block $h_{t+1} = \mathcal{N}(h_t + g_t \odot \Delta_t)$ and an orthogonal basis reorganization $h \mapsto Q h$ ($Q \in O(d_h)$).*
1. *Standard `LayerNorm` satisfies $\mathrm{LN}(Q h) = Q\,\mathrm{LN}(h)$ for all $h \in \mathbb{R}^{d_h}$ **if and only if** $Q \mathbf{1} = \pm \mathbf{1}$ (it is NOT $O(d_h)$-equivariant; generic $Q \in O(d_h)$ yields $O(1)$ functional drift, verified as `1.425` in `verify_theorems.py`).*
2. *Elementwise Hadamard gating satisfies $Q(g \odot \Delta) = (Q g) \odot (Q \Delta)$ for all $g, \Delta \in \mathbb{R}^{d_h}$ **if and only if** $Q$ is a permutation matrix.*
3. *Applying `geom_proj` solely to `delta_h` (as in `CCCRNet` line 337: `delta_h = delta_h @ self.geom_proj`) does NOT preserve the network's function for any $Q \neq I$.*
4. *(Constructive Necessary & Sufficient Equivariant Architecture):* Replacing `LayerNorm` with **RMSNorm** ($\mathrm{RMSNorm}(h) = \sqrt{d_h} \frac{h}{\|h\|_2}$, which satisfies $\mathrm{RMSNorm}(Q h) = Q\,\mathrm{RMSNorm}(h)$ for **all** $Q \in O(d_h)$, verified to `3.80e-16`) AND replacing elementwise vector gating $g_t \in (0,1)^{d_h}$ with **scalar-per-mode gating** $g_{r,t} \in (0,1)$ yields a strictly $O(d_h)$-gauge-covariant transition:
   $$h_{t+1} = \mathrm{RMSNorm}\!\left(h_t + \sum_{r=1}^R \alpha_r(z_t)\, g_{r,t}\, U_r \tanh(V_r [h_t; x_t; m_t] + b_{V,r})\right).$$
   Under exact conjugation $(U_r, V_{r,h}, W_{\text{out},h}, W_{z,h}, W_{\text{mem},h}) \leftarrow (Q U_r,\, V_{r,h} Q^\top,\, W_{\text{out},h} Q^\top,\, W_{z,h} Q^\top,\, W_{\text{mem},h} Q^\top)$, every trajectory transforms exactly as $h_t \mapsto Q h_t$ with **zero logit drift** ($\max_t \|\ell_t^{\text{rebased}} - \ell_t^{\text{orig}}\|_\infty = 0$ in exact arithmetic), while aligning the discovered phase subspaces $(Q\mathcal{V}_P, Q\mathcal{V}_V)$ to the coordinate axes so diagonal AdamW and mode subspace masks operate without cross-axis entanglement!

**Theorem 3.1c (Conditioning-Triggered Canonicalization Threshold — Extending G05 Gap02).**  
Under an ill-conditioned coordinate distortion $T$ with condition number $\kappa = \sigma_{\max}(T)/\sigma_{\min}(T)$, first-order SGD requires $\Theta(\kappa^2 \ln(1/\epsilon))$ updates on a quadratic valley, whereas whitening $h \mapsto C_h^{-1/2} h$ (computed from $N$ unlabeled trajectories in $O(N d_h^2 + d_h^3)$ FLOPs) restores $\kappa = 1$ whenever the empirical condition number exceeds $\kappa_{\text{crit}} = \sqrt{1 + \frac{C_{\text{whiten}}}{C_{\text{step}} \cdot T_{\text{rem}}}}$.

### 3.3 Minimal Neural Construction, Predictions, Controls & Resource Accounting

- **Minimal Construction (`EquivariantCCCRNet`):**
  - Replace `nn.LayerNorm(d_h)` ($160$ params) with parameter-free or scalar-gain `RMSNorm(d_h)` ($80$ params; saves $80$ params).
  - Replace `res_gate: Linear(200, 80)` ($16{,}080$ params) with scalar-per-mode `mode_gate: Linear(200, 4)` ($804$ params; **saves $15{,}276$ parameters!**).
  - At checkpoint $t_{\text{geo}}$ (e.g., update $150$), compute $\Sigma_P, \Sigma_V$ on `dev_diag`, extract $Q \in O(d_h)$ via Theorem 3.1a, and apply exact zero-drift conjugation (also rotating AdamW moments $m_{U_r} \leftarrow Q m_{U_r}$, etc., or resetting rotated-parameter moments cleanly).
- **Falsifiable Predictions:**
  - **P3.1:** Exact conjugation of `EquivariantCCCRNet` produces $< 10^{-5}$ float32 logit drift immediately after re-basing, whereas applying `geom_proj` to `CCCRNet` (`LayerNorm` + vector gate) produces $O(1)$ logit drift and immediate validation drop.
  - **P3.2:** `network_discovered` geometry (Theorem 3.1a re-basing + axis-aligned mode masks on the discovered $\lambda \approx 0$ vs $\lambda \approx 1$ blocks) matches or beats researcher-supplied `designed_math` orthogonal masks on `sealed_qual` exact accuracy, and strictly beats `random_geom` and `unrestricted` on prefix-value decoupling.
- **Matched Controls:** (i) `unrestricted` `EquivariantCCCRNet` (no re-basing), (ii) `random_geom` exact $O(d_h)$ conjugation by a Haar-random $Q_{\text{rand}}$, (iii) researcher-supplied `designed_math` chunked masks, (iv) `network_discovered` AGOP generalized-eigen conjugation — all strictly matched in parameter count ($-15{,}356$ params vs base `CCCRNet`), data, and total FLOPs.
- **Resource Accounting:** Computing $\Sigma_P, \Sigma_V$ on $N_{\text{diag}} = 48$ `dev_diag` prompts + eigendecomposition of an $80 \times 80$ matrix costs $\approx 48 \times 2$ forward/backward passes + $\approx 10 \cdot 80^3 \approx 5.1 \times 10^6$ FLOPs ($< 1.5$ training batch updates equivalent!), $0$ stored parameters, $0$ extra optimizer bytes.

---

## 4. Problem 4 — Compositional Closure

### 4.1 Definitions and Assumptions

Let $\mathcal{F} = \{f_1, \dots, f_m\}$ be a finite set of primitive functions $f_i: \mathcal{D} \to \mathcal{D}$ independently acquired by $\theta$ (e.g., affine integer functions $f_i(x) = a_i x + b_i$ in GLM 5.4's Experiment D). A network achieves **native compositional closure** over a program grammar $\mathcal{G}(\mathcal{F})$ (comprising self-composition $f \circ f$, sequential composition $g \circ f$, $k$-fold iteration $f^{(k)}$, and predicate-gated branching $\mathrm{if}\ p(x)\ \mathrm{then}\ f(x)\ \mathrm{else}\ g(x)$) if, given raw token descriptions of an unseen program $P \in \mathcal{G}(\mathcal{F})$ and input $x \in \mathcal{D}$, it outputs $P(x)$ using **only** internal forward/recurrent dynamics (zero weight updates, zero external Python `if intent ==` dispatch).

### 4.2 Necessary and Sufficient Conditions

**Counterexample 4.1 (Domain/Codomain Carrier Mismatch Blocks Closure Despite 100% L3 Utilization).**  
Suppose primitive $f_1$ is learned as a direct token-to-logit map $x \mapsto E(x) \mapsto W_{\text{out}} h(x) \mapsto \arg\max \ell(x) = f_1(x)$ on $\mathcal{D} = \{1, \dots, 30\}$, where input embeddings $E(x) \in \mathbb{R}^{d_e}$ lie in an orthogonal hash space (as in `CharTokenEmbedding` for multi-digit numbers!) while intermediate states $h(x)$ have no inverse map back into $\mathcal{V}_{\text{in}}$. Then $f_1$ attains $100\%$ L3 utilization on single-step queries yet **$0\%$ native compositional closure** on $f_1(f_1(x))$ without external autoregressive re-tokenization (and even with re-tokenization, fails whenever $f_1(x)$ lies outside single-token digit range).

**Theorem 4.1 (Interface-Type, Addressing & Control-Isolation Theorem for Native Compositional Closure).**  
*Let a persistent network $\mathcal{M}_\theta$ execute $T_{\text{delib}}$ internal deliberation ticks $(v_{\tau+1}, z_{\tau+1}) = (\mathcal{E}_\theta(v_\tau, z_\tau), \Psi_\theta(v_{\tau+1}, z_\tau))$ with canonical value embedding $\iota: \mathcal{D} \to \mathcal{V}_{\text{val}}$ and decoder $\pi: \mathcal{V}_{\text{val}} \to \mathcal{D}$ having separation margin $\delta_{\text{sep}} := \inf_{u \neq w \in \mathcal{D}} \|\iota(u) - \iota(w)\|_2 > 0$. Assume each primitive $f_i$ has Lipschitz constant $\le L_f$ on $\mathcal{V}_{\text{val}}$. Then $\mathcal{M}_\theta$ achieves exact zero-retraining compositional closure over all depth-$\le K$ programs in $\mathcal{G}(\mathcal{F})$ **if and only if** the following four structural conditions hold:*
1. **(C1 — Canonical Carrier Endomorphism):** For every $f_i \in \mathcal{F}$ and reachable $x$, the native primitive action maps $\mathcal{V}_{\text{val}} \to \mathcal{V}_{\text{val}}$ with one-step error $\varepsilon_{\text{step}}$ satisfying the accumulated distortion bound:
   $$\varepsilon_{\text{step}} \sum_{j=0}^{K-1} L_f^j < \frac{\delta_{\text{sep}}}{2}.$$
2. **(C2 — Key-Indexed Operator Dispatch):** Primitives are stored in a key-value operator memory $(K^{\text{prim}}, P^{\text{prim}})$ indexed by open-vocabulary predicate embeddings $k_i \in \mathbb{R}^{d_e}$, such that context query $q(z_\tau)$ retrieves $P^{\text{prim}}_i$ invariantly across *unseen* predicate names (generalizing across `TRAIN_PREDS` $\to$ `SEALED_PREDS`).
3. **(C3 — Control/Data Register Orthogonality):** The execution control state $z_\tau$ (remaining operator queue, iteration countdown $c_\tau$, halt flag) evolves in a subspace decoupled from $v_\tau$ (except through explicit conditional predicate signals like parity $\sigma_{\text{odd}}(v_\tau)$), so data transitions $v_\tau \mapsto f_i(v_\tau)$ do not corrupt the pending composition schedule.
4. **(C4 — Semigroup Action Exactness & Sharpness Threshold):** For the 1D affine semigroup $\mathrm{Aff}(1)$ ($f_i(x) = a_i x + b_i$, represented in homogeneous coordinates $M(a,b) = \begin{pmatrix} a & b \\ 0 & 1 \end{pmatrix}$), if soft key retrieval induces parameter errors $|\hat{a}_i - a_i| \le \delta_a$ and $|\hat{b}_i - b_i| \le \delta_b$ across primitives with $|a_i| \le A$, $|b_i| \le B$, and $|x_0| \le X$, the worst-case depth-$K$ error obeys the **exact tight bound**:
   $$|\hat{x}_K - x_K| \le \big((A + \delta_a)^K - A^K\big) X + \left(\frac{(A + \delta_a)^K - 1}{A + \delta_a - 1} - \frac{A^K - 1}{A - 1}\right) B + \delta_b \frac{(A + \delta_a)^K - 1}{A + \delta_a - 1}.$$
   Exact integer rounding ($|\hat{x}_K - x_K| < \frac{1}{2}$) is guaranteed iff the right-hand side is strictly less than $0.5$.

*Proof.* (C1) By triangle inequality and induction on depth $K$, if $e_\tau := \|v_\tau - \iota(x_\tau)\|_2$, then $e_{\tau+1} \le L_f e_\tau + \varepsilon_{\text{step}}$, giving $e_K \le \varepsilon_{\text{step}} \sum_{j=0}^{K-1} L_f^j$. Nearest-neighbor decoding $\pi$ is exact whenever $e_K < \delta_{\text{sep}}/2$; conversely, if $\mathcal{E}_\theta$ leaves $\mathcal{V}_{\text{val}}$ or violates the separation margin, decoding fails on the witness attaining the worst-case error. (C2)–(C3) are necessary because unseen predicate symbols require symbol-invariant addressing and multi-step execution requires preserving the schedule across arbitrary $v_\tau$ values. (C4) Follows by solving the linear recurrence $\hat{x}_{\tau+1} = (A+\delta_a)\hat{x}_\tau + (B+\delta_b)$ vs $x_{\tau+1} = A x_\tau + B$ from $\hat{x}_0 = x_0 = X$; tightness is achieved when all signs are positive (verified to `2.45e-13` in `verify_theorems.py`). $\square$

### 4.3 Minimal Implementable Neural Construction (Eliminating `NeuralMathSubspace`'s Python `if intent ==` Branches!)

Look at `research/cie_glm01/src/model.py` lines 757–894: `NeuralMathSubspace.infer_and_generate` currently executes **8 hardcoded Python `if intent == 0..7` blocks**! We replace that entire symbolic interpreter with a **5,268-parameter Native 2-Register Bilinear Composition Cell** operating directly inside `CanonicalCCCRNet`:
- **Canonical Data Carrier:** $v_\tau = (x_\tau, 1)^\top \in \mathbb{R}^2$ (plus an optional compiled-operator register $P^{\text{comp}}_\tau = (a^{\text{comp}}_\tau, b^{\text{comp}}_\tau) \in \mathbb{R}^2$ for algebraic compilation $M_2 M_1 = (a_2 a_1, a_2 b_1 + b_2)$!).
- **Control State:** $z_\tau \in \mathbb{R}^{32}$ updated by `ctrl_gru = GRUCell(3, 32)` ($3{,}552$ params) observing $\big[\tanh(x_\tau / 100),\, \tau / K_{\max},\, \sin^2(\frac{\pi}{2} x_\tau)\big]$.
- **Key Query & Native Gates:** `q_proj: Linear(32, 48)` ($1{,}584$ params) produces query $q_\tau \in \mathbb{R}^{48}$; `gate_head: Linear(32, 4)` ($132$ params) emits $(\gamma_{\text{apply}}, \gamma_{\text{halt}}, \gamma_{\text{write}}, \gamma_{\text{branch}})$.
- **One Native Recurrent Tick (Zero Python `if` Branches):**
  $$w_\tau = \operatorname{softmax}\!\big(\beta\, \hat{K}^{\text{prim}} \hat{q}_\tau\big), \qquad (a_\tau, b_\tau) = w_\tau^\top P^{\text{prim}},$$
  $$x_{\tau+1} = (1 - \gamma_{\text{apply},\tau}) x_\tau + \gamma_{\text{apply},\tau}(a_\tau x_\tau + b_\tau),$$
  terminating when $\gamma_{\text{halt},\tau} > 0.5$ (or at fixed $T_{\text{delib}} = 6$).
- **Exact Parameter Budget:** $3{,}552 + 1{,}584 + 132 = \mathbf{5{,}268}$ trainable parameters — less than $35\%$ of the $15{,}356$ parameters saved by Theorem 3.1b's equivariant scalar-gate reformulation!

### 4.4 Falsifiable Predictions, Matched Controls & Resource Accounting

- **Prediction P4.1 (Sharpness Phase Transition):** Holding $M=16$, $d_e=48$, $A=3$, $X=12$, and sweeping retrieval inverse temperature $\beta$ across $\{4, 8, 12, 18, 24, 32\}$, depth-$K$ exact compositional accuracy will exhibit a sharp phase transition around the Theorem 4.1(C4) / Theorem 5.2 threshold $\beta_{\min}(K)$ (e.g., $\beta_{\min} \approx 22.7$ at $K=4, \rho_{\max}=0.45$): depth-1 succeeds at low $\beta$, while depth-3/4 collapses abruptly below $\beta_{\min}$ and snaps to $\approx 100\%$ above $\beta_{\min}$.
- **Prediction P4.2 (True Native vs. Hardcoded Control):** Replacing `NeuralMathSubspace`'s Python `if intent ==` dispatch with the 5,268-param Native Bilinear Composition Cell achieves compositional generalization to unseen depth-$K$ combinations ($K=3,4$ trained only on $K \in \{1, 2\}$) **if and only if** control/data isolation (C3) holds; ablating the parity feature $\sin^2(\frac{\pi}{2}x_\tau)$ drops only `comp_cond` while preserving `comp_twice`/`comp_nested`/`comp_recur`.
- **Matched Controls:** (i) Monolithic `CCCRNet` trained end-to-end on the same compositional data without a canonical scalar carrier (tests Counterexample 4.1), (ii) Existing hardcoded `NeuralMathSubspace` (upper-bound supplied-interpreter reference, explicitly labeled as supplied control flow), (iii) Native Bilinear Composition Cell trained on depth $\le 2$ and tested zero-shot on depth $3, 4$ and unseen `SEALED_PREDS`.
- **Resource Accounting:** $5{,}268$ trainable params ($21{,}072$ bytes FP32; $42{,}144$ bytes AdamW moments); per deliberation tick: $\approx 2(32\cdot 48 + 3\cdot 32\cdot 35 + 16\cdot 48) \approx 11{,}328$ FLOPs ($\approx 68\text{k}$ FLOPs for $K=6$ ticks — negligible vs. sequence encoding).

---

## 5. Problem 5 — Knowledge Amplification

### 5.1 Definitions and Assumptions

Let $\mathcal{B}_m = \{f_1, \dots, f_m\}$ be a persistent primitive bank of size $m$ stored in $\theta$, and let $\mathcal{T}$ be a future task distribution with task value $V(T)$ and full execution/discovery cost $\mathrm{Cost}(T; \mathcal{B})$. Define expected net utility:
$$U(\mathcal{B}; \mathcal{T}) := \mathbb{E}_{T \sim \mathcal{T}}\Big[\mathbf{1}[\text{solve}(T; \mathcal{B})] \cdot V(T) - \mathrm{Cost}(T; \mathcal{B})\Big].$$
When acquiring $f_{m+1}$ into $\mathcal{B}_{m+1} = \mathcal{B}_m \cup \{f_{m+1}\}$, decompose the net utility change into five exact terms:
$$\Delta U_{\text{net}} = \underbrace{\Delta_{\text{dir}}}_{\text{standalone } f_{m+1}} + \underbrace{\Delta_{\text{amp}}}_{\text{synergistic } f_{m+1} \bowtie \mathcal{B}_m} - \underbrace{\Delta_{\text{interf}}}_{\text{weight interference}} - \underbrace{\Delta_{\text{ret}}(m)}_{\text{retrieval dilution}} - \underbrace{\Delta_{\text{search}}(m)}_{\text{candidate branching}}.$$
**Knowledge amplification** occurs iff $\Delta_{\text{amp}} > 0$ **and** $\Delta U_{\text{net}} > \Delta_{\text{dir}}$ (i.e., $f_{m+1}$ raises the net utility contributed by $\mathcal{B}_m$ itself).

### 5.2 Exact Amplification Laws & The Retrieval Dilution Ceiling

**Theorem 5.1 (Semigroup Non-Commutativity & Observation-Complexity Amplification).**
1. *(Algebraic Synergy Law):* Let $\mathcal{R}_2(\mathcal{B}_m) = \{f_i \circ f_j : f_i, f_j \in \mathcal{B}_m\}$ be the depth-2 compositional reachability set. Adding $f_{m+1} \notin \mathcal{B}_m$ increases $|\mathcal{R}_2|$ by up to $2m + 1$ new functions; specifically, assuming distinctness of non-commuting products, every existing $f_i \in \mathcal{B}_m$ not in the centralizer $Z(f_{m+1}) = \{f : f \circ f_{m+1} = f_{m+1} \circ f\}$ yields **two** distinct new compositions ($f_{m+1}\circ f_i \neq f_i \circ f_{m+1}$), whereas each commuting $f_i \in Z(f_{m+1})$ yields at most one.
   - *Exact Affine Commutativity Criterion:* Two affine primitives $f_1(x) = a_1 x + b_1$ and $f_2(x) = a_2 x + b_2$ commute **if and only if**:
     $$(a_1 - 1)\, b_2 = (a_2 - 1)\, b_1$$
     (equivalently, both are pure translations $a_1 = a_2 = 1$, or they share the exact same fixed point $x^* = \frac{b_1}{1-a_1} = \frac{b_2}{1-a_2}$).  
     *Example (verified in `verify_theorems.py`):* `dax` $(2, 1)$ has $x^* = -1$; adding `fep` $(3, -1)$ ($x^* = 0.5$) is non-commuting (doubling depth-2 synergy), whereas adding $(4, 3)$ ($x^* = -1$) commutes with `dax`!
2. *(Sample-Efficiency Amplification):* Consider discovering an unknown composite rule $T = g \circ f_i$ where $f_i \in \mathcal{B}_m$ and $g \in \mathcal{G}$ (finite hypothesis class of size $|\mathcal{G}|$ with teaching/identifying dimension $d_{\mathcal{G}}$, versus monolithic full class $\mathcal{H}_{\text{full}}$ of dimension $d_{\text{full}}$). In the noiseless exact-verification regime over output alphabet $\mathcal{Y}$, the worst-case number of observations required to disambiguate $T$ using $\mathcal{B}_m$ satisfies:
   $$N_{\text{obs}}(\mathcal{B}_m) \le d_{\mathcal{G}} + \left\lceil \frac{\log_2(m |\mathcal{G}|)}{\log_2 |\mathcal{Y}|} \right\rceil \quad (\text{exact active splitting: } O(\log m + \log |\mathcal{G}|)),$$
   yielding positive observation-amplification gain whenever $N_{\text{obs}}(\mathcal{B}_m) < N_{\text{obs}}(\emptyset)$ and the hypothesis-search cost $O(m |\mathcal{G}|)$ remains below the saved observation tariff (matching G05 S07/Gap01 and NEON-B04!).

**Theorem 5.2 (Key-Value Retrieval Dilution Ceiling — Necessary Condition Against Knowledge Degradation).**  
*In a persistent memory holding $m$ unit keys $k_1, \dots, k_m \in S^{d_e - 1}$ with maximum off-target inner product $\rho_{\max} := \max_{i \neq j} \langle k_i, k_j \rangle < 1$ and softmax inverse temperature $\beta > 0$:*
1. *Exact worst-case attention leakage onto the $m-1$ non-target primitives when querying $q = k_{i^*}$ is bounded by:*
   $$\varepsilon_{\text{leak}}(m, \rho_{\max}, \beta) \le \frac{(m-1)\, e^{-\beta(1 - \rho_{\max})}}{1 + (m-1)\, e^{-\beta(1 - \rho_{\max})}}.$$
2. *To guarantee $\varepsilon_{\text{leak}} \le \varepsilon_{\text{tol}}$ (where $\varepsilon_{\text{tol}}(K)$ decays exponentially as $O(A^{-K})$ from Theorem 4.1(C4)), the memory capacity obeys the sharp ceiling:*
   $$m \le 1 + \frac{\varepsilon_{\text{tol}}}{1 - \varepsilon_{\text{tol}}}\, \exp\!\big(\beta(1 - \rho_{\max})\big).$$
   *For isotropic random/character-hashed keys (`CharTokenEmbedding` in `CCCRNet`), $\rho_{\max} = \Theta\!\left(\sqrt{\frac{\ln m}{d_e}}\right)$ by concentration on $S^{d_e - 1}$, so with **fixed** $\beta$, adding primitives beyond $m_{\max}$ triggers **retrieval-induced forgetting** ($\Delta_{\text{ret}}(m) > \Delta_{\text{amp}}$, turning $\Delta U_{\text{net}} < 0$!).*
3. *Necessary & Sufficient Remedy:* Sustaining $\Delta_{\text{ret}}(m) \to 0$ as $m$ grows requires either (a) adaptive temperature $\beta(m) \ge \frac{1}{1 - \rho_{\max}} \ln\!\frac{m - 1}{\varepsilon_{\text{tol}}}$, OR (b) **thresholded sparse / top-1 hard-margin retrieval** ($\alpha_j = 0$ whenever $\langle q, k_j \rangle < \tau_{\text{sim}}$ with $\rho_{\max} < \tau_{\text{sim}} < 1$).

*Proof.* At $q = k_{i^*}$, target logit is $\beta \cdot 1 = \beta$ and each of the $m-1$ distractors has logit $\le \beta \rho_{\max}$. Therefore $\sum_{j \neq i^*} w_j = \frac{\sum_{j \neq i^*} e^{\beta \langle k_{i^*}, k_j \rangle}}{e^\beta + \sum_{j \neq i^*} e^{\beta \langle k_{i^*}, k_j \rangle}} \le \frac{(m-1) e^{\beta \rho_{\max}}}{e^\beta + (m-1) e^{\beta \rho_{\max}}}$. Rearranging for $m$ gives (2). If $\langle q, k_j \rangle < \tau_{\text{sim}}$ is masked to $-\infty$, all distractors receive exact weight $0$ provided $\rho_{\max} < \tau_{\text{sim}} < 1$. $\square$

### 5.3 Minimal Construction, Predictions, Controls & Resource Accounting

- **Minimal Construction (Thresholded Sparse Primitive Retrieval):** Modify `NeuralMathSubspace` / Bilinear Composition Cell retrieval to apply $\text{mask}_j = \mathbf{1}[\langle \hat{q}, \hat{k}_j \rangle > \tau_{\text{sim}}]$ ($\tau_{\text{sim}} = 0.75$ for $d_e = 48$, where random hash pairs have $\sigma \approx 1/\sqrt{48} \approx 0.144$) + adaptive $\beta(m) = \beta_0 + 2 \ln(\max(m, 2))$ ($0$ extra parameters!).
- **Falsifiable Predictions:**
  - **P5.1 (Non-Commuting Amplification):** Expanding `prim_mem` from 4 primitives to 8 using *non-commuting* fixed-point affine rules strictly increases held-out compositional reachability and reduces few-shot discovery observations on composite tasks compared to adding 4 *commuting* (same-fixed-point) rules of identical parameter magnitude.
  - **P5.2 (Dilution Phase Transition):** Populating `prim_mem` from $m = 4 \to 8 \to 16 \to 32 \to 64$ with fixed soft $\beta = 8$ causes depth-3 exact accuracy to degrade monotonically (retrieval-induced forgetting), whereas Theorem 5.2's thresholded sparse retrieval maintains $\approx 100\%$ accuracy up to the Welch-bound collision limit $\rho_{\max} < \tau_{\text{sim}}$.
- **Matched Controls:** Frozen bank $\mathcal{B}_4$ vs. growing bank $\mathcal{B}_4 \to \mathcal{B}_{16}$ (non-commuting) vs. growing bank $\mathcal{B}_4 \to \mathcal{B}_{16}$ (commuting) vs. fixed-$\beta$ soft retrieval vs. thresholded sparse retrieval; identical discovery algorithm and observation budget on both frozen and growing arms (following G05 Gap01 discipline).
- **Resource Accounting:** Per-query retrieval scales as $O(m d_e)$ FLOPs ($0$ extra params; storage $m(d_e + 3)$ floats $= 204m$ bytes FP32). Discovery search cost $C_{\text{search}}(m)$ must be explicitly billed against observation savings!

---

## 6. Problem 6 — Developmental Prediction

### 6.1 Definitions and Assumptions

Given current persistent parameters $\theta_0 \in \mathbb{R}^P$, an admissible parameter subspace $\mathcal{S} \subseteq \mathbb{R}^P$, a target distinction residual $D(\theta)$ with loss $L_D(\theta)$, and an incumbent invariant vector $K(\theta) \in \mathbb{R}^{n_K}$ (e.g., margins/logits on incumbent tasks), define Jacobians $J_D = \nabla_\theta D(\theta_0)$, $J_K = \nabla_\theta K(\theta_0)$, and gradient $g_D = \nabla_\theta L_D(\theta_0)$. Assume $L_D$ and $K$ have locally bounded Hessians $\|H_D\| \le L_D$, $\|H_K\| \le L_K$ on the ball $B(\theta_0, \epsilon_{\max})$.

### 6.2 Necessary & Sufficient Local Reachability and Cross-Context Coherence Theorems

**Theorem 6.1 (Null-Space Reachability & Certified Second-Order Trust-Region Prediction).**  
*Let $P_{\mathcal{N}} := P_{\ker(J_K) \cap \mathcal{S}}$ be the orthogonal projector onto the invariant-preserving admissible subspace (in metric $M_t$). Then:*
1. *(Exact Infinitesimal Safe Feasibility — Necessary & Sufficient):* There exists $\delta \in \mathcal{S}$ that strictly lowers $L_D$ to first order while holding incumbent drift $\|K(\theta_0 + \delta) - K(\theta_0)\|_2 = O(\|\delta\|^2)$ **if and only if**:
   $$P_{\mathcal{N}} g_D \neq 0.$$
   The exact maximum first-order target reduction at step radius $\|\delta\|_{M_t} \le \epsilon$ is $\Delta_{\max}^{(1)}(\epsilon) = \epsilon\, \|P_{\mathcal{N}}^{M_t} g_D\|_{M_t^{-1}}$.
2. *(Pre-Execution Certified Safe Step Bound):* For any step $\delta \in \ker(J_K) \cap \mathcal{S}$ with $\|\delta\|_2 = \epsilon$ and directional descent $d := -\langle g_D, \delta / \epsilon \rangle > 0$:
   $$L_D(\theta_0 + \delta) - L_D(\theta_0) \le -\epsilon d + \frac{L_D}{2} \epsilon^2, \qquad \|K(\theta_0 + \delta) - K(\theta_0)\|_2 \le \frac{L_K}{2} \epsilon^2.$$
   Hence strict improvement with guaranteed incumbent drift $\le \tau_K$ is **provably certified before execution** whenever $0 < \epsilon < \min\!\left(\frac{2d}{L_D},\, \sqrt{\frac{2\tau_K}{L_K}}\right)$.

**Theorem 6.2 (Cross-Context Coherence — Why Within-Panel Prediction Fails Out-of-Panel, Explaining G05 S15).**  
*Let acquisition contexts $i = 1, \dots, m$ be drawn i.i.d. from a context distribution $\mathcal{P}_{\text{ctx}}$ with per-context target gradients $g_i|_{\mathcal{S}} \in \mathcal{S}$. Define the **Cross-Context Gradient Coherence**:*
$$\rho_{\text{cc}}(\mathcal{S}) := \frac{\mathbb{E}_{i \neq j}[\langle g_i|_{\mathcal{S}},\, g_j|_{\mathcal{S}} \rangle]}{\mathbb{E}_i[\|g_i|_{\mathcal{S}}\|_2^2]} \in [-1, 1].$$
1. *For the empirical mean gradient $\hat{g} = \frac{1}{m}\sum_{i=1}^m g_i|_{\mathcal{S}}$, the expected first-order directional derivative on an independent held-out context $g_{\text{test}}|_{\mathcal{S}}$ is:*
   $$\mathbb{E}\big[\langle g_{\text{test}}|_{\mathcal{S}},\, \hat{g} \rangle\big] = \rho_{\text{cc}}(\mathcal{S}) \cdot \mathbb{E}\big[\|g_i|_{\mathcal{S}}\|_2^2\big].$$
   *Consequently, **$\rho_{\text{cc}}(\mathcal{S}) > 0$ is a necessary condition** for any linear combination of training-context gradients in $\mathcal{S}$ to generalize positively in expectation at first order! When $\rho_{\text{cc}}(\mathcal{S}) \le 0$ (as in G05 S15's mature sign-folded heads where $\hat{\rho}_{\text{cc}} \approx -0.072$), every local gradient step in $\mathcal{S}$ is predicted to fail generalization before execution — only expanding $\mathcal{S}$ or performing structural reorganization can succeed.*
2. *(Unbiased $O(m)$-Cost Preflight Estimator):* Given $m$ per-context gradients $g_1, \dots, g_m$ (computed without trial updates!), the exact unbiased $U$-statistic estimator of $\rho_{\text{cc}}(\mathcal{S})$ is computable in **linear time** $O(m |\mathcal{S}|)$ via the polarization identity:
   $$\hat{\rho}_{\text{cc}}(\mathcal{S}) = \frac{\big\|\sum_{i=1}^m g_i|_{\mathcal{S}}\big\|_2^2 - \sum_{i=1}^m \|g_i|_{\mathcal{S}}\|_2^2}{(m - 1) \sum_{i=1}^m \|g_i|_{\mathcal{S}}\|_2^2}.$$
   *(Verified in `verify_theorems.py`: recovers $\rho_{\text{true}} = 0.25$ as $\hat{\rho}_{\text{cc}} = 0.25003$ with zero $O(m^2)$ pairwise loops!)*

**Proposition 6.3 (Validation-Selection Overfitting Guard for Repeated Supervisory Branching).**  
In `run_exp_ab.py` (lines 129–226), `B5_adaptive_dev` evaluates $B$ candidate branches across $T_{\text{sup}}$ supervisory checkpoints on a fixed validation set `val_ds` of size $n_{\text{val}} = 150$, accepting whenever `cand_exact >= ctrl_exact`. By Hoeffding's inequality and a union bound over $B T_{\text{sup}}$ tests, the false-promotion optimism bias is bounded by $\sqrt{\frac{\ln(2 B T_{\text{sup}} / \delta)}{2 n_{\text{val}}}}$ (for $B=2, T_{\text{sup}}=4, n_{\text{val}}=150, \delta=0.05$: $\Delta_{\text{min}} \approx 0.138$!). Accepting ties (`>=`) without a calibrated margin (or fresh diagnostic split) risks selecting noise while paying $60$ extra updates per checkpoint!

### 6.3 Minimal Construction, Predictions, Controls & Resource Accounting

- **Minimal Construction (Zero-Rollout Preflight Predictor):** Before spawning GLM 5.4's 30-update candidate/control trial branches, compute on $m = 8$ disjoint `dev_diag` mini-contexts:
  1. Unbiased coherence $\hat{\rho}_{\text{cc}}(\mathcal{S})$ for each candidate intervention subspace $\mathcal{S}$ (e.g., mode weights vs. shared gates vs. full network),
  2. Null-space projection ratio $\eta_{\text{safe}} = \|P_{\ker(J_K)} \hat{g}\|_2 / \|\hat{g}\|_2$ (approximated with top-$r_K$ incumbent gradient directions, $r_K = 4$),
  3. **Preflight Decision Rule:** Abstain from local gradient intervention (spending $0$ trial updates!) whenever $\hat{\rho}_{\text{cc}}(\mathcal{S}) \le \tau_{\text{coh}}$ (e.g., $0.05$); escalate to structural re-basing (Theorem 3.1a) or slot reclamation (Theorem 7.3) instead.
- **Falsifiable Predictions:**
  - **P6.1:** Across `CCCRNet` checkpoints (steps 100, 200, 300, 400) and parameter groups (`mode_U/V`, `res_gate`, `mem_ctrl`, `z_router`), the preflight score $\hat{\rho}_{\text{cc}}(\mathcal{S}) \cdot \eta_{\text{safe}}$ achieves strictly higher Spearman rank correlation with *held-out* `val_select` 30-step improvement than (a) raw gradient norm, (b) activation-patching hit rate (G05 S15), or (c) `run_exp_ab.py`'s scalar `grad_cos` rule.
  - **P6.2:** Replacing blind 60-update trial branching at every 100-step checkpoint with the preflight gate saves $\ge 50\%$ of supervisory updates while matching or exceeding `B5_adaptive_dev` on `sealed_qual`.
- **Matched Controls:** (i) Unsupervised `B4_learned_ccsr` given the **entire** diagnostic+intervention update budget as ordinary AdamW updates (crucial G05 Gap02/S15 control!), (ii) `B5_adaptive_dev` with heuristic 60-update branching, (iii) Preflight-gated `B5_preflight` using Theorem 6.1–6.2 + Proposition 6.3 calibrated acceptance.
- **Resource Accounting:** Computing $\hat{\rho}_{\text{cc}}$ over $m=8$ mini-contexts costs $8$ mini-batch backward passes ($\approx 1$ full-batch backward pass, vs. $60$ updates $= 60\times$ cheaper than `run_exp_ab.py`'s trial branching!), $0$ extra parameters, $O(P)$ transient buffer during the preflight check only.

---

## 7. Problem 7 — Renewable Developmental Freedom

### 7.1 Definitions and Assumptions

A finite persistent network has fixed parameter budget $P$ (e.g. $R$ modes of rank $k$ in `CCCRNet`, or $W$ hidden ReLU units in a transformer MLP). After acquiring tasks $T_1, \dots, T_n$, **capacity saturation** occurs when all units/ranks have nonzero incumbent load. **Renewable developmental freedom** is the ability to compress/reorganize $\theta$ to free $\Delta W > 0$ reusable units/ranks for task $T_{n+1}$ while:
1. Preserving incumbent competence on the **entire** incumbent domain $\mathcal{D}_{\text{inc}}$ (including rare nuisance contexts that broke CDC-C12's sample-based 15-slot retirement!), and
2. Ensuring the reclaimed units possess **nonzero gradient** and clean optimizer dynamics for acquiring $T_{n+1}$.

### 7.2 Exact Reclamation, Rare-Context-Proof Bounds, and Safe Reactivation Theorems

**Theorem 7.1 (Exact Zero-Drift Global Reclamation — ReLU Hyperplane Folding, Unifying NEON-C03/C04).**  
*In a 1-hidden-layer ReLU block $f(x) = L x + c + \sum_{j=1}^W w_{2,j} \mathrm{ReLU}(w_{1,j}^\top x + b_{1,j})$ over all $\mathbb{R}^d$, unit $j$ can be removed with identically zero functional drift across all $\mathbb{R}^d$ (including every unseen nuisance context) **if and only if** either $w_{2,j} = 0$, $w_{1,j} = 0$ (folded into $c$), or its hyperplane $H_j = \{w_{1,j}^\top x + b_{1,j} = 0\}$ coincides with another unit $H_i$ ($w_{1,j} = \alpha w_{1,i}, b_{1,j} = \alpha b_{1,i}$):*
- *Positive-ray fold ($\alpha > 0$):* $w_{2,i} \leftarrow w_{2,i} + \alpha w_{2,j}$; zero out unit $j$ (no skip required).
- *Antipodal fold ($\alpha < 0$):* via $\mathrm{ReLU}(-z) = \mathrm{ReLU}(z) - z$, update $w_{2,i} \leftarrow w_{2,i} + |\alpha| w_{2,j}$, $L \leftarrow L - |\alpha| w_{2,j} w_{1,i}^\top$, $c \leftarrow c - |\alpha| b_{1,i} w_{2,j}$; zero out unit $j$ (verified to `9.95e-14` in `verify_theorems.py`).  
*With unrestricted affine skip $L$, exact globally reclaimable freedom is $\Delta W_{\text{exact}} = W - |\{H : P_H + N_H \neq 0\}|$.*

**Theorem 7.2 (Rare-Context-Proof Global Margin Certificate for `CCCRNet` Mode Compression).**  
*Why did CDC-C12's sample-inactive retirement fail on 4/8,448 rare nuisance contexts? Because sample inactivity ($\max_{x \in \hat{\mathcal{D}}} |\phi_j(x)| = 0$) provides ZERO bound on $\sup_{x \in \mathcal{D}_{\text{inc}} \setminus \hat{\mathcal{D}}} |\phi_j(x)|$!*  
*In `CCCRNet`, mode $r$ computes $\Delta_r(u) = U_r \tanh(V_r u) + b_{U,r}$ with $U_r \in \mathbb{R}^{d_h \times k}$. Because $|\tanh(\cdot)| \le 1$ coordinatewise **everywhere on $\mathbb{R}^{d_{\text{in}}}$**, truncating $U_r$ to $\tilde{U}_r$ (either by pruning columns $S_{\text{prune}}$ or truncating singular values $\sigma_{k'+1}, \dots, \sigma_k$) obeys the **domain-independent universal perturbation bound**:*
$$\sup_{u \in \mathbb{R}^{d_{\text{in}}}} \|\tilde{\Delta}_r(u) - \Delta_r(u)\|_2 \le \begin{cases} \displaystyle\sum_{j \in S_{\text{prune}}} \|u_{r,j}\|_2 & \text{(column pruning)}, \\[10pt] \sigma_{k'+1}(U_r)\, \sqrt{k} & \text{(rank-$k'$ SVD truncation)}. \end{cases}$$
*Consequently, if downstream sequence-to-logit sensitivity is bounded by $L_{\text{seq}}$ and incumbent classification margin satisfies $\gamma_{\min} = \inf_{x \in \mathcal{D}_{\text{inc}}} \gamma(x) > 0$, every incumbent decision — including on unvisited rare nuisance contexts — is **provably preserved** whenever $L_{\text{seq}} \cdot \sup_u \|\tilde{\Delta}_r(u) - \Delta_r(u)\|_2 < \frac{\gamma_{\min}}{2}$!*  
*(Verified against $10{,}000$ adversarial $\{-1, +1\}^k$ vectors in `verify_theorems.py`: max adversarial perturbation `0.00316` $\le$ universal bound `0.00424`!)*

**Theorem 7.3 (Doubly-Zeroed Deadlock, Safe Asymmetric Reactivation & Finite-Capacity Conservation Law).**
1. *(Zero-Gradient Deadlock — Extending NEON-C03 C10):* Retiring a rank-$1$ mode factor $(u_{r,j}, v_{r,j})$ by setting $u_{r,j} = 0$ and $v_{r,j} = 0$ creates a strict zero-gradient trap: $\nabla_{u_{r,j}} L = g_{\Delta_r} \tanh(0) = 0$ and $\nabla_{v_{r,j}} L = (g_{\Delta_r}^\top 0) \operatorname{sech}^2(0)\, u = 0$. SGD and AdamW can **never** reactivate it (verified: `grad_norm = 0.0` in `verify_theorems.py`).
2. *(Necessary & Sufficient Zero-Perturbation Reactivation):* Re-initializing a reclaimed rank-$1$ slot with **zero outgoing weight** $u_{r,j} = 0$, **nonzero incoming weight** $v_{r,j} \neq 0$ (e.g. aligned to the top singular vector of the new task's input residual, or isotropic unit norm), **and** resetting its AdamW moment states $(m, v) \leftarrow (0, 0)$ guarantees:
   - Exact $0.0$ output perturbation at step $0$ (verified: `output_pert = 0.0`),
   - Generic nonzero gradient $\nabla_{u_{r,j}} L = g_{\Delta_r} \tanh(v_{r,j}^\top u) \neq 0$ at step $0$ (verified: `grad_u_norm = 8.492`), unlocking $\nabla_{v_{r,j}} L \neq 0$ at step $1$.
3. *(Finite-Capacity Conservation Law):* In a network of fixed capacity $P$ facing a sequence of $T$ tasks with joint representational complexity (minimum required rank/kink count) $r(\bigcup_{t=1}^T \{f_t\})$, infinite/sustained renewable freedom is achievable **if and only if** the task stream exhibits **bounded union complexity** $\sup_T r(\bigcup_{t=1}^T \{f_t\}) \le P_{\text{eff}}$ (i.e., new tasks compress into shared latent factors or compositional reuse of existing primitives rather than independent incompressible orthogonal maps).

### 7.3 Minimal Construction, Predictions, Controls & Resource Accounting

- **Minimal Construction (Certified Mode-Rank Reclamation Cycle for `CCCRNet`):**
  1. Measure each mode $r$'s column norms $\|u_{r,j}\|_2$ (and singular spectrum of $U_r$) plus empirical margin $\hat{\gamma}_{\min}$ on `dev_diag` (with conservative safety factor $0.25$).
  2. Certify and retire columns $j$ with $\sum_{j \in S} \|u_{r,j}\|_2 < \frac{\hat{\gamma}_{\min}}{8 L_{\text{seq}}}$ (or apply exact rank-consolidating low-rank distillation on $U_r$ when its effective rank $r_{\text{eff}} < k$).
  3. Reactivate reclaimed columns for the new task via Theorem 7.3's **asymmetric zero-perturbation initialization** ($u_{r,j} = 0, \|v_{r,j}\|_2 = 1$, AdamW moments zeroed ONLY on those indices) while freezing or Metric-PCGrad-protecting incumbent columns.
- **Falsifiable Predictions:**
  - **P7.1:** Under fixed $P$ (saturated `CCCRNet` with $R=4, k=18$), retiring slots via Theorem 7.2's global bound + Theorem 7.3 asymmetric reactivation acquires a 7th held-out conversational/math task family with $\ge 98\%$ retention on rare/adversarial `sealed_qual` slices, whereas sample-inactivity pruning (CDC-C12 style) suffers rare-context regressions and doubly-zeroed retirement achieves $0\%$ gradient uptake on the reclaimed slots.
  - **P7.2:** Failing to reset AdamW second moments (`exp_avg_sq`) on reactivated columns slows initial acquisition speed relative to moment-isolated reactivation by the ratio of stale vs. fresh $\sqrt{\hat{v}_t}$.
- **Matched Controls:** (i) Saturated `CCCRNet` with no reclamation (unrestricted AdamW), (ii) Doubly-zeroed retirement (deadlock control), (iii) Sample-inactivity pruning without global bound, (iv) Certified global-bound reclamation + asymmetric zero-perturbation reactivation + optimizer-moment isolation.
- **Resource Accounting:** SVD of four $80 \times 18$ matrices costs $\approx 4 \times 80 \cdot 18^2 \approx 1.04 \times 10^5$ FLOPs ($< 0.01\%$ of one update); $0$ added parameters (strictly fixed $P$!); exact optimizer-state bytes unchanged.

---

## 8. Problem 8 — Recursive Developmental Improvement

### 8.1 Definitions and Assumptions

Let a **developmental operator** be a triple $\mathcal{D}_k = (\mathcal{A}_k, \mathcal{O}_k, \mathcal{V}_k)$ comprising:
- Acquisition policy $\mathcal{A}_k$ (data/query selection, optimization/surgery rule, preflight predictor),
- Organization policy $\mathcal{O}_k$ (basis re-basing, compression/reclamation),
- Verification operator $\mathcal{V}_k$ (accept/rollback guard with false-accept rate $\alpha_{\text{FA}}(\mathcal{V}_k)$ and retention rate $\pi_{\text{ret}}(\mathcal{V}_k)$).

A **meta-modification** $\mathcal{D}_k \to \mathcal{D}_{k+1}$ incurs total one-time fixed meta-cost
$$F_k = C_{\text{propose}}(\mathcal{D}_{k+1}) + C_{\text{failed-proposals}, k} + C_{\text{audit}}(\mathcal{D}_{k+1}).$$
On any prospectively drawn task $T \sim \mathcal{T}_k$, the complete per-task lifecycle expenditure is:
$$J(\mathcal{D}; T) = C_{\text{acq}}(\mathcal{D}, T) + C_{\text{org}}(\mathcal{D}, T) + C_{\text{ver}}(\mathcal{D}, T) + \mathbb{E}[C_{\text{fail/rollback}}(\mathcal{D}, T)].$$
Define expected per-task lifecycle cost $J_k := \mathbb{E}_{T \sim \mathcal{T}_k}[J(\mathcal{D}_k; T)]$ and true marginal per-task savings $\delta_k := J_k - J_{k+1}$.

### 8.2 Necessary & Sufficient Conditions, Diminishing-Returns Ceiling, and Compounding Mechanisms

**Theorem 8.1 (Exact Necessary & Sufficient Conditions for Certified One-Step Meta-Improvement).**  
*Over a prospective horizon of $N_k$ independent held-out tasks drawn from $\mathcal{T}_k$, the transition $\mathcal{D}_k \to \mathcal{D}_{k+1}$ achieves genuine, non-mirage developmental improvement **if and only if** all three conditions hold simultaneously:*
1. **(R1 — Verification Soundness Non-Erosion):** Evaluated under an **independently locked verifier** $\mathcal{V}_{\text{lock}}$ (never modifiable by the meta-operator!), $\alpha_{\text{FA}}(\mathcal{V}_{k+1}) \le \alpha_{\max}$ and $\pi_{\text{ret}}(\mathcal{D}_{k+1}) \ge \pi_{\min}$.
2. **(R2 — Positive Prospective Marginal Savings):** $\delta_k = \mathbb{E}_{T \sim \mathcal{T}_k}[J(\mathcal{D}_k; T) - J(\mathcal{D}_{k+1}; T)] > 0$ on tasks strictly disjoint from the meta-development set used to invent/select $\mathcal{D}_{k+1}$.
3. **(R3 — Full-Lifecycle Amortization Break-Even):**
   $$N_k > N_k^* := \left\lfloor \frac{F_k}{\delta_k} \right\rfloor \quad \Longleftrightarrow \quad G_k := N_k \delta_k - F_k > 0.$$

**Theorem 8.2 (Multi-Step Recursive Termination Ceiling & Conditions for Compounding Second-Order Improvement).**  
*Consider a chain of certified meta-modifications $\mathcal{D}_0 \to \mathcal{D}_1 \to \dots \to \mathcal{D}_L$ on a task distribution with an irreducible information-theoretic / verification lower bound $J(\mathcal{D}; T) \ge J_{\inf} > 0$ (e.g., minimum observations to distinguish hypotheses plus mandatory audit cost).*
1. *(Inevitable Finite Termination Under Fixed Floor & Bounded Horizon):* If $F_k \ge F_{\min} > 0$ and $N_k \le N_{\max}$ for all $k$, then since $\sum_{k=0}^{L-1} \delta_k = J_0 - J_L \le J_0 - J_{\inf}$ and every step requires $\delta_k > F_k / N_k \ge F_{\min} / N_{\max}$, recursive improvement **must terminate** in at most:
   $$L_{\max} \le \left\lfloor \frac{N_{\max}(J_0 - J_{\inf})}{F_{\min}} \right\rfloor \text{ generations.}$$
   *(Verified in `verify_theorems.py`: $J_0=100, J_{\inf}=10, F_{\min}=300, N_{\max}=50 \implies L_{\max} = 15$.)*
2. *(Necessary & Sufficient Structural Routes to Compounding Improvement):* Sustaining or accelerating recursive gain ($N_{k+1}^* < N_k^*$ or unbounded $L$) requires breaking at least one hypothesis of (1) via one of three exact mathematical levers:
   - **(L-A) Lowering Meta-Cost $F_{k+1} < F_k$ via Transferable Preflight Certificates:** Replacing empirical trial rollouts ($O(T_{\text{trial}})$ updates per proposal) with $O(1)$ algebraic/tangent preflight screens (Theorem 6.2 coherence $\hat{\rho}_{\text{cc}}$, NEON-C04 persistent Burnside/macro certificates).
   - **(L-B) Lowering the Verification Floor $J_{\inf}$ via Certified Structural Verifiers:** Replacing $O(|\mathcal{D}_{\text{inc}}|)$ empirical grid audits with $O(d_h k)$ Lipschitz/margin certificates (Theorem 7.2) that remain sound under $\mathcal{V}_{\text{lock}}$.
   - **(L-C) Expanding Effective Horizon $N_{k+1} > N_k$ via Compositional Knowledge Amplification:** Acquiring non-commuting compositional primitives (Theorem 5.1) so each meta-improvement amortizes across a combinatorially growing downstream task family rather than a fixed task pool.

**Counterexample 8.1 (Two Self-Deception Mirages — Formalizing CDC-C12 and NEON-C05).**
1. *(Verification-Erosion Mirage):* Shrinking $\mathcal{V}_{k+1}$'s audit set by $4\times$ reduces $C_{\text{ver}}$ by $75\%$ ($\delta_k > 0$), yet violates (R1) by raising $\alpha_{\text{FA}}$ on rare nuisance contexts (as observed in CDC-C12's 15-slot retirement).
2. *(Meta-Overfit Mirage):* Selecting $\mathcal{D}_{k+1}$ from $B$ code/hyperparameter rewrites on earlier families yields positive in-sample gain $\hat{\delta}_{\text{meta}} > 0$ while true held-family gain is $\delta_k < 0$ (exact formalization of CDC-C12's packed radix-13 rewrite, which was faster on early families `.3186s vs .3925s` yet $30.1\%$ slower on held-out families `.1615s vs .1241s`!).

### 8.3 Minimal Construction, Predictions, Controls & Resource Accounting

- **Minimal Construction (Three-Level Certified Meta-Loop for `CCCRNet`):**
  - $\mathcal{D}_0$: `B5_adaptive_dev` (blind 60-update trial branching every 100 steps, Euclidean PCGrad, Frobenius orthogonality, full `val_ds` evaluation).
  - $\mathcal{D}_1$ (Level-1 Organization/Acquisition Upgrade): Replace with `EquivariantCCCRNet` + AGOP basis discovery (Thm 3.1a/b) + Block-Gram $\mathcal{L}_{\text{col-orth}}$ + Metric-PCGrad (Thm 2.1/2.2).
  - $\mathcal{D}_2$ (Level-2 Meta-Cost & Verification Upgrade): Replace 60-update trial branches with Theorem 6.2 $\hat{\rho}_{\text{cc}}$ preflight filter (targeting lever L-A, reducing $F_k$ and $C_{\text{acq}}$) + Theorem 7.2 global margin certificate for slot reclamation (targeting lever L-B, reducing $C_{\text{ver}}$), gated by an **immutable locked verifier** $\mathcal{V}_{\text{lock}}$ (`sealed_qual`, never inspected during $\mathcal{D}_0 \to \mathcal{D}_1 \to \mathcal{D}_2$ design).
- **Falsifiable Predictions:**
  - **P8.1:** $\mathcal{D}_2$ achieves strictly lower total lifecycle updates $J_2 < J_1 < J_0$ on prospectively generated unseen task families (e.g., new compositional/entity domains disjoint from `exp_ab`), with $\alpha_{\text{FA}}(\mathcal{V}_{\text{lock}}) = 0$, AND explicitly reports the empirical break-even horizon $\hat{N}^* = \lceil F_k / \hat{\delta}_k \rceil$.
  - **P8.2 (Falsification Criterion):** If $\hat{\delta}_k \le 0$ on prospectively held families, or if total cost including $F_k$ fails to beat matched fixed-budget AdamW over the declared horizon $N$, **reject** the recursive-improvement claim cleanly!
- **Matched Controls:** (i) Fixed $\mathcal{D}_0$ baseline, (ii) Plain AdamW given the entire lifecycle FLOP/update budget (including $F_k$!), (iii) Ablated $\mathcal{D}_2$ without $\mathcal{V}_{\text{lock}}$ (verifying whether verification erosion occurs when the guard is relaxed).
- **Resource Accounting:** Full lifecycle ledger charging $F_k$ (every failed proposal, diagnostic pass, eigendecomposition, and audit) + $\sum_{t=1}^{N} (C_{\text{acq}} + C_{\text{org}} + C_{\text{ver}} + C_{\text{fail}})$ in both counted updates AND wall-clock CPU seconds!

---

## 9. Master Mathematical & Evidentiary Summary Table

| Problem | Core Theorem / Discovery | Necessary & Sufficient? | Key Counterexample / Limitation | Algebraic Verification (`verify_theorems.py`) |
| --- | --- | --- | --- | --- |
| **1. Accessibility** | Thm 1.1 (Path-Integrated Consumer Projection + 3-Factor O1/O2/O3) & Lem 1.2 (LayerNorm Prefix Flooding) | Exact N&S in path-integrated form; exact product formula for orthogonal LN flooding | CE 1.1: `diagnostics.py` $h$-probe gives O2 false positives & workspace false negatives | Exact (`err = 2.08e-17`, O2 margin `= 0.0`) |
| **2. Specialization** | Thm 2.1 (CP-Rank & $U_r^\top U_s = 0$) & Thm 2.2 (Metric-PCGrad + Momentum Non-Interference) | Exact N&S for bilinear CP-rank, column orthogonality, and $M_t^{-1}$ first-order non-interference | CE 2.1: Frobenius `orthogonality_loss = 0` with $100\%$ subspace overlap; CE 2.2: Euclidean PCGrad + AdamW harms $L_{\text{val}}$ (`+9.0`) | Exact (`frob=0`, `col=1.414`, `euc=+9.0`, `metric=-6.7e-16`) |
| **3. Geometry** | Thm 3.1a (AGOP Generalized Eigen-Geometry) & Thm 3.1b (RMSNorm + Scalar-Gate $O(d_h)$-Equivariance) | Exact N&S for orthogonal block recovery & exact $O(d_h)$-equivariance of norm/gate | `LayerNorm` fails $O(d_h)$ (`err=1.425`); `CCCRNet` `geom_proj` on `delta_h` breaks function preservation | Exact (`subspace_err = 1.64e-15`, `rmsnorm_err = 3.80e-16`) |
| **4. Composition** | Thm 4.1 (C1 Carrier Endomorphism, C2 Key Dispatch, C3 Control Isolation, C4 Tight Error Bound) | Exact N&S for depth-$K$ closure on $\mathcal{G}(\mathcal{F})$ + tight worst-case error formula | CE 4.1: Token-to-logit carrier mismatch blocks closure at $100\%$ L3 accuracy; soft leakage blows up as $A^K$ | Exact (`bound_diff = 2.45e-13`; cell `= 5,268` params) |
| **5. Amplification** | Thm 5.1 (Affine Non-Commutativity $(a_1-1)b_2 \neq (a_2-1)b_1$) & Thm 5.2 (Retrieval Dilution Ceiling) | Exact N&S for affine commutativity; exact ceiling for fixed-$\beta$ soft retrieval | Fixed-$\beta$ soft memory causes retrieval-induced forgetting beyond $m_{\max}$ | Exact (`semigroup=True`, $\beta_{\min}(K=4,M=16) = 22.69$) |
| **6. Prediction** | Thm 6.1 (Null-Space Feasibility & Trust-Region Certificate) & Thm 6.2 (Cross-Context Coherence $\hat{\rho}_{\text{cc}}$) | Exact N&S for infinitesimal safe gain; $\rho_{\text{cc}} > 0$ necessary for linear generalization | Explains G05 S15 failure ($\rho_{\text{cc}} < 0$); Prop 6.3 quantifies `val_select` peeking bias (`0.138`) | Exact (`drift=6.1e-17`, `rho_hat=0.25003`) |
| **7. Renewable Freedom** | Thm 7.1 (Exact Antipodal ReLU Fold), Thm 7.2 (Global `tanh`-SVD Margin Bound), Thm 7.3 (Safe Asymmetric Reactivation) | Exact N&S for 1-layer ReLU global redundancy & zero-perturbation reactivation; sufficient global bound for `tanh` | Explains CDC-C12 rare-context failure; doubly-zeroed slot is a strict `0.0`-gradient trap | Exact (`fold_err=9.9e-14`, `adv_pert=0.00316 <= 0.00424`, `asym_pert=0`) |
| **8. Recursive Improvement** | Thm 8.1 (Soundness + Prospective Gain + Break-Even $N > \lfloor F_k/\delta_k \rfloor$) & Thm 8.2 (Finite Ceiling & 3 Compounding Levers) | Exact N&S for 1-step genuine improvement; exact upper bound $L_{\max}$ under fixed $J_{\inf}, F_{\min}, N_{\max}$ | CE 8.1: Verification-erosion mirage & CDC-C12 meta-overfit mirage | Exact (`L_max = 15` witness) |

---

## 10. Concrete Experimental Translation for GLM 5.4 (`CCCRNet` / `CanonicalCCCRNet`) `[PROSPECTIVE — NOT EXECUTED]`

Every experiment below targets GLM 5.4's existing codebase (`research/cie_glm01/`) within its $\le 100{,}000$ stored-parameter budget, strictly separating `train`, `dev_diag`, `val_select`, and `sealed_qual`, and using `src/accounting.py`'s `ResourceLedger`. **None of M1–M8 has been executed yet.**

### Experiment M1 — Prefix-Flooding Law & NCPA Diagnostics (Problem 1)
- **Target files:** `research/cie_glm01/src/diagnostics.py`, `src/model.py`.
- **Implementation:** Add `measure_ncpa(model, examples, vocab)` computing $\mathrm{NCPA}(x, x')$ across $(h_{t^*}, m_{t^*}, z_{t^*})$ plus transport survival $\rho_{\text{trans}}(L)$ as a function of prefix length $L \in \{1, 2, 4, 8\}$ (append harmless syntactic padding phrases in a controlled diagnostic variant of `ownership`/`correction`). Add a matched control arm `B1_split_rmsnorm` (same parameter count as `B1_conventional`, splitting $h$ into two independently normalized 40-dim lanes).
- **Falsifiable Check:** Confirm Lemma 1.2's log-linear decay on `B1_conventional`, flat $\rho_{\text{trans}}(L)$ on `B4_learned_ccsr`, and strictly higher `value_accuracy` on `B1_split_rmsnorm` vs `B1_conventional`.

### Experiment M2 — Block-Gram Column-Space Orthogonality & Metric-PCGrad (Problem 2)
- **Target files:** `research/cie_glm01/src/model.py` (`orthogonality_loss`), `src/train_utils.py` (`train_step`).
- **Implementation:**
  1. Replace `orthogonality_loss()` (lines 498–504) with normalized block-Gram penalty $\frac{1}{R(R-1)} \sum_{r \neq s} \|\tilde{U}_r^\top \tilde{U}_s\|_F^2$.
  2. In `train_step()` (lines 168–188), extract AdamW's `exp_avg_sq` buffer $v_t$ to form $M_t^{-1} = (\sqrt{v_t / (1-\beta_2^t)} + \epsilon)^{-1}$ and project $g_{\text{pref}}$ in the $M_t^{-1}$ inner product (Theorem 2.2), plus a variant projecting the post-momentum buffer $m_t$.
- **Matched Controls:** 4-arm ablation on identical seeds `{101, 202, 303}`: (a) baseline `B4` (Frobenius + Euclidean PCGrad), (b) Block-Gram + Euclidean PCGrad, (c) Block-Gram + Metric-PCGrad, (d) FLOP-matched plain AdamW (converting PCGrad's extra backward pass into $1.33\times$ plain updates).
- **Falsifiable Check:** Measure `run_agent_l_interference_probe` cross-phase retention, `sealed_qual_conv5` exact accuracy, and per-step first-order $\Delta L_{\text{val}}$ sign agreement.

### Experiment M3 — $O(d_h)$-Equivariant `CCCRNet` & Observation-Discovered Geometry (Problem 3)
- **Target files:** `research/cie_glm01/src/model.py`.
- **Implementation:** Create `EquivariantCCCRNet` replacing `nn.LayerNorm(d_h)` with `RMSNorm(d_h)` and `res_gate: Linear(200, 80)` ($16{,}080$ params) with scalar-per-mode `mode_gate: Linear(200, 4)` ($804$ params; net savings $15{,}356$ params). At step $150$, estimate $\Sigma_P, \Sigma_V$ on `dev_diag`, compute $Q \in O(d_h)$ via Theorem 3.1a, apply exact conjugation across $(U_r, V_{r,h}, W_{\text{out},h}, W_{z,h}, W_{\text{mem},h})$, and verify $|\Delta \ell| < 10^{-5}$ before enabling discovered phase subspace masks.
- **Matched Controls:** `unrestricted` vs. `random_geom` (exact Haar-$Q$ conjugation) vs. `designed_math` (supplied masks) vs. `network_discovered` (AGOP generalized-eigen conjugation).

### Experiment M4 — Native 5,268-Param Bilinear Composition Cell & Sharpness Phase Transition (Problem 4)
- **Target files:** `research/cie_glm01/src/model.py` (`NeuralMathSubspace` / `CanonicalCCCRNet`), `src/benchmarks.py`.
- **Implementation:** Replace Python `if intent == 0..7` in `NeuralMathSubspace.infer_and_generate` with the 5,268-parameter Native 2-Register Bilinear Composition Cell (Section 4.3). Train only on depths $K \in \{1, 2\}$ (`TRAIN_PREDS`) and evaluate zero-shot on depths $K \in \{3, 4\}$ (`SEALED_PREDS`, unseen operands `11..30`). Sweep retrieval sharpness $\beta \in \{4, 8, 12, 18, 24, 32\}$.
- **Falsifiable Check:** Verify sharp accuracy phase transition at $\beta_{\min}(K)$ predicted by Theorem 4.1(C4), and $0\%$ reliance on Python intent switches.

### Experiment M5 — Non-Commuting Amplification vs. Retrieval Dilution Ceiling (Problem 5)
- **Target files:** `research/cie_glm01/src/model.py`, `src/benchmarks.py`.
- **Implementation:**
  1. Compare growing `prim_mem` from $4 \to 8$ using non-commuting affine rules (distinct fixed points $(a_i-1)b_j \neq (a_j-1)b_i$) vs. commuting rules (shared fixed point $x^* = -1$) vs. frozen bank $\mathcal{B}_4$, measuring held-out composite-rule discovery observations and total search+eval wall time.
  2. Scale `prim_mem` occupancy $m \in \{4, 8, 16, 32, 64\}$ comparing fixed soft $\beta = 8$ vs. Theorem 5.2 thresholded sparse retrieval ($\tau_{\text{sim}} = 0.75$ + adaptive $\beta(m)$).

### Experiment M6 — Zero-Rollout Cross-Context Coherence Preflight Supervisor (Problem 6)
- **Target files:** `research/cie_glm01/run_exp_ab.py` (`train_arm` lines 129–226).
- **Implementation:** Replace the heuristic `if/elif` + 60-update branch search at every 100-step checkpoint with Theorem 6.2's $O(m)$-cost $\hat{\rho}_{\text{cc}}(\mathcal{S})$ + top-$4$ incumbent null-space projection $\eta_{\text{safe}}$ preflight predictor and Proposition 6.3's calibrated validation threshold $\Delta_{\min}$.
- **Matched Controls:** (i) `B4` + extra AdamW updates equal to all supervisory/diagnostic updates, (ii) original `B5_adaptive_dev`, (iii) `B5_preflight` with full `ResourceLedger` comparison (gradient + diagnostic + intervention + failed updates and wall-clock CPU seconds).

### Experiment M7 — Certified Global-Bound Mode Reclamation & Safe Reactivation (Problem 7)
- **Target files:** `research/cie_glm01/src/model.py`, new script `run_exp_m7_reclamation.py`.
- **Implementation:** Train `EquivariantCCCRNet` to saturation on 5 conversational families + 1 math family (`chk02`), then add a 7th held-out task family at **strictly fixed parameter count**. Compare: (a) unrestricted AdamW, (b) doubly-zeroed column retirement (deadlock control), (c) sample-inactivity pruning, and (d) Theorem 7.2 global `tanh`-SVD/column-norm bound + Theorem 7.3 asymmetric zero-perturbation initialization ($u_{r,j}=0, \|v_{r,j}\|=1$, isolated AdamW moment reset).
- **Falsifiable Check:** Zero-perturbation step-0 incumbent retention ($100.0\%$), nonzero gradient uptake on reclaimed slots, and $\ge 98\%$ rare/adversarial `sealed_qual` retention after acquiring the 7th task.

### Experiment M8 — Certified Meta-Improvement Amortization Audit (Problem 8)
- **Target files:** New end-to-end harness `run_exp_m8_meta_audit.py`.
- **Implementation:** Construct a prospective sequence of $N = 12$ fresh, disjoint task-family waves (unseen entity schemas, unseen affine/conditional compositions) with an **immutable locked verifier** $\mathcal{V}_{\text{lock}}$. Compare full cumulative lifecycle cost (including fixed meta-development cost $F_k$, failed proposals, diagnostics, verifications, rollbacks, and wall-clock CPU time) across $\mathcal{D}_0$ (`B5_adaptive_dev`), $\mathcal{D}_1$ (M2+M3 upgrades), $\mathcal{D}_2$ (M2+M3+M6+M7 upgrades), and a FLOP-matched plain AdamW control. Compute empirical $\hat{\delta}_k$ and exact break-even horizon $\hat{N}_k^* = \lceil F_k / \hat{\delta}_k \rceil$; promote $\mathcal{D}_k \to \mathcal{D}_{k+1}$ **only if** (R1), (R2), and (R3) all pass on the locked prospective stream.

---

## 11. Reproducibility & Verification Artifacts

- Constructive algebraic proof & counterexample verifier: [`research/cie_neon_glm01/verify_theorems.py`](verify_theorems.py)
- Exact verification output ledger: [`research/cie_neon_glm01/theorem_verification.json`](theorem_verification.json)
- Run command (Python 3 + NumPy, CPU):
  ```sh
  python research/cie_neon_glm01/verify_theorems.py
  ```
- **Independent Lineage Statement:** This work does not modify any file in GLM 5.4's `research/cie_glm01/` directory, does not inspect or leak `sealed_qual` outcomes (none exist yet for M1–M8), and makes zero unexecuted empirical neural claims.
