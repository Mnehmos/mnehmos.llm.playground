# CIE-NEON-08 — Mathematical Foundations of Autonomous Intellectual Development

**Research Lineage:** `CIE-NEON-08` (Independent Mathematical Discovery Program, building on `CIE-NEON-GLM01`, `CIE-FV02`, `CIE-GLM01`, and reported `CIE-BENCH32`)  
**Role Boundary:** NEON Mathematical Discovery. Independent Lean 4 formalization & kernel verification is owned by **Codex** (see [CODEX_HANDOFF.md](file:///c:/dev/llm%20playground/research/cie_neon_08/CODEX_HANDOFF.md)). Empirical persistent neural engineering is owned by **GLM 5.4** and the **Constructed Neural Processor** (see [EXPERIMENTAL_SPECS_GLM_CNP.md](file:///c:/dev/llm%20playground/research/cie_neon_08/EXPERIMENTAL_SPECS_GLM_CNP.md)).

> **Verification & Evidence Discipline**
> - **Formal status of `NEON08-*` results:** **PROPOSED / INFORMALLY PROVED — NOT LEAN-VERIFIED.** Exact rational (`fractions.Fraction`) witnesses and counterexamples for all 16 principal results have been verified via [verify_neon08.py](file:///c:/dev/llm%20playground/research/cie_neon_08/verify_neon08.py) (16/16 passed; artifact: [neon08_verification.json](file:///c:/dev/llm%20playground/research/cie_neon_08/neon08_verification.json)). Lean 4 kernel checking awaits Codex.
> - **Evidence classification:**
>   - *Locally recovered executable/audited artifacts:* `CIE-GLM01` ([REPORT.md](file:///c:/dev/llm%20playground/research/cie_glm01/REPORT.md)), `CIE-FV02` ([CIE_FV02_REPORT.md](file:///c:/dev/llm%20playground/research/cie_neon_glm01/CIE_FV02_REPORT.md), `CIE_FV02.lean`), `CIE-NEON-GLM01`.
>   - *Reported historical evidence (no local executable archive in this workspace):* `CIE-BENCH32` (12,333-parameter frozen processor; 37.61% error reduction; 2.83% gross / 4.08% oracle selection ceiling; 126,430 transformation pairs; 28/30 relabeling cost shifts with 0/30 winner reversals).
> - **No neural training** was executed in `CIE-NEON-08`; all experimental predictions are strictly prospective.

---

## 1. Executive Synthesis & The Strongest Mathematical Obstruction

### 1.1 Empirical & Formal Baseline Driving `CIE-NEON-08`

The current state of the Computational Inductive Engineering program reveals an acute structural asymmetry:

| Source | Evidence Status | Demonstrated Capability | Unresolved Mathematical Wall |
|---|---|---|---|
| **CIE-BENCH32** | Reported evidence | Constraint geometry cut cost-prediction error by **37.61%** on a 12,333-param frozen processor | Gross selection savings **2.83%** (oracle ceiling **4.08%**) vs **126,430** diagnostic pairs; **28/30** equivalent relabelings altered cost without flipping winner |
| **CIE-GLM01** | Recovered artifact | 95,751-param persistent network achieved 96.7% unseen-ID responses, 90.8% induction, 92.6% composition, causal primitive reuse, 4× transfer | Failed 95% retention under unfamiliar acquisition (`S2` picked over bundled `S3`, dropping retention to `0.091/0.151`; decoupled `S4` reached `0.742/0.939`); hard orthogonal masks (`E3=0.073`, `E5=0.027`) obstructed learning while extracted SVD basis (`E4=0.267`, 10× faster) and soft orthogonality (`E6=0.200`) succeeded |
| **CIE-FV02** | Recovered Lean 4 library | Kernel-checked conditional results on complete optimizer projection, multi-constraint feasibility, positive-curvature impossibility, pathway isolation, autoregressive prefix bounds | Conditional algebraic guarantees do not by themselves prescribe how a finite system *constructs* better developmental strategies, *renews* obstructed states, or *economically selects* observations and geometries |

### 1.2 Identification of the Strongest Mathematical Obstruction

> **Central Diagnosis — The Tripartite Fixed-Repertoire / Epistemic-Coupling (TFEC) Obstruction:**  
> Cumulative autonomous intellectual development is currently blocked by the **interaction of three coupled mathematical walls**, none of which can be overcome in isolation:
>
> 1. **Fixed-Repertoire Selection Ceiling (`NEON08-B1`):** Over any fixed action repertoire $\mathcal{A}_0$, even an omniscient oracle selector's gross savings are strictly capped by the repertoire's *Bayesian selection spread* $\Delta V_{\text{sel}}(\mathcal{A}_0, \mu)$. When exhaustive environmental identification costs $C_{\text{inv}} \ge \Delta V_{\text{sel}}$ (as in BENCH32's 126,430 pairs vs. 4.08% ceiling), improving prediction accuracy *cannot* generate positive net developmental value.
> 2. **Strategy-Bundle & Transport-Coupling Interference (`NEON08-B3`, `NEON08-E1`):** When an agent tries to protect incumbents or impose geometry, naive bundling of mechanisms (e.g., `S3 = Replay ⊗ PCGrad` in GLM01 Exp F) injects destructive interaction terms that blind black-box meta-selectors into selecting unsafe strategies (`S2`), while naive hard geometric orthogonality (`E3`/`E5` in GLM01 Exp E) severs *cross-phase transport bandwidth*, collapsing compositional rank to zero.
> 3. **Finite-Step Curvature & Metric-Accessibility Lock (`NEON08-D1`, `NEON08-D2`, `NEON08-D3`):** Even when global safe parameter configurations exist, positive incumbent curvature ($H_{\text{inc}} \succ 0$), diagonal-optimizer metric misalignment, or saturated readout rank blocks local plastic updates unless the system performs *non-trivial structural renewal* (consolidation + asymmetric nullspace reclamation, basis alignment, or context lifting) rather than mere coordinate reparameterization.

### 1.3 How the 16 Principal Results Unify the Program

| Investigation | Priority | Principal Theorems | Core Breakthrough | Lead Agents |
|---|---|---|---|---|
| **B. Strategy Construction** | **Highest** | `NEON08-B1`, `B2`, `B3`, `B4` | Stateful strategy algebra; exact escape past oracle selection ceiling; non-commutative compositional emergence; linear-query Möbius bundle factorization (`S3 → S4`); recursive discovery-operator amortization | B, C, S 2.0, H |
| **A. Decision Accessibility** | **1** | `NEON08-A1`, `A2` | 5-tier epistemic-decision lattice; exponential query separation (`|H|` vs `|H/~_dec|`); EVDSI global stopping certificate & 2-probe non-myopic XOR counterexample | A, H, J 2.0 |
| **D. Renewable Feasibility** | **3** | `NEON08-D1`, `D2`, `D3` | 6-way obstruction taxonomy & pairwise separations; sharp dichotomy between invariant reparameterization and genuine metric/structural expansion; rank-saturation impossibility & context-lifting escape | C, N, V |
| **C. Operational Geometry** | — | `NEON08-C1`, `C2` | Strict subgroup chain $\operatorname{Aut}_{\text{op}} \lneq \operatorname{Aut}_{\text{dec}} \lneq \operatorname{Aut}_{\text{sem}}$ & margin criterion (explaining 28/30 vs 0/30); amortization & lossy decision-sufficient quotients | C, A, H |
| **E. Developmental Geometry** | **4** | `NEON08-E1`, `E2` | Transport-Bandwidth vs. Passive-Orthogonality Paradox (explaining `E4 > E6 > E3/E5`); trace-driven generalized economic geometry selection functional | A, L, C |
| **F. Predictive Dynamics** | **5** | `NEON08-F1` | Training-loss blindness witness; worst-case counterfactual justification under epistemic error + model misspecification; scale/orthogonal-invariant dimensionless indicators | J 2.0, H, V |
| **G. Knowledge Amplification** | — | `NEON08-G1` | 4-category typed knowledge store; exact super-additive complementarity criterion vs. retrieval-interference & capacity-congestion turnaround | S 2.0, C, L, H |
| **H. Recursive Improvement** | **6** | `NEON08-H1` | 5-level hierarchy excluding ordinary training; locked-verifier VRDI criterion; multi-step sustainability law & 5 fundamental failure-mode theorems | S 2.0, V, H, N |

---

## 2. Unified Formal Framework & Agent Attribution

Let $(K, +, \cdot, \le)$ be any ordered field (`CIE_FV02.OrderedField K`, instantiated concretely by $\mathbb{Q}$ in `Rat` and by $\mathbb{R}$ for continuous analysis). A **finite developmental system** is a tuple $\mathfrak{D} = (\Theta, H, \mathcal{A}, \mathcal{Q}, J, \rho, \mathcal{V}_{\text{lock}})$ where:
- $\Theta \subseteq K^P$ is the finite parameter/structural state space of parameter capacity $P \in \mathbb{N}$;
- $H$ is a finite (or compact) space of admissible environment/task hypotheses with belief distribution $\mu \in \Delta(H)$;
- $\mathcal{A}$ is the currently available repertoire of **developmental strategies**, where each $\sigma \in \mathcal{A}$ is a typed stateful operator
  $$\sigma : (\Theta \times \Delta(H)) \longrightarrow (\Theta \times \Delta(H) \times K_{\ge 0} \times K_{\ge 0}^m)$$
  mapping current state and belief to updated state $\theta'$, updated belief $\mu'$, total execution cost $J_{\text{exec}}(\sigma, h) \in K_{\ge 0}$, and incumbent degradation vector $\rho(\sigma, h) \in K_{\ge 0}^m$ across $m$ protected incumbents with preservation budgets $B = (B_1, \dots, B_m) \in K_{\ge 0}^m$;
- $\mathcal{Q}$ is the set of admissible investigative probes $q : H \to \mathcal{O}_q$ with strictly positive acquisition cost $c_q > 0$;
- $\mathcal{V}_{\text{lock}}$ is an **independently locked verifier** (immutable by the developmental policy) evaluating true task competence and incumbent retention.

### Agent Responsibility Alignment (Section 11)
- **Agent A** (*Decision-specific accessibility & constructive geometry*): `NEON08-A1`, `A2`, `E1`, `E2`.
- **Agent B** (*Autonomous hypothesis-space expansion & strategy discovery*): `NEON08-B1`, `B2`, `B3`, `B4`.
- **Agent C** (*Structural reorganization, abstraction & operational equivalence*): `NEON08-B2`, `B3`, `C1`, `C2`, `D1`, `D2`.
- **Agent H** (*Complete developmental economics & profitable acquisition*): `NEON08-A2`, `B1`, `B4`, `C2`, `F1`, `G1`, `H1`.
- **Agent J 2.0** (*Predictive developmental judgment & progressive investigation*): `NEON08-A2`, `F1`.
- **Agent L** (*Linguistic grounding, contextual computational utilization & conversational acquisition*): `NEON08-D3` (context lifting), `E1` (mode routing), `G1` (typed composition).
- **Agent N** (*Persistent native integration*): `NEON08-D2`, `D3`, `H1`.
- **Agent S 2.0** (*Mathematical foundations, compositional amplification & recursive improvement*): `NEON08-B1..B4`, `G1`, `H1`.
- **Agent V** (*Independent verification, counterexamples & adversarial examination*): Every counterexample, impossibility bound (`NEON08-D1`, `D3`), misspecification bound (`NEON08-F1`), and locked-verifier failure analysis (`NEON08-H1`).

---

## 3. Investigation B (Highest Priority) — Autonomous Construction of Developmental Strategies

*(Agents B, C, S 2.0, H)*

### 3.1 Formal Developmental Strategy Algebra

To distinguish **selecting** an existing strategy $a \in \mathcal{A}_0$ from **constructing** a genuinely new strategy $\sigma \notin \mathcal{A}_0$, we define the **Developmental Strategy Algebra** $\mathfrak{S}(\mathcal{A}_0) = (\mathcal{A}^*, \circ, \mathrm{Cond}, \otimes, \mathrm{Factor}, \mathrm{Spec}, \mathrm{Comp}, \mathcal{K})$ generated from primitive strategies $\mathcal{A}_0$:
1. **Sequential composition ($\sigma_2 \circ \sigma_1$):** Applies $\sigma_1$ to $(\theta, \mu)$ yielding $(\theta_1, \mu_1, c_1, \rho_1)$, then applies $\sigma_2$ yielding $(\theta_2, \mu_2, c_1 + c_2, \rho_1 + \rho_2 + \kappa_{12})$, where $\kappa_{12}$ is the exact nonlinear cross-step coupling residual. Each $\sigma$ carries a precondition set $\mathrm{Pre}(\sigma) \subseteq \Theta$ and postcondition image $\mathrm{Post}(\sigma) = \sigma(\mathrm{Pre}(\sigma))$.
2. **Conditional execution ($\mathrm{Cond}(\tau, \sigma_1, \sigma_2)$):** Runs probe $\tau \in \mathcal{Q}$ at cost $c_\tau$, then executes $\sigma_1$ if $\tau$ returns $1$ else $\sigma_2$.
3. **Parallel / bundled composition ($\sigma_1 \otimes \sigma_2$):** Jointly applies two modifiers (e.g., replay + gradient projection) with explicit Möbius interaction residual $(I_{\{1,2\}}, \iota_{\{1,2\}})$.
4. **Atomic factorization ($\mathrm{Factor}(\sigma_{\text{bundle}})$):** Decomposes a bundled strategy $\bigotimes_{i \in F} a_i$ into sub-bundles $F' \subsetneq F$ via counterfactual ablation.
5. **Specialization & Compression ($\mathrm{Spec}(\sigma, \mathcal{D})$, $\mathrm{Comp}(\sigma)$):** Restricts $\sigma$ to an invariant domain $\mathcal{D}$ or quotients redundant branches to reduce per-episode cost $c_{\text{op}}$.
6. **Higher-order discovery operator ($\mathcal{K} : \mathcal{P}(H) \times \mathcal{T} \to \mathcal{A}^*$):** A meta-constructor mapping future task descriptions $\tau \in \mathcal{T}$ directly to constructed strategies without re-running unguided search.

---

### Theorem `NEON08-B1` — Fixed-Repertoire Selection Ceiling & Necessary-and-Sufficient Condition for Constructive Escape

- **Explicit Definitions:** For finite repertoire $\mathcal{A}_0$, prior $\mu \in \Delta(H)$, and cost $J : \mathcal{A}_0 \times H \to K_{\ge 0}$:
  - Best static expected cost: $J_{\text{stat}}(\mathcal{A}_0, \mu) := \min_{a \in \mathcal{A}_0} \mathbb{E}_\mu[J(a, h)]$.
  - Omniscient oracle expected cost: $J_{\text{ora}}(\mathcal{A}_0, \mu) := \mathbb{E}_\mu\big[\min_{a \in \mathcal{A}_0} J(a, h)\big]$.
  - **Repertoire Selection Ceiling:** $\Delta V_{\text{sel}}(\mathcal{A}_0, \mu) := J_{\text{stat}}(\mathcal{A}_0, \mu) - J_{\text{ora}}(\mathcal{A}_0, \mu) \ge 0$.
  - For a constructed strategy $\sigma_{\text{new}} \notin \mathcal{A}_0$ with execution cost $J_{\text{exec}}(\sigma_{\text{new}}, h)$, per-episode operational overhead $c_{\text{op}} \ge 0$, and one-time construction + verification cost $F_{\text{build}} \ge 0$, define its **per-episode constructive surplus over the oracle**:
    $$S_{\text{const}}(\sigma_{\text{new}}; \mathcal{A}_0, \mu) := \mathbb{E}_\mu\Big[\min_{a \in \mathcal{A}_0} J(a, h) - J_{\text{exec}}(\sigma_{\text{new}}, h)\Big].$$
- **Assumptions:** Finite $H, \mathcal{A}_0$; nonnegative costs; i.i.d. (or exchangeable) horizon of $N \ge 1$ episodes drawn from $\mu$; $\sigma_{\text{new}}$ satisfies preservation constraints on all episodes.
- **Mathematical Statement:**
  1. *(Selection Ceiling)* For **every** measurable selector $\pi : H \to \mathcal{A}_0$ with investigative expenditure $C_{\text{inv}} \ge 0$, net savings over the best static strategy satisfy
     $$\Delta V_{\text{net}}(\pi) := J_{\text{stat}}(\mathcal{A}_0, \mu) - \big(\mathbb{E}_\mu[J(\pi(h), h)] + C_{\text{inv}}\big) \;\le\; \Delta V_{\text{sel}}(\mathcal{A}_0, \mu) - C_{\text{inv}}.$$
     In particular, if $C_{\text{inv}} \ge \Delta V_{\text{sel}}(\mathcal{A}_0, \mu)$, then $\Delta V_{\text{net}}(\pi) \le 0$ for **every** selector, regardless of its predictive accuracy.
  2. *(Impossibility of Pure Selection Escaping the Oracle)* Any pure conditional selector $\sigma = \mathrm{Cond}(\tau, a_1, a_2)$ with $a_1, a_2 \in \mathcal{A}_0$ and $c_\tau > 0$ satisfies $S_{\text{const}}(\sigma; \mathcal{A}_0, \mu) \le 0$ and strictly trails $J_{\text{ora}}(\mathcal{A}_0, \mu)$ by at least $c_\tau$.
  3. *(Necessary & Sufficient Condition for Constructive Escape)* Over horizon $N \ge 1$, a constructed strategy $\sigma_{\text{new}} \notin \mathcal{A}_0$ achieves strictly lower total expected cost than the **omniscient oracle selector** over $\mathcal{A}_0$ **if and only if**
     $$S_{\text{const}}(\sigma_{\text{new}}; \mathcal{A}_0, \mu) \;>\; c_{\text{op}} + \frac{F_{\text{build}}}{N}.$$
- **Constructive Proof:**
  1. Pointwise for every $h \in H$, $\min_{a \in \mathcal{A}_0} J(a, h) \le J(\pi(h), h)$. Taking $\mathbb{E}_\mu$ gives $J_{\text{ora}} \le \mathbb{E}_\mu[J(\pi(h), h)]$, hence $J_{\text{stat}} - \mathbb{E}_\mu[J(\pi(h), h)] - C_{\text{inv}} \le J_{\text{stat}} - J_{\text{ora}} - C_{\text{inv}} = \Delta V_{\text{sel}} - C_{\text{inv}}$.
  2. For $\sigma = \mathrm{Cond}(\tau, a_1, a_2)$ with $a_1, a_2 \in \mathcal{A}_0$, $\sigma(h) \in \mathcal{A}_0$ for every $h$, so $J_{\text{exec}}(\sigma, h) \ge \min_{a \in \mathcal{A}_0} J(a, h)$ pointwise; subtracting $c_\tau > 0$ yields total expected cost $\ge J_{\text{ora}} + c_\tau > J_{\text{ora}}$.
  3. Total expected cost of $\sigma_{\text{new}}$ over $N$ episodes is $F_{\text{build}} + N \cdot (\mathbb{E}_\mu[J_{\text{exec}}(\sigma_{\text{new}}, h)] + c_{\text{op}})$, while the oracle costs $N \cdot J_{\text{ora}}$. Subtracting and dividing by $N > 0$ yields the exact equivalence $N \cdot J_{\text{ora}} > F_{\text{build}} + N \cdot (\mathbb{E}_\mu[J_{\text{exec}}] + c_{\text{op}}) \iff S_{\text{const}} > c_{\text{op}} + F_{\text{build}}/N$. $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Any strategy $\sigma_{\text{new}}$ with strictly positive constructive surplus ($S_{\text{const}} > c_{\text{op}}$) is economically justified." In `verify_neon08.py` (`NEON08-B1`), with $J(a_0) = (96, 104)$, $J(a_1) = (104, 96)$ ($\Delta V_{\text{sel}} = 4$, mirroring BENCH32's 4% ceiling), $J_{\text{exec}}(\sigma_{\text{new}}) = (70, 70)$, $c_{\text{op}} = 2$, $F_{\text{build}} = 100$: $S_{\text{const}} = 26 > 2$, yet at horizon $N = 4$ net value vs. oracle is $-4 < 0$ (break-even is $N > 25/6$; at $N=5$ net value is $+20 > 0$).
- **Non-Vacuity:** Verified in exact `Rat` arithmetic (`neon08_verification.json`, `NEON08-B1`).
- **Computational Complexity:** Computing $\Delta V_{\text{sel}}$ is $O(|\mathcal{A}_0| \cdot |H|)$; evaluating $S_{\text{const}}$ for a candidate $\sigma_{\text{new}}$ is $O(|H|)$.
- **Complete Developmental Economics:** Explicitly accounts for fixed construction/verification cost $F_{\text{build}}$, recurring operational overhead $c_{\text{op}}$, investigative expenditure $C_{\text{inv}}$, and amortization horizon $N$. Explains mathematically why BENCH32's 4.08% ceiling cannot be defeated by better predictors alone — only by leaving $\operatorname{conv}(\mathcal{A}_0)$.
- **Scope Limitations:** Assumes stationary task distribution $\mu$ across the $N$ episodes; non-stationary drift reduces effective amortization horizon $N_{\text{eff}} < N$.
- **Falsifiable Prediction:** In CNP/BENCH32-style environments, reducing cost-prediction RMSE to 0% over a fixed repertoire will never exceed $\Delta V_{\text{sel}}$, whereas introducing a factored or composed strategy outside $\mathcal{A}_0$ will break the retrospective oracle ceiling once $N > F_{\text{build}}/(S_{\text{const}} - c_{\text{op}})$.

---

### Theorem `NEON08-B2` — Super-Additive Compositional Capability Emergence (Non-Commutative Precondition Bridging)

- **Explicit Definitions:** Given state space $\mathcal{S}$, goal set $\mathcal{G} \subseteq \mathcal{S}$, cost budget $C_{\max}$, and preservation budget $B$, define the **feasible reachability set** of strategy $\sigma$:
  $$\mathrm{Reach}_{C_{\max}, B}(\sigma) := \{s \in \mathcal{S} : \sigma_{\text{state}}(s) \in \mathcal{G} \;\wedge\; \mathrm{Cost}(\sigma, s) \le C_{\max} \;\wedge\; \rho(\sigma, s) \le B\}.$$
  A composition $\sigma_2 \circ \sigma_1$ exhibits **strictly emergent capability** iff $\mathrm{Reach}_{C_{\max}, B}(\sigma_2 \circ \sigma_1) \setminus \big(\mathrm{Reach}_{C_{\max}, B}(\sigma_1) \cup \mathrm{Reach}_{C_{\max}, B}(\sigma_2)\big) \neq \emptyset$.
- **Assumptions:** Deterministic (or certified worst-case) transition semantics with additive cost and cross-step preservation coupling residual $\kappa_{12}(s)$.
- **Mathematical Statement:**
  1. *(Necessary & Sufficient Emergence Condition)* $\sigma_2 \circ \sigma_1$ exhibits strictly emergent capability **if and only if** there exists $s_0 \in \mathcal{S} \setminus (\mathrm{Reach}(\sigma_1) \cup \mathrm{Reach}(\sigma_2))$ such that:
     - (i) $\sigma_{1,\text{state}}(s_0) \in \mathrm{Pre}_{\mathcal{G}}(\sigma_2)$ (postcondition-to-precondition bridge),
     - (ii) $\mathrm{Cost}(\sigma_1, s_0) + \mathrm{Cost}(\sigma_2, \sigma_{1,\text{state}}(s_0)) \le C_{\max}$, and
     - (iii) $\rho(\sigma_1, s_0) + \rho(\sigma_2, \sigma_{1,\text{state}}(s_0)) + \kappa_{12}(s_0) \le B$.
  2. *(Failure-Invariant / Commutative Collapse Impossibility)* If every primitive $\sigma \in \mathcal{A}_0$ leaves the complement of every other primitive's reachability set invariant ($\forall \sigma_a, \sigma_b \in \mathcal{A}_0,\, \sigma_a(\mathcal{S} \setminus \mathrm{Reach}(\sigma_b)) \subseteq \mathcal{S} \setminus \mathrm{Reach}(\sigma_b)$), then **no finite sequential word** $w \in \mathcal{A}_0^*$ of any length $L \ge 1$ can solve any state outside $\bigcup_{\sigma \in \mathcal{A}_0} \mathrm{Reach}(\sigma)$, and every multi-step composition strictly wastes cost.
- **Constructive Proof:**
  1. Direct equivalence from the definition of sequential transition semantics $\sigma_2 \circ \sigma_1$ and $\mathrm{Reach}_{C_{\max}, B}$.
  2. By induction on word length $L$: let $F := \bigcap_{\sigma \in \mathcal{A}_0} (\mathcal{S} \setminus \mathrm{Reach}(\sigma))$ be the common failure set. For any $s \in F$ and any $\sigma_a \in \mathcal{A}_0$, invariance implies $\sigma_a(s) \in \mathcal{S} \setminus \mathrm{Reach}(\sigma_b)$ for all $\sigma_b$, hence $\sigma_a(s) \in F$. Thus $F$ is closed under the entire monoid $\mathcal{A}_0^*$, so no word ever enters $\mathcal{G}$ from $F$. $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Composition is symmetric: if $\sigma_2 \circ \sigma_1$ emerges, so does $\sigma_1 \circ \sigma_2$." In `verify_neon08.py` (`NEON08-B2`), `sigma1` (basis alignment, cost 3, deg 0: $s_0 \to s_1$) and `sigma2` (safe update, cost 4, deg 1: $s_0 \to s_0$, $s_1 \to s_2$): $\sigma_2 \circ \sigma_1(s_0) = s_2$ (goal reached at cost 7, deg 1), while $\sigma_1 \circ \sigma_2(s_0) = s_1 \neq s_2$ (fails!). Order / non-commutativity is essential.
- **Computational Complexity:** Verifying emergence on a finite graph of $|\mathcal{S}|$ states and $|\mathcal{A}_0|$ primitives takes $O(|\mathcal{S}| \cdot |\mathcal{A}_0|)$ for length-2 bridges; shortest safe pipeline search is $O(L \cdot |\mathcal{S}| \cdot |\mathcal{A}_0|)$ via constrained Dijkstra/BFS.
- **Complete Developmental Economics:** Composition is justified only when the newly unlocked state value $V(\mathrm{Reach}(\sigma_2 \circ \sigma_1) \setminus \bigcup \mathrm{Reach}(\sigma_i))$ exceeds the combined cost $\mathrm{Cost}(\sigma_1)+\mathrm{Cost}(\sigma_2)$ plus search cost for discovering the bridge.
- **Scope Limitations:** Large continuous state spaces require abstract precondition predicates (e.g., condition number $\kappa \le \kappa_0$, gradient cosine $\ge 0$) rather than explicit state enumeration.
- **Falsifiable Prediction:** In GLM 5.4, applying SVD basis alignment (`E4`-like $\sigma_1$) *before* projected plastic training ($\sigma_2$) will solve misaligned unfamiliar tasks that neither $\sigma_1$ alone nor $\sigma_2$ alone nor $\sigma_1 \circ \sigma_2$ solves within the 95% retention constraint.

---

### Theorem `NEON08-B3` — Atomic Strategy Factorization & Bundle-Interference Resolution *(Directly Explaining GLM01 Exp F)*

- **Explicit Definitions:** Let a bundled strategy $\sigma_F = \bigotimes_{i \in F} a_i$ consist of $m = |F|$ toggleable atomic mechanisms (e.g., $a_1 = \text{Replay}$, $a_2 = \text{PCGrad}$). Any outcome vector $(L(S), D(S)) \in K^2$ (new-task loss $L$, incumbent degradation $D$) on subsets $S \subseteq F$ admits the unique **exact Möbius decomposition**:
  $$L(S) = L(\emptyset) + \sum_{i \in S} \Delta_i + \sum_{\substack{T \subseteq S \\ |T| \ge 2}} I_T, \qquad D(S) = D(\emptyset) + \sum_{i \in S} \delta_i + \sum_{\substack{T \subseteq S \\ |T| \ge 2}} \iota_T,$$
  where $\Delta_i = L(\{i\}) - L(\emptyset)$ and $I_T = \sum_{U \subseteq T} (-1)^{|T|-|U|} L(U)$ (similarly $\delta_i, \iota_T$). Define the marginal removal effect of atom $j \in S$ as $\partial_j L(S) := L(S) - L(S \setminus \{j\})$ and $\partial_j D(S) := D(S) - D(S \setminus \{j\})$.
- **Assumptions:** Finite atomic set $F$ with $|F|=m$; safety threshold $D(S) \le B_{\text{safe}}$; counterfactual subset evaluations available at unit cost $c_{\text{ablate}}$.
- **Mathematical Statement:**
  1. *(Bundle-Masking Pathology)* Suppose $F = \{1, 2\}$ where atom $1$ is preservation-essential ($D(\emptyset) > B_{\text{safe}}$, $D(\{1\}) \le B_{\text{safe}}$) and atom $2$ is a plasticity drag ($\Delta_2 + I_{\{1,2\}} > 0$, $\delta_2 + \iota_{\{1,2\}} \ge 0$). Then:
     - Every unconstrained scalar selector minimizing $L$ over the bundled repertoire $\{\emptyset, \{1, 2\}\}$ selects $\emptyset$ (catastrophic forgetting) whenever $\Delta_1 + \Delta_2 + I_{\{1,2\}} > 0$ — even if $\Delta_1 \le 0$ or small;
     - The autonomously factored strategy $\{1\} = \mathrm{Factor}(\{1,2\}) \setminus \{2\}$ **strictly Pareto-dominates** the bundle $\{1, 2\}$ on $(L, D)$ whenever $\Delta_2 + I_{\{1,2\}} > 0$ and $\delta_2 + \iota_{\{1,2\}} \ge 0$, while maintaining safety $D(\{1\}) \le D(\{1,2\}) \le B_{\text{safe}}$.
  2. *(Exactness of Sequential Leave-One-Atom-Out (LOAO) Factorization)* Suppose all interactions satisfy the **No-Masked-Synergy Condition**: for every subset $S \subseteq F$, no atom $j \in S$ with $\partial_j L(S) > 0$ and $\partial_j D(S) \ge 0$ belongs to a strictly better subset $S' \subseteq S$ containing $j$. Then **sequential LOAO pruning** (iteratively dropping the single atom with largest positive $\partial_j L(S)$ among atoms with $\partial_j D(S) \ge 0$ and $D(S \setminus \{j\}) \le B_{\text{safe}}$) terminates in at most $m(m+1)/2$ evaluations (and exactly $m$ evaluations for additive/monotone drag) at a **global Pareto-optimal safe strategy**.
- **Constructive Proof:**
  1. By Möbius inversion, $L(\{1,2\}) - L(\{1\}) = \Delta_2 + I_{\{1,2\}} > 0$ and $D(\{1,2\}) - D(\{1\}) = \delta_2 + \iota_{\{1,2\}} \ge 0$. Thus $L(\{1\}) < L(\{1,2\})$ and $D(\{1\}) \le D(\{1,2\}) \le B_{\text{safe}}$, proving strict dominance. Meanwhile $L(\{1,2\}) - L(\emptyset) = \Delta_1 + \Delta_2 + I_{\{1,2\}} > 0 \implies L(\emptyset) < L(\{1,2\})$, forcing any unconstrained $L$-minimizer over $\{\emptyset, \{1,2\}\}$ to pick unsafe $\emptyset$.
  2. At each sequential step, dropping one atom $j$ strictly decreases $L$ while preserving $D \le B_{\text{safe}}$ and $|S|$ drops by 1; hence at most $m$ rounds of $\le m$ probes occur. By the No-Masked-Synergy condition, no dropped atom can participate in any superior safe subset of the current $S$, so by induction the global optimum remains contained in $S$ until termination. $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Simultaneous 1-round LOAO (dropping every atom whose single removal helps) or 1-step forward greedy always finds the global optimum." Verified in `verify_neon08.py` (`NEON08-B3`):
  - *Forward greedy trap (3 atoms):* $\Delta_1 = \Delta_2 = \Delta_3 = +10$, $I_{\{1,2,3\}} = -50$. Adding any single atom raises loss $100 \to 110$, so forward greedy stops at $\emptyset$ ($100$), missing $\{1,2,3\}$ ($80$).
  - *Simultaneous LOAO trap (4 atoms):* Adding masking atom $4$ with $I_{\{1,2,3,4\}} = +50$ makes $L(\{1,2,3,4\}) = 140$, while dropping *any* single atom lowers loss ($130, 130, 130, 80$). Simultaneous LOAO drops ALL four atoms to $\emptyset$ ($100$), missing the true optimum $\{1,2,3\}$ ($80$)! Only *sequential* single-atom pruning (dropping atom $4$ first, revealing the $\{1,2,3\}$ synergy!) recovers $\{1,2,3\}$.
- **Computational Complexity:** Additive/monotone bundle: $O(m)$ probes vs. $O(2^m)$ exhaustive search; sequential LOAO: $O(m^2)$ worst-case probes.
- **Complete Developmental Economics:** Factorization pays off over $N$ future acquisitions iff $N \cdot (L(F) - L(F^*)) > m_{\text{probes}} \cdot c_{\text{ablate}}$. Directly formalizes why GLM01's `S3 = Replay ⊗ PCGrad` caused its ridge selector to pick unsafe `S2`, and gives GLM 5.4 an exact autonomous algorithm to synthesize `S4` (and better decoupled strategies) without manual researcher intervention!
- **Scope Limitations:** Assumes atomic mechanisms can be toggled independently; tightly coupled hardware/architectural primitives require higher-order $k$-tuple screening ($O(m^k)$).
- **Falsifiable Prediction:** Replacing GLM01 Exp F's fixed `{S1, S2, S3}` repertoire with sequential LOAO factorization over atomic toggles `{Replay, PCGrad, PreservingAdamW, NullspaceMask}` will autonomously discover a decoupled safe strategy beating both `S2` (on retention) and `S3` (on acquisition speed) in $\le 10$ micro-probes.

---

### Theorem `NEON08-B4` — Second-Order Discovery-Operator Construction & Meta-Amortization Law

- **Explicit Definitions:** Let $\mathcal{D}_0$ be a base strategy-discovery procedure that searches $\mathcal{A}$ at expected cost $C_{\text{search}}(\mathcal{D}_0, \tau)$ on task $\tau \in \mathcal{T}$ and returns strategy $\mathcal{D}_0(\tau)$ of execution cost $J(\mathcal{D}_0(\tau), \tau)$. Let $\mathcal{K} : \mathcal{T} \to \mathcal{A}$ be a **constructed discovery operator** (e.g., an invariant-quotient template mapper) built at fixed cost $F_{\mathcal{K}} > 0$, invoked at per-task cost $c_{\mathcal{K}}(\tau)$, with miss rate $p_{\text{miss}} \in [0, 1]$ (upon miss, falling back to $\mathcal{D}_0$ at cost $C_{\text{fb}}(\tau)$).
- **Assumptions:** Sequence of $T$ tasks $\tau_1, \dots, \tau_T$ from task family $\mathcal{T}$ (or i.i.d. from distribution $\nu$); miss detection is sound (verified before deployment).
- **Mathematical Statement:**
  1. *(Necessary & Sufficient Meta-Amortization Law)* Constructing and deploying $\mathcal{K}$ yields strictly lower total expected developmental expenditure than retaining base discovery $\mathcal{D}_0$ over horizon $T$ **if and only if**
     $$\sum_{t=1}^{T} \Big[\big(C_{\text{search}}(\mathcal{D}_0, \tau_t) + J(\mathcal{D}_0(\tau_t), \tau_t)\big) - \big(c_{\mathcal{K}}(\tau_t) + (1 - p_{\text{miss}}) J(\mathcal{K}(\tau_t), \tau_t) + p_{\text{miss}}(C_{\text{fb}}(\tau_t) + J(\mathcal{D}_0(\tau_t), \tau_t))\big)\Big] \;>\; F_{\mathcal{K}}.$$
  2. *(Symmetry-Quotient Compression Gain & Miss-Rate Ceiling)* When $\mathcal{K}$ exploits an invariant symmetry group $G$ of index $M = |G|$ on $\mathcal{A}$ (reducing template search cost from $C_{\text{search}}$ to $c_{\mathcal{K}} = C_{\text{search}}/M$) with matched quality $J(\mathcal{K}(\tau), \tau) = J(\mathcal{D}_0(\tau), \tau)$ and fallback $C_{\text{fb}} = C_{\text{search}}$, positive amortization over **any** finite horizon $T$ is **impossible** unless
     $$p_{\text{miss}} \;<\; 1 - \frac{1}{M}.$$
- **Constructive Proof:**
  1. Total base expenditure is $\sum_{t=1}^T (C_{\text{search}} + J(\mathcal{D}_0))$. Total $\mathcal{K}$ expenditure is $F_{\mathcal{K}} + \sum_{t=1}^T (c_{\mathcal{K}} + (1-p_{\text{miss}})J(\mathcal{K}) + p_{\text{miss}}(C_{\text{fb}} + J(\mathcal{D}_0)))$. Strict dominance is equivalent to their difference exceeding $0$.
  2. Under $J(\mathcal{K}) = J(\mathcal{D}_0)$, $c_{\mathcal{K}} = C_{\text{search}}/M$, and $C_{\text{fb}} = C_{\text{search}}$, each summand equals $C_{\text{search}} \cdot (1 - 1/M - p_{\text{miss}})$. If $p_{\text{miss}} \ge 1 - 1/M$, every summand is $\le 0$, so the sum can never exceed $F_{\mathcal{K}} > 0$ for any $T \ge 1$. $\blacksquare$
- **Counterexample to Stronger Claim:** Verified in `verify_neon08.py` (`NEON08-B4`): with $C_{\text{search}} = 64$, $M = 8$ ($c_{\mathcal{K}} = 8$), $F_{\mathcal{K}} = 200$: inside the invariant family ($p_{\text{miss}} = 0$), break-even occurs at $T = 4$ (net $+24$, whereas $T = 3$ is $-32$); outside the invariant family ($p_{\text{miss}} = 1$), net value is $-1000$ at $T = 100$ (strictly negative for all $T$); at critical $p_{\text{miss}} = 7/8$, net value is $-200 < 0$ even at $T = 1000$.
- **Computational Complexity:** Per-task search drops by factor $M$ from $O(|\mathcal{A}|)$ to $O(|\mathcal{A}|/M)$ on hits.
- **Complete Developmental Economics:** Directly governs when spending compute to build a *new discovery procedure* beats running the existing one, unifying Agent B's discovery with Agent H's amortization accounting.
- **Scope Limitations:** Assumes miss-detection cost is absorbed into $c_{\mathcal{K}}$; silent misses (undetected suboptimality) introduce an additional regret term $p_{\text{silent}} \Delta J_{\text{miss}}$.
- **Falsifiable Prediction:** On an invariant family of algorithmic tasks (e.g., isomorphic arithmetic/relation templates in GLM), a symmetry-quotient strategy constructor will beat flat strategy search after $T > F_{\mathcal{K}} / (C_{\text{search}}(1 - 1/M))$ tasks, and will show sharp net degradation when transferred to a symmetry-breaking task family with $p_{\text{miss}} \ge 1 - 1/M$.

---

## 4. Investigation A (Priority 1) — Decision-Specific Computational Accessibility

*(Agents A, H, J 2.0)*

### Theorem `NEON08-A1` — The Five-Tier Epistemic-Decision Lattice & Exponential Query Separation

- **Explicit Definitions:** On hypothesis space $H$ with strategy set $\mathcal{A}$, cost $J : \mathcal{A} \times H \to K_{\ge 0}$, feasibility predicate $\mathrm{Feas}(a, h) \in \{0, 1\}$, and tolerance $\varepsilon \ge 0$, define five equivalence relations on $H$:
  1. $h \sim_{\text{ID}} h' \iff h = h'$ *(complete mathematical identification)*;
  2. $h \sim_{\text{cost}} h' \iff \forall a \in \mathcal{A},\, J(a, h) = J(a, h')$ *(exact cost prediction)*;
  3. $h \sim_{\text{rank}} h' \iff \forall a, b \in \mathcal{A},\, (J(a,h) \le J(b,h) \leftrightarrow J(a,h') \le J(b,h'))$ *(full strategy ranking)*;
  4. $h \sim_{\text{feas}} h' \iff \forall a \in \mathcal{A},\, (\mathrm{Feas}(a,h) \leftrightarrow \mathrm{Feas}(a,h'))$ *(feasibility identification)*;
  5. $h \sim_{\text{dec}} h' \iff \arg\min_{a : \mathrm{Feas}(a,h)} J(a,h) = \arg\min_{a : \mathrm{Feas}(a,h')} J(a,h')$ *(decision-sufficient equivalence; for $\varepsilon > 0$, defined as existence of a shared $\varepsilon$-optimal feasible action covering an equivalence cell)*.
- **Assumptions:** Finite $H, \mathcal{A}$; every $h \in H$ has at least one feasible action; deterministic $b$-ary probe queries $q : H \to \{1, \dots, b\}$.
- **Mathematical Statement:**
  1. *(Refinement Lattice)* When infeasible actions are encoded with cost $+\infty$ (or restricted to all-feasible $\mathcal{A}$), the quotients form a strict coarsening chain:
     $$|H / \!\!\sim_{\text{dec}}| \;\le\; |H / \!\!\sim_{\text{rank}}| \;\le\; |H / \!\!\sim_{\text{cost}}| \;\le\; |H / \!\!\sim_{\text{ID}}| = |H|,$$
     and $|H/\!\!\sim_{\text{feas}}| \le |H/\!\!\sim_{\text{cost}}|$. In general (finite costs with separate feasibility predicate), $\sim_{\text{feas}}$ and $\sim_{\text{rank}}$ are incomparable.
  2. *(Information-Theoretic Lower Bound)* Any adaptive deterministic $b$-ary query tree that resolves equivalence relation $\sim$ on $H$ has worst-case depth at least $\lceil \log_b |H / \!\!\sim| \rceil$. A minimal distinguishing observation set for $\sim_{\text{dec}}$ requires at most $|H/\!\!\sim_{\text{dec}}| - 1$ separating probes (when separating probes exist) and at least $\lceil \log_b |H/\!\!\sim_{\text{dec}}| \rceil$.
  3. *(Exponential Separation)* For every $m \ge 1$, there exists a family $(H_m, \mathcal{A}, J)$ with $|H_m| = |H_m/\!\!\sim_{\text{cost}}| = 2^m$ and $|\mathcal{A}| = 2$ such that complete identification AND exact cost prediction both require $\ge m$ binary queries (and $\Theta(2^m)$ pairwise checks under unstructured pair inspection), whereas decision-sufficient identification $\sim_{\text{dec}}$ requires **exactly $1$ binary query**.
- **Constructive Proof:**
  1. Every refinement $\sim_1 \subseteq \sim_2$ induces a surjection $H/\!\!\sim_1 \twoheadrightarrow H/\!\!\sim_2$, giving $|H/\!\!\sim_2| \le |H/\!\!\sim_1|$. Clearly $h=h' \implies \forall a, J(a,h)=J(a,h') \implies$ identical pairwise comparisons $\implies$ identical $\arg\min$.
  2. A $b$-ary tree of depth $d$ has at most $b^d$ leaves; since no leaf can contain two hypotheses from distinct $\sim$-classes, $b^d \ge |H/\!\!\sim| \implies d \ge \lceil \log_b |H/\!\!\sim| \rceil$.
  3. Construct $H_m = \{0, 1\}^m$, $\mathcal{A} = \{a_0, a_1\}$, $J(a_0, h) = 10 + \sum_{j=1}^{m-1} 2^{j-1} h_j + 5 h_0$, $J(a_1, h) = 10 + \sum_{j=1}^{m-1} 2^{j-1} h_j + 5(1 - h_0)$. All $2^m$ hypotheses produce distinct cost pairs $(J(a_0, h), J(a_1, h))$, so $|H_m/\!\!\sim_{\text{cost}}| = 2^m$ (depth $\ge m$). Yet $J(a_0, h) < J(a_1, h) \iff h_0 = 0$, so $|H_m/\!\!\sim_{\text{dec}}| = 2$ and querying $q(h) = h_0$ resolves the optimal decision in $1$ query! $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Decision-sufficient identification always uses strictly fewer queries than complete identification when $|\mathcal{A}| = 2$." For the parity boundary on $H_m = \{0, 1\}^m$ where $a^*(h) = (\sum_{j=0}^{m-1} h_j) \bmod 2$ and queries are restricted to single-coordinate reads $q_j(h) = h_j$, **every** subset of $m - 1$ coordinate queries leaves two hypotheses of opposite parity indistinguishable, forcing $m = \log_2 |H_m|$ queries (verified for $m = 4$ in `verify_neon08.py`). Shortcuts require alignment between the query basis $\mathcal{Q}$ and the decision boundary!
- **Computational Complexity:** Greedy maximum-decision-split probe selection runs in $O(|\mathcal{Q}| \cdot |H| \cdot |\mathcal{A}|)$ per step; total probes scale as $O(\log |H/\!\!\sim_{\text{dec}}|)$ when balanced separating probes exist, bypassing BENCH32's $O(|H|^2)$ pairwise extraction (126,430 pairs).
- **Complete Developmental Economics:** Replacing full cost-reconstruction probes with decision-boundary probes collapses investigative expenditure $C_{\text{inv}}$ from $\Omega(m \cdot c_q)$ (or $\Omega(|H|^2 c_{\text{pair}})$) to $O(c_q \log |\mathcal{A}|)$ with zero loss in optimal-action quality.
- **Scope Limitations:** Requires that the probe library $\mathcal{Q}$ contains probes correlated with the decision partition $\Pi_{\text{dec}}$ (which links directly to Investigation B's discovery of reusable probes!).
- **Falsifiable Prediction:** On BENCH32-type constraint geometry tasks, training a decision-boundary active splitter (maximizing mutual information with $a^*(h)$ rather than reconstructing all $126{,}430$ constraint pairs) will recover $>95\%$ of the 4.08% selection ceiling using $<1\%$ of the diagnostic evaluations.

---

### Theorem `NEON08-A2` — Expected Value of Decision-Specific Information (EVDSI) & Global Negative-EVOI Stopping Certificate

- **Explicit Definitions:** Given belief $\mu \in \Delta(H)$, probe $q : H \to \mathcal{O}_q$ with cost $c_q > 0$, and posterior $\mu|_o$ on outcome $o \in \mathcal{O}_q$, define:
  - **Expected Value of Decision-Specific Information:**
    $$\mathrm{EVDSI}(q; \mu) := \min_{a \in \mathcal{A}} \mathbb{E}_\mu[J(a, h)] - \mathbb{E}_{o \sim q(\mu)}\Big[\min_{a \in \mathcal{A}} \mathbb{E}_{\mu|_o}[J(a, h)]\Big] - c_q.$$
  - **Bayesian Regret Diameter:**
    $$\Delta_{\text{reg}}(\mu) := \min_{a \in \mathcal{A}} \mathbb{E}_\mu[J(a, h)] - \mathbb{E}_\mu\Big[\min_{a' \in \mathcal{A}} J(a', h)\Big].$$
  - For any adaptive multi-step investigation policy $\pi$ (a finite decision tree of probes terminating at leaves $\ell$ with cumulative probe cost $C(\pi, h) \ge c_{\min} > 0$ whenever $\pi$ performs at least one probe), define $\mathrm{EVDSI}(\pi; \mu) := \min_a \mathbb{E}_\mu[J(a, h)] - \mathbb{E}_\mu[J(\pi_{\text{act}}(h), h) + C(\pi, h)]$.
- **Assumptions:** Finite $H, \mathcal{A}, \mathcal{Q}$; strictly positive probe floor $c_{\min} := \min_{q \in \mathcal{Q}} c_q > 0$; Bayes-consistent updating.
- **Mathematical Statement:**
  1. *(Universal EVOI Upper Bound)* For every probe $q$ and every adaptive investigation policy $\pi$, gross information value satisfies
     $$\min_{a \in \mathcal{A}} \mathbb{E}_\mu[J(a, h)] - \mathbb{E}_{\ell}\Big[\min_{a \in \mathcal{A}} \mathbb{E}_{\mu|\ell}[J(a, h)]\Big] \;\le\; \Delta_{\text{reg}}(\mu),$$
     with equality iff the terminal partition refines $\sim_{\text{dec}}$ on $\operatorname{supp}(\mu)$.
  2. *(Exact Global Stopping Certificate)* Whenever $\Delta_{\text{reg}}(\mu) \le c_{\min}$, **every** single-step probe $q \in \mathcal{Q}$ AND **every** adaptive multi-step investigation policy $\pi$ performing $\ge 1$ probe satisfies $\mathrm{EVDSI}(\pi; \mu) \le 0$. Immediate action $a^* = \arg\min_a \mathbb{E}_\mu[J(a, h)]$ without further investigation is globally Bayes-optimal.
  3. *(Failure of Myopic 1-Step Stopping)* The converse fails for myopic 1-step criteria: $\max_{q \in \mathcal{Q}} \mathrm{EVDSI}(q; \mu) < 0$ does **not** imply that multi-step investigation has negative expected value.
- **Constructive Proof:**
  1. For each leaf $\ell$ of $\pi$ and every $h \in \ell$, $\min_{a'} J(a', h) \le J(a, h)$ for any fixed $a \in \mathcal{A}$. Taking $\mathbb{E}_{\mu|\ell}$ then $\min_a$ gives $\mathbb{E}_{\mu|\ell}[\min_{a'} J(a', h)] \le \min_a \mathbb{E}_{\mu|\ell}[J(a, h)]$. Averaging over leaves $\ell$ by the tower property yields $\mathbb{E}_\mu[\min_{a'} J(a', h)] \le \mathbb{E}_\ell[\min_a \mathbb{E}_{\mu|\ell}[J(a, h)]]$. Subtracting both sides from $\min_a \mathbb{E}_\mu[J(a, h)]$ establishes gross value $\le \Delta_{\text{reg}}(\mu)$.
  2. Any non-trivial policy $\pi$ pays $C(\pi, h) \ge c_{\min}$ on at least its root probe (hence $\mathbb{E}_\mu[C(\pi, h)] \ge c_{\min}$). Therefore $\mathrm{EVDSI}(\pi; \mu) \le \Delta_{\text{reg}}(\mu) - c_{\min} \le 0$.
  3. *(Explicit Non-Myopic Counterexample — verified in `verify_neon08.py`, `NEON08-A2`)*: Let $H = \{0, 1\}^2$ uniform, $a^*(b_1, b_2) = b_1 \oplus b_2$, loss $0$ if correct else $10$. Then $\Delta_{\text{reg}}(\mu) = 5$. Probe $q_1$ reads $b_1$ ($c_1 = 1$); probe $q_2$ reads $b_2$ ($c_2 = 1$). Individually, $b_1$ leaves $b_1 \oplus b_2$ uniform, so $\mathrm{EVDSI}(q_1; \mu) = 0 - 1 = -1 < 0$ and $\mathrm{EVDSI}(q_2; \mu) = 0 - 1 = -1 < 0$. Yet the 2-probe policy $(q_1, q_2)$ resolves $b_1 \oplus b_2$ completely: $\mathrm{EVDSI}((q_1, q_2); \mu) = 5 - 2 = +3 > 0$! $\blacksquare$
- **Computational Complexity:** Computing $\Delta_{\text{reg}}(\mu)$ takes $O(|\mathcal{A}| \cdot |H|)$; computing 1-step EVDSI takes $O(|\mathcal{Q}| \cdot |\mathcal{A}| \cdot |H|)$; exact $k$-step lookahead EVDSI is $O((|\mathcal{Q}| b)^k |H|)$ (motivating learned macro-probes via Investigation B!).
- **Complete Developmental Economics:** Supplies Agent H and Agent J 2.0 with a mathematically airtight, zero-regret stopping rule ($\Delta_{\text{reg}}(\mu) \le c_{\min}$) AND warns against premature myopic stopping on interactive/XOR features.
- **Scope Limitations:** Exact computation requires a calibrated prior $\mu$; under prior misspecification, $\Delta_{\text{reg}}$ must be inflated by misspecification bound $\beta_{\text{mis}}$ (`NEON08-F1`).
- **Falsifiable Prediction:** In progressive neural diagnostics (CNP), enforcing the stopping rule $\Delta_{\text{reg}}(\hat{\mu}) \le c_{\min}$ will eliminate $>80\%$ of wasteful diagnostic probes on low-spread instances while 2-step lookahead (or joint macro-probes) will strictly outperform 1-step myopic EVDSI on interactive constraint families.

---

## 5. Investigation D (Priority 3) — Renewable Developmental Feasibility

*(Agents C, N, V — extending `CIE-FV02`)*

### Theorem `NEON08-D1` — The Six-Way Developmental Obstruction Taxonomy & Pairwise Separation Theorem

- **Explicit Definitions:** For parameter state $\theta \in \Theta \subseteq K^P$, differentiable losses $L_{\text{new}}, L_{\text{inc},1}, \dots, L_{\text{inc},m}$ with gradients $g_{\text{new}}, g_1, \dots, g_m$, optimizer metric $M_t \succ 0$, machine precision $\epsilon_{\text{mach}} > 0$, and function class $\mathcal{H}_P$ of capacity $P$, define six distinct obstruction predicates:
  - **O1 (Local First-Order):** $\mathcal{C}_{\text{1st}}(\theta) := \{\delta \in K^P : (\forall i,\, g_i^\top \delta \le 0) \wedge g_{\text{new}}^\top \delta < 0\} = \emptyset$.
  - **O2 (Finite-Step Curvature):** $\forall \delta \neq 0$, $g_{\text{new}}^\top \delta < 0 \implies \exists i,\, L_{\text{inc},i}(\theta + \delta) > L_{\text{inc},i}(\theta)$ (for all sufficiently small $\|\delta\| > 0$, or globally along rays).
  - **O3 (Global Functional in $\Theta$):** $\mathcal{F}_{\text{safe}}(\theta) := \{\theta' \in \Theta : (\forall i,\, L_{\text{inc},i}(\theta') \le L_{\text{inc},i}(\theta)) \wedge L_{\text{new}}(\theta') < L_{\text{new}}(\theta)\} = \emptyset$.
  - **O4 (Numerical / Precision):** $\mathcal{F}_{\text{safe}} \neq \emptyset$ over exact $K$, yet the curvature-safe trust radius $r_{\text{safe}}(\theta)$ satisfies $r_{\text{safe}}(\theta) \le \epsilon_{\text{mach}} \|\theta\|_\infty$, so floating-point quantization $\mathrm{fl}(\theta + \delta) = \theta$ (or rounding noise violates preservation).
  - **O5 (Structural Capacity Exhaustion):** No function $f \in \mathcal{H}_P$ simultaneously satisfies $\forall i,\, L_{\text{inc},i}(f) \le L_{\text{inc},i}(f_\theta)$ and $L_{\text{new}}(f) < L_{\text{new}}(f_\theta)$.
  - **O6 (Inaccessible-but-Available Freedom):** $\neg\mathrm{O3}$ (globally safe better states exist in $\Theta$), yet the active $k$-step local optimizer operator $\mathcal{U}_k$ fails to enter $\mathcal{F}_{\text{safe}}(\theta)$ (blocked by O1, O2, O4, or metric/symmetry lock).
- **Mathematical Statement:**
  1. *(Exact Implication Lattice)* Over any parameterized realization $f : \Theta \to \mathcal{H}_P$:
     $$\mathrm{O5} \implies \mathrm{O3} \implies \mathrm{O2}, \qquad (\text{convex } L_{\text{inc},i} \text{ and } \mathrm{O1}) \implies \mathrm{O2}, \qquad \mathrm{O6} \iff \neg\mathrm{O3} \wedge (\mathcal{U}_k(\theta) \notin \mathcal{F}_{\text{safe}}(\theta)).$$
  2. *(Strict Pairwise Separations)* Every reverse implication fails:
     - **O2 $\not\Rightarrow$ O1:** At a positive-definite incumbent minimum $g_{\text{inc}} = 0, H_{\text{inc}} \succ 0$ (`L_inc(x,y) = x^2 + y^2`, `L_new = -x`), O1 is false ($\mathcal{C}_{\text{1st}}$ is an open halfspace), yet O2 holds for every nonzero step!
     - **O1 $\not\Rightarrow$ O3 (hence O1 + O6 coexist!):** On nonconvex $L_{\text{inc}}(\theta) = \theta^2(\theta - 2)^2$, $L_{\text{new}}(\theta) = -\theta$ at $\theta_0 = 1/2$, $L'_{\text{inc}}(1/2) = +3/2 > 0$ conflicts with $L'_{\text{new}}(1/2) = -1$ (so O1 holds!), yet $\theta' = 2$ achieves $L_{\text{inc}}(2) = 0 < 9/16$ and $L_{\text{new}}(2) = -2 < -1/2$ (so O3 is false and O6 holds!).
     - **O4 $\not\Rightarrow$ O1/O2/O3:** Safe exact step $r_{\text{safe}} = 10^{-9} < 2^{-24} \cdot 100$ is blocked purely by float32 rounding.
     - **O3 $\not\Rightarrow$ O5:** When parameterization $f(\Theta) \subsetneq \mathcal{H}_P$ misses feasible functions (e.g., collapsed symmetric slots), O3 holds on the restricted submanifold even though $\mathcal{H}_P$ has capacity.
- **Constructive Proof & Verification:** All exact witnesses verified in `verify_neon08.py` (`NEON08-D1`). $\blacksquare$
- **Computational Complexity:** Detecting O1 via Farkas LP/QP takes $O(\text{poly}(m, P))$; detecting O2 requires probing directional curvature $v^\top H_{\text{inc}} v$ via $O(1)$ Hessian-vector products; detecting O4 requires comparing $r_{\text{safe}}$ against $\epsilon_{\text{mach}} \|\theta\|_\infty$.
- **Complete Developmental Economics:** Misdiagnosing O6 (inaccessible freedom) as O5 (capacity exhaustion) wastes parameter expansion cost $\Delta P$; misdiagnosing O5 as O6 wastes unbounded search/reorganization compute.
- **Scope Limitations:** Certifying O3 globally on nonconvex deep networks is NP-hard in general; operational diagnostics certify sufficient witnesses of $\neg\mathrm{O3}$ (via constructive renewal) or exact O5 lower bounds (via `NEON08-D3`).
- **Falsifiable Prediction:** In GLM 5.4 at a stalled checkpoint, measuring `(O1 Farkas gap, O2 HVP curvature, O4 ULP ratio)` will distinguish whether reorganization (`D2`) or context/capacity lifting (`D3`) unlocks learning.

---

### Theorem `NEON08-D2` — Coordinate Reparameterization Invariance vs. Genuine Accessibility & Feasibility Expansion

- **Explicit Definitions:** Let $\psi : \widetilde{\Theta} \to \Theta$ be a smooth diffeomorphism (bijective reparameterization with invertible Jacobian $J_\psi(\tilde{\theta})$ everywhere), and let $\Psi : \Theta \to \Theta$ be a **function-preserving structural transformation** ($f_{\Psi(\theta)} \equiv f_\theta$ on all incumbent inputs) that consolidates redundant rank and reclaims nullspace pathways with asymmetric initialization (extending `CIE-FV02` `RenewableFreedom`).
- **Assumptions:** Differentiable losses; diagonal adaptive optimizer (e.g., Adam/AdamW with diagonal metric $M_t = \operatorname{diag}(d_1, \dots, d_P) \succ 0$).
- **Mathematical Statement (Sharp Dichotomy):**
  1. *(What Invertible Reparameterization CANNOT Change)* For **every** diffeomorphism $\theta = \psi(\tilde{\theta})$:
     - Global functional feasibility **O3** and structural capacity **O5** are strictly invariant;
     - Exact local first-order Farkas feasibility **O1** is strictly invariant: $\exists \tilde{\delta},\, (\forall i,\, \tilde{g}_i^\top \tilde{\delta} \le 0) \wedge \tilde{g}_{\text{new}}^\top \tilde{\delta} < 0 \iff \exists \delta,\, (\forall i,\, g_i^\top \delta \le 0) \wedge g_{\text{new}}^\top \delta < 0$.
  2. *(What Invertible Orthogonal/Linear Reparameterization GENUINELY Expands — Escaping O6 & O4)* For diagonal-preconditioned optimizers ($M_t$ diagonal) and coordinate-wise masks, a basis alignment $\theta = Q \tilde{\theta}$ ($Q$ orthogonal) **genuinely expands**:
     - Diagonal-preconditioned conditioning: when $Q$ diagonalizes coupled Hessian $H = Q \Lambda Q^\top$, the diagonal-preconditioned condition number collapses from $\kappa(\operatorname{diag}(H)^{-1/2} H \operatorname{diag}(H)^{-1/2}) \gg 1$ to **exactly $1$**;
     - Coordinate-mask preservation accessibility: an oblique protected subspace $\mathcal{U}_{\text{inc}}$ inaccessible to diagonal freezing becomes **exactly block-isolatable** at $O(P)$ mask cost;
     - Numerical precision floor **O4**: rescaling unbalanced coordinates raises $r_{\text{safe}} / (\epsilon_{\text{mach}}\|\tilde{\theta}\|_\infty)$ above $1$.
  3. *(What Function-Preserving Consolidation + Nullspace Reclamation GENUINELY Expands — Escaping O2!)* If an incumbent computation of effective rank $r < k$ is spread redundantly across $k$ channels (so every channel is active and suffers O2 positive curvature), a function-preserving consolidation $\Psi$ concentrating the incumbent into $r$ channels and initializing the $k - r$ freed channels asymmetrically ($u_{\text{free}} \neq 0, v_{\text{free}} = 0$, gated to $0$ on incumbent context) **strictly expands finite-step zero-degradation feasibility**: $\Delta L_{\text{inc}}(\Psi(\theta) + \delta) = 0$ to **all orders** in $\delta$ while $\Delta L_{\text{new}}(\Psi(\theta) + \delta) < 0$.
- **Constructive Proof:**
  1. By chain rule, $\tilde{g}_i = J_\psi^\top g_i$ and $\tilde{g}_{\text{new}} = J_\psi^\top g_{\text{new}}$. Since $J_\psi$ is invertible, the bijection $\delta = J_\psi \tilde{\delta}$ preserves every inner product: $\tilde{g}_i^\top \tilde{\delta} = g_i^\top (J_\psi \tilde{\delta}) = g_i^\top \delta$. Global image $\psi(\widetilde{\Theta}) = \Theta$ preserves O3 and O5 identically.
  2. Verified constructively in `verify_neon08.py` (`NEON08-D2`): for $H = \begin{pmatrix} 501 & 499 \\ 499 & 501 \end{pmatrix}$, diagonal preconditioning has $\kappa = 500$; rotating by $Q = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ yields $Q^\top H Q = \operatorname{diag}(2000, 4)$, so diagonal preconditioning achieves $\kappa = 1$!
  3. Verified constructively in `verify_neon08.py`: consolidating $y_{\text{inc}}(x) = (1 + 1)x$ into $(2 + 0)x$ leaves $y_{\text{inc}}$ unchanged and frees channel 2; with context gate $c_{\text{inc}} = 0, c_{\text{new}} = 1$ and asymmetric init $u = 1, v = 0$, any finite $\delta v = 1/2$ yields exact $\Delta y_{\text{inc}} = 0$ and $\Delta y_{\text{new}} = (1/2)x \neq 0$. $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Any smooth reparameterization can resolve a Farkas gradient conflict (O1) or a positive-curvature full-rank incumbent lock." Part 1 proves O1 is strictly diffeomorphism-invariant; Part 3 fails whenever $r = k$ (no redundant rank to consolidate — see `NEON08-D3`!).
- **Computational Complexity:** SVD/QR consolidation of a $k \times d$ layer costs $O(k^2 d)$; basis rotation costs $O(k d^2)$; amortized over $N_{\text{steps}}$ optimizer updates.
- **Complete Developmental Economics:** Reorganization is economically warranted iff $C_{\text{reorg}}$ is strictly less than the savings from faster convergence (reduced $\kappa$) + unlocked safe acquisition value.
- **Scope Limitations:** Exact zero-order preservation in Part 3 requires exact context gating ($c_{\text{inc}} = 0$); leaky gating $|c_{\text{inc}}| \le \varepsilon_{\text{gate}}$ produces bounded degradation $O(\varepsilon_{\text{gate}} \|\delta\|)$ (`CIE-FV02` `RenewableFreedom`).
- **Falsifiable Prediction:** Applying rank consolidation + asymmetric nullspace initialization before unfamiliar acquisition in GLM 5.4 will produce strictly higher retention at matched new-task accuracy than either raw AdamW or invertible random orthogonal reparameterization.

---

### Theorem `NEON08-D3` — Hard Capacity-Preservation Impossibility Boundary & Necessary Escape Dichotomy

- **Explicit Definitions:** Consider a linear-in-parameters (or contextual readout) layer $y(x) = W x$ with $W \in K^{d_{\text{out}} \times D}$, incumbent dataset $\{(x_i, y_i)\}_{i=1}^{n}$ of input span $\mathcal{X}_{\text{inc}} = \operatorname{span}(x_1, \dots, x_n)$ with effective rank $r_{\text{inc}} = \dim(\mathcal{X}_{\text{inc}}) \le D$, and new-task target $(x_{\text{new}}, y_{\text{new}})$ with nonzero current residual $e_{\text{new}} := y_{\text{new}} - W x_{\text{new}} \neq 0$.
- **Assumptions:** Exact incumbent preservation required ($\forall i,\, W' x_i = y_i$); fixed input representation $x \in K^D$ and fixed capacity $D$.
- **Mathematical Statement:**
  1. *(Hard Impossibility)* If $x_{\text{new}} \in \mathcal{X}_{\text{inc}}$ (which holds automatically whenever $r_{\text{inc}} = D$, full saturation!) and $e_{\text{new}} \neq 0$, then **no** parameter matrix $W' \in K^{d_{\text{out}} \times D}$ — regardless of optimizer, reparameterization, or reorganization — satisfies both $\forall i,\, W' x_i = y_i$ and $W' x_{\text{new}} = y_{\text{new}}$ (in fact, $W' x_{\text{new}} = W x_{\text{new}}$ is pinned identically!).
  2. *(Necessary Escape Dichotomy)* Achieving $L_{\text{new}} < \|e_{\text{new}}\|^2$ under these conditions **strictly requires** at least one of:
     - **(a) Context-Feature Lifting (Agent L):** Expanding the feature map $\phi(x, c) \in K^{D + \Delta D}$ using an internally inferred context signal $c$ so that $\phi(x_{\text{new}}, c_{\text{new}}) \notin \operatorname{span}\{\phi(x_i, c_i)\}$;
     - **(b) Structural Capacity Expansion:** Increasing $D \mapsto D + \Delta D$ ($\Delta D \ge 1$) with an independent input coordinate; or
     - **(c) Budgeted Preservation Relaxation:** Accepting strictly positive incumbent error $B_{\text{inc}} > 0$.
- **Constructive Proof:**
  1. Since $x_{\text{new}} \in \mathcal{X}_{\text{inc}}$, write $x_{\text{new}} = \sum_{i=1}^n \alpha_i x_i$. For any $W'$ preserving incumbents ($W' x_i = y_i = W x_i$), linearity forces $W' x_{\text{new}} = \sum \alpha_i W' x_i = \sum \alpha_i W x_i = W x_{\text{new}} \neq y_{\text{new}}$. Thus the augmented system $[X^\top \mid Y^\top]$ has strictly larger rank than $X^\top$ (verified in `verify_neon08.py`, `NEON08-D3`: $\operatorname{rank}(X) = 2 < \operatorname{rank}([X \mid y]) = 3$).
  2. Conversely, appending a context coordinate $c = 0$ on incumbents and $c = 1$ on the new task lifts $x_{\text{new}}$ outside $\mathcal{X}_{\text{inc}}$ and admits an exact zero-error solution ($w_{\text{lifted}} = [1, 2, 2]$ in `verify_neon08.py`). $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Full rank saturation ($r_{\text{inc}} = D$) is the ONLY cause of capacity impossibility." Even when $r_{\text{inc}} = 1 \ll D = 100$, if $x_{\text{new}} = 2 x_1$ with $y_{\text{new}} \neq 2 y_1$, impossibility still holds strictly unless context lifting separates $(x_{\text{new}}, c_{\text{new}})$ from $(x_1, c_1)$!
- **Computational Complexity:** Exact span-membership test via incremental QR/Gram-Schmidt projection residual $\|x_{\text{new}} - P_{\mathcal{X}_{\text{inc}}} x_{\text{new}}\|$ takes $O(D \cdot r_{\text{inc}})$.
- **Complete Developmental Economics:** Supplies an exact quantitative trigger for when to invoke zero-parameter-growth context routing vs. paying structural expansion cost $\Delta P$.
- **Scope Limitations:** Applies directly to linear readouts and linearized (NTK / tangent-space) regimes; nonlinear multi-layer networks can internally synthesize context features iff earlier layers have unpinned representation freedom.
- **Falsifiable Prediction:** In GLM 5.4, whenever a new task's readout features lie within the incumbent activation span with conflicting targets, gradient projection alone will stall at irreducible loss $\ge \|P_{\mathcal{X}_{\text{inc}}} e_{\text{new}}\|^2$, whereas injecting a verified context-gating feature will reduce residual to $\approx 0$ at 95%+ retention.

---

## 6. Investigation C — Operational Computational Geometry

*(Agents C, A, H)*

### Theorem `NEON08-C1` — Strict Automorphism Hierarchy & Margin Stability Criterion *(Explaining BENCH32's 28/30 Split)*

- **Explicit Definitions:** Let $\mathcal{R}$ be a space of problem representations, $\mathrm{Sem} : \mathcal{R} \to \mathcal{M}$ the semantic interpretation map, $J : \mathcal{A} \times \mathcal{R} \to K_{\ge 0}$ the operational execution cost vector (aggregating depth, search steps, condition number, memory, and contraction steps), and $a^*(r) := \arg\min_{a \in \mathcal{A}} J(a, r)$ (assumed unique at $r$ with runner-up margin $M(r) := \min_{a \neq a^*(r)} (J(a, r) - J(a^*(r), r)) > 0$). Define three bijection groups on $\mathcal{R}$:
  - $\operatorname{Aut}_{\text{sem}} := \{\phi \in \operatorname{Bij}(\mathcal{R}) : \mathrm{Sem} \circ \phi = \mathrm{Sem}\}$ *(semantic equivalences)*;
  - $\operatorname{Aut}_{\text{dec}} := \{\phi \in \operatorname{Aut}_{\text{sem}} : \forall r,\, a^*(\phi(r)) = a^*(r)\}$ *(decision-preserving equivalences)*;
  - $\operatorname{Aut}_{\text{op}} := \{\phi \in \operatorname{Aut}_{\text{sem}} : \forall a, r,\, J(a, \phi(r)) = J(a, r)\}$ *(operational equivalences)*.
- **Assumptions:** Unique minimizer $a^*(r)$ on domain $\mathcal{R}_0 \subseteq \mathcal{R}$ (for tie-breaking, generalize $a^*$ to set-valued $\arg\min$).
- **Mathematical Statement:**
  1. *(Strict Subgroup Chain)* $\operatorname{Aut}_{\text{op}} \le \operatorname{Aut}_{\text{dec}} \le \operatorname{Aut}_{\text{sem}}$ are subgroups of $\operatorname{Bij}(\mathcal{R})$, and there exist finite representation spaces where **both inclusions are strict**: $\operatorname{Aut}_{\text{op}} \lneq \operatorname{Aut}_{\text{dec}} \lneq \operatorname{Aut}_{\text{sem}}$.
  2. *(Exact Margin Stability Criterion — Explaining BENCH32's 28/30 vs. 0/30)* Let $\eta(\phi, a, r) := |J(a, \phi(r)) - J(a, r)|$ be the operational distortion induced by semantic relabeling $\phi \in \operatorname{Aut}_{\text{sem}}$. Then:
     $$\Big(\forall a \neq a^*(r),\; \eta(\phi, a^*(r), r) + \eta(\phi, a, r) < J(a, r) - J(a^*(r), r)\Big) \;\implies\; a^*(\phi(r)) = a^*(r).$$
     Conversely, whenever a relabeling shifts costs strictly beyond the margin ($\Delta J(a^*(r)) - \Delta J(a) > J(a, r) - J(a^*(r), r)$), $\phi \in \operatorname{Aut}_{\text{sem}} \setminus \operatorname{Aut}_{\text{dec}}$ reverses the optimal strategy!
- **Constructive Proof:**
  1. Closure under composition and inverses follows directly from equality preservation of $\mathrm{Sem}$, $a^*$, and $J$. Strictness is proved constructively in `verify_neon08.py` (`NEON08-C1`): on a cyclic group of 30 semantic relabelings ($\mathbb{Z}_{30}$) with base costs $(100, 130)$ (margin $30$), exactly $2$ relabelings lie in $\operatorname{Aut}_{\text{op}}$, $28/30$ alter operational cost ($\eta \in [1, 7]$, so $\eta_0 + \eta_1 \le 14 < 30$), and $0/30$ reverse the winner; extending the group with a high-distortion relabeling ($\Delta J_0 = +20, \Delta J_1 = -15$) shifts costs to $(120, 115)$ and flips the winner to $a_1$!
  2. By triangle inequality: $J(a, \phi(r)) - J(a^*(r), \phi(r)) \ge (J(a, r) - \eta(\phi, a, r)) - (J(a^*(r), r) + \eta(\phi, a^*(r), r)) = (J(a, r) - J(a^*(r), r)) - (\eta(\phi, a, r) + \eta(\phi, a^*(r), r)) > 0$. $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Semantic equivalence preserves operational cost" (refuted by 28/30 in BENCH32 and our exact witness) AND *claim refuted:* "Semantic equivalence always preserves preferred strategy" (refuted by our margin-violation witness $(120, 115)$!).
- **Computational Complexity:** Operational stability check across $k$ test relabelings costs $O(k \cdot |\mathcal{A}|)$.
- **Complete Developmental Economics:** Explains why **canonicalizing representations within $\operatorname{Aut}_{\text{sem}}$** (searching for $\phi^* = \arg\min_{\phi \in \operatorname{Aut}_{\text{sem}}} J(a^*, \phi(r))$) is a *genuinely new source of cost savings* orthogonal to strategy selection!
- **Scope Limitations:** Requires operational cost $J$ to be measurable across relabelings.
- **Falsifiable Prediction:** On BENCH32's 30 relabelings, deliberately constructing a relabeling whose distortion exceeds the empirical strategy margin $M(r)$ will induce winner reversals (breaking BENCH32's 0/30 observation), while canonicalizing toward the lowest-cost relabeling in $\operatorname{Aut}_{\text{sem}}$ will unlock cost savings *strictly exceeding* BENCH32's 4.08% selection ceiling.

---

### Theorem `NEON08-C2` — Profitable Representation Transformation & Decision-Sufficient Lossy Quotients

- **Explicit Definitions:** A representation transformation $T : \mathcal{R} \to \mathcal{R}'$ has discovery cost $C_{\text{disc}}(T)$, construction cost $C_{\text{build}}(T)$, per-step maintenance cost $M_T$, and per-instance encoding cost $c_{\text{enc}}(T)$. $T$ is **semantically lossless** if $\exists \mathrm{Dec},\, \mathrm{Sem}(\mathrm{Dec}(T(r))) = \mathrm{Sem}(r)$; $T$ is a **decision-sufficient lossy quotient** for task family $\mathcal{T}_1$ if $\mathrm{Sem}(r)$ is *not* recoverable from $T(r)$, yet $T(r_1) = T(r_2) \implies a^*_{\mathcal{T}_1}(r_1) = a^*_{\mathcal{T}_1}(r_2)$.
- **Mathematical Statement:**
  1. *(N&S Amortization of Operational Representation Discovery)* Over $N$ instances drawn from $\mu$, autonomously discovering and deploying $T$ yields strictly positive net developmental value **if and only if**
     $$N \cdot \Big(\mathbb{E}_\mu\big[J(a^*(r), r) - J(a^*(T(r)), T(r))\big] - c_{\text{enc}}(T) - M_T\Big) \;>\; C_{\text{disc}}(T) + C_{\text{build}}(T).$$
  2. *(Information-Compression Advantage & Downstream Failure Boundary of Lossy Quotients)* Any semantically lossless representation requires bit-width $\ge \lceil \log_2 |\mathrm{Sem}(\mathcal{R})| \rceil$, whereas a decision-sufficient lossy quotient requires only $\lceil \log_2 |\mathcal{R} / \!\!\sim_{\text{dec}}(\mathcal{T}_1)| \rceil$ bits (exponentially smaller when $|\mathcal{R}/\!\!\sim_{\text{dec}}| \ll |\mathcal{M}|$). However, reusing a lossy quotient $T$ on a second task $\mathcal{T}_2$ is decision-sufficient **if and only if** $\ker(T) \subseteq \;\sim_{\text{dec}}(\mathcal{T}_2)$; otherwise irreducible collision error occurs.
- **Constructive Proof & Counterexample:** Direct accounting for Part 1; Pigeonhole Principle for bit-width lower bounds in Part 2. Verified constructively in `verify_neon08.py` (`NEON08-C2`): mapping $(x_1, x_2) \in \{0,\dots,7\}^2$ (64 semantic states, 6 bits) to $\operatorname{sign}(x_1 - x_2)$ (3 states, 2 bits) is 100% decision-sufficient for "choose larger coordinate", yet collides $(3, 1)$ and $(2, 1)$ (both map to $+1$) which have opposite parity $x_1 + x_2 \bmod 2$ on Task 2! $\blacksquare$
- **Computational Complexity:** Quotient verification over $N_{\text{cal}}$ calibration instances takes $O(N_{\text{cal}} \log N_{\text{cal}})$ by hashing quotient classes and checking action consistency.
- **Complete Developmental Economics:** Forces full accounting of discovery, construction, encoding, and maintenance costs; explains why permanent memory should retain lossless structural generators (`K_struct`) while caching fast lossy quotients only for high-frequency decision loops.
- **Scope Limitations:** Assumes representation encoding cost $c_{\text{enc}}(T)$ is additive with execution cost.
- **Falsifiable Prediction:** In CNP, caching a low-bit decision-sufficient quotient for high-frequency strategy routing will beat lossless constraint encoding in total compute per decision on Task 1, while failing on a non-coarsened Task 2 unless the lossless base representation is retained.

---

## 7. Investigation E (Priority 4) — Autonomous Developmental Geometry

*(Agents A, L, C — Explaining GLM01 Exp E)*

### Theorem `NEON08-E1` — The Transport-Bandwidth vs. Passive-Orthogonality Paradox

- **Explicit Definitions:** Consider a multi-phase neural computation with hidden state $h \in K^d$ partitioned into mode/phase storage subspaces $\mathcal{U}_r, \mathcal{U}_s \subseteq K^d$ with orthogonal projectors $P_r, P_s$, and transition operator $W \in K^{d \times d}$.
  - **Passive Storage Orthogonality:** $P_s P_r = 0$ (zero static subspace overlap).
  - **Hard Block-Diagonal Masking (as in GLM01 `E3`/`E5`):** $P_s P_r = 0$ **and** $P_s W P_r = 0$ (zero cross-block weight coupling).
  - **Directed Cross-Phase Transport Operator:** $W_{r \to s} := P_s W P_r$, with **transport bandwidth** $r_{\text{tr}}(W; r \to s) := \operatorname{rank}(P_s W P_r)$.
- **Assumptions:** Target multi-phase computation requires approximating a ground-truth linear/linearized cross-phase map $T^*_{r \to s} : \mathcal{U}_r \to \mathcal{U}_s$ with singular values $\sigma_1 \ge \dots \ge \sigma_{r_{\text{req}}} > 0$.
- **Mathematical Statement:**
  1. *(Hard-Mask Impossibility — Explaining GLM01 `E3 = 0.073` & `E5 = 0.027`)* Under hard block-diagonal masking ($P_s W P_r = 0$), passive subspace overlap is identically $0$, **yet** for any target requiring rank $r_{\text{req}} \ge 1$ inter-phase information flow, the Frobenius approximation error satisfies the exact irreducible lower bound:
     $$\|P_s W P_r - T^*_{r \to s}\|_F^2 \;=\; \|T^*_{r \to s}\|_F^2 \;=\; \sum_{j=1}^{r_{\text{req}}} \sigma_j^2(T^*_{r \to s}) \;>\; 0.$$
     Thus passive orthogonality ($P_s P_r = 0$) and high effective rank within disconnected blocks are **neither sufficient nor harmless** for compositional competence.
  2. *(Necessary & Sufficient Joint Condition — Directed Transport-Orthogonality)* A geometry $(\mathcal{U}_r, \mathcal{U}_s, W)$ achieves **simultaneously** zero static storage collision ($P_s P_r = 0$) AND zero cross-phase approximation error ($P_s W P_r = T^*_{r \to s}$) **if and only if** the storage subspaces are orthogonal ($P_s P_r = 0$) **and** the off-diagonal directed transport block $W_{r \to s}$ is unmasked with rank $\ge r_{\text{req}}$.
  3. *(Why Empirical SVD Transfer `E4` and Soft Orthogonality `E6` Succeed)* Let $U_{\text{SVD}}$ be the empirical singular basis extracted from developmental traces of $T^*_{r \to s}$. Transforming coordinates by $U_{\text{SVD}}$ preserves full transport rank $r_{\text{tr}} = r_{\text{req}}$ while diagonalizing the signal covariance (cutting diagonal-optimizer condition number as in `NEON08-D2`). Soft orthogonality $\lambda_{\text{orth}} \|U_s^\top U_r\|_F^2$ suppresses unnecessary overlap while permitting gradient pressure $-\nabla_W L_{\text{task}}$ to hold open the required rank-$r_{\text{req}}$ transport bridges whenever $\sigma_j^2 > O(\lambda_{\text{orth}})$.
- **Constructive Proof & Verification:** Part 1 is immediate from $P_s W P_r = 0$ and the Eckart-Young-Mirsky identity (for general rank-$k < r_{\text{req}}$ masked transport, error is $\ge \sum_{j=k+1}^{r_{\text{req}}} \sigma_j^2$). Part 2 is verified constructively in exact `Rat` arithmetic in `verify_neon08.py` (`NEON08-E1`): on $K^4$ with $U_r = \operatorname{span}(e_0, e_1)$, $U_s = \operatorname{span}(e_2, e_3)$, $T^*_{r \to s} = I_2$: hard block-diagonal $W_{\text{hard}}$ has overlap $0$, transport rank $0$, and irreducible squared error $2$; directed transport-orthogonal $W_{\text{dir}}$ has storage overlap $0$, transport rank $2$, and squared error $0$! $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Zero subspace overlap ($\text{overlap} = 0$) guarantees non-destructive multi-task learning." Directly refuted by `W_hard` above and empirically mirrored by GLM01 `E3` (`overlap = 0.000`, `sealed = 0.073`) and `E5` (`sealed = 0.027`).
- **Computational Complexity:** Empirical transport SVD over $n$ trace vectors in $K^d$ costs $O(n d \min(n, d))$.
- **Complete Developmental Economics:** Researcher-imposed hard geometric masks destroy task value whenever they sever unknown cross-phase dependencies; empirical trace-extracted bases (`E4`) pay a one-time $O(n d^2)$ extraction cost and yield $10\times$ faster emergence (per GLM01 Exp E).
- **Scope Limitations:** Applies to multi-phase/compositional tasks where phase $s$ depends on phase $r$; for genuinely independent non-interacting tasks ($T^*_{r \to s} = 0$), hard block isolation *is* optimal!
- **Falsifiable Prediction:** In GLM 5.4, modifying `E3`'s hard block mask to keep storage subspaces orthogonal while unblocking *only* the directed off-diagonal transport block $U_s W U_r^\top$ will lift `E3` from `0.073` to match or exceed `E4`/`E6` (`≥ 0.200`) while maintaining near-zero static overlap!

---

### Theorem `NEON08-E2` — Autonomous Trace-Driven Geometry Discovery & Economic Geometry Selection Criterion

- **Explicit Definitions:** From observed developmental traces $\{(h_t^{(j)}, g_{\text{new}}^{(j)}, g_{\text{inc}}^{(j)})\}_{j=1}^n$, form three empirical Gramians: signal covariance $G_{\text{sig}} = \frac{1}{n}\sum h_t h_t^\top$, cross-phase transport covariance $G_{\text{tr}} = \frac{1}{n}\sum h_{t+1} h_t^\top$, and incumbent sensitivity Gramian $G_{\text{inc}} = \frac{1}{n}\sum g_{\text{inc}} g_{\text{inc}}^\top$. Define the **Task-Dependent Economic Geometry Selection Functional** over candidate subspace/basis decompositions $U$:
  $$\mathcal{J}_{\text{geom}}(U) := \alpha_{\text{acc}} \mathrm{Acc}(U; G_{\text{sig}}) + \alpha_{\text{tr}} \mathrm{BW}(U; G_{\text{tr}}) + \alpha_{\text{pl}} \mathrm{Plast}(U; G_{\text{inc}}^\perp) - \alpha_{\text{pres}} \mathrm{Couple}(U; G_{\text{inc}}) - C_{\text{disc}}(U),$$
  where $\mathrm{BW}(U; G_{\text{tr}}) = \operatorname{rank}_\tau(P_{\text{dst}} G_{\text{tr}} P_{\text{src}})$ measures preserved transport bandwidth, $\mathrm{Couple}$ measures incumbent projection energy, and $C_{\text{disc}}(U)$ is the full discovery + rotation + maintenance cost.
- **Mathematical Statement:**
  1. *(Failure of Orthogonality-Only Selection)* Setting $\alpha_{\text{tr}} = 0$ (selecting purely by orthogonality/preservation coupling) strictly prefers zero-transport hard masks over transport-preserving bases whenever $\alpha_{\text{pres}} \cdot \Delta \mathrm{Couple} > \alpha_{\text{acc}} \cdot \Delta \mathrm{Acc}$, causing compositional task failure.
  2. *(Task-Dependent Pareto Optimality)* Whenever task composition requires rank $r_{\text{req}}$ transport with value $V_{\text{comp}}$ per rank unit, setting $\alpha_{\text{tr}} \ge V_{\text{comp}}$ guarantees that the maximizer of $\mathcal{J}_{\text{geom}}$ strictly prefers empirical transport-aligned SVD transfer (`E4`-type) and soft orthogonality (`E6`-type) over hard block masking (`E3`-type), and triggers autonomous geometry extraction **iff** expected accelerated-convergence savings exceed $C_{\text{disc}}(U)$.
- **Constructive Proof & Verification:** Exact rational verification in `verify_neon08.py` (`NEON08-E2`) reproduces the exact GLM01 Exp E ordering: naive orthogonality-only ($\alpha_{\text{tr}}=0$) picks `G_hard` (`3 > -4 > -15`), whereas transport-aware $\mathcal{J}_{\text{geom}}$ ranks `G_svd (20) > G_soft (18) > G_hard (5)`! $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Empirical SVD transfer (`E4`) always dominates soft orthogonality (`E6`)." When the target task's active transport subspace is orthogonal to the historical trace Gramian $G_{\text{tr}}$ (novel distribution shift), fixed `E4` extraction has $\mathrm{BW} = 0$ and pays $C_{\text{disc}}$ for negative net value, whereas adaptive `E6` (soft orthogonality) discovers the new transport subspace dynamically!
- **Computational Complexity:** Incremental trace Gramian accumulation is $O(d^2)$ per step; scoring $K$ candidate geometries is $O(K d^3)$ (negligible for $d \le 256$).
- **Complete Developmental Economics:** Unifies accessibility, transport rank, plasticity, preservation, and extraction cost into a single decision rule for Agent A and Agent H.
- **Scope Limitations:** Assumes trace Gramians are estimated over a representative warmup window ($n \ge O(d)$ samples to avoid rank-starved covariance estimates).
- **Falsifiable Prediction:** Scoring candidate geometries via $\mathcal{J}_{\text{geom}}$ at step 200 in GLM 5.4 will predict the final sealed accuracy ordering (`E4 > E6 > E3/E5`) before training completes, and will switch preference to `E6` on out-of-distribution tasks whose trace SVD has low alignment with the new task.

---

## 8. Investigation F (Priority 5) — Predictive Developmental Dynamics

*(Agents J 2.0, H, V)*

### Theorem `NEON08-F1` — Training-Loss Blindness, Counterfactual Justification Under Misspecification & Transferable Invariants

- **Explicit Definitions:** Let $z_t = (L_{\text{tr}, t}, \mathrm{Acq}_t, \mathrm{Acc}_t, \mathrm{Pres}_t, \mathrm{Stag}_t, \mathrm{Instab}_t, \mathrm{Reorg}_t, \mathrm{FutCost}_t)$ be the full developmental state vector. Let a counterfactual predictor $\widehat{\Delta V}(u)$ estimate the net developmental value of intervention $u \in \mathcal{U}$ relative to baseline $u_0$, at total diagnostic + prediction cost $C_{\text{pred}} > 0$, with certified epistemic estimation uncertainty $\sigma_{\text{est}}(u) \ge 0$ and model-misspecification bias bound $\beta_{\text{mis}}(u) \ge 0$ (meaning $|\widehat{\Delta V}(u) - \Delta V_{\text{true}}(u)| \le \sigma_{\text{est}}(u) + \beta_{\text{mis}}(u)$), and separate preservation risk estimator $\widehat{\rho}(u)$ with bound $\beta_{\text{mis},\rho}(u)$.
- **Mathematical Statement:**
  1. *(Training-Loss Blindness)* Predicting training loss $L_{\text{tr}}(t)$ identically for all $t \in \{0,\dots,T\}$ provides **zero** guarantee against preservation failure, inaccessible representations, or numerical instability: there exist pairs of trajectories with $L_{\text{tr}}^{(1)}(t) \equiv L_{\text{tr}}^{(2)}(t)$ for all $t$ where $\mathrm{Pres}_T^{(1)} = 0$ (exact preservation) while $\mathrm{Pres}_T^{(2)} \to \infty$ (catastrophic forgetting).
  2. *(Sufficient — and Worst-Case Necessary — Justification Under Uncertainty & Misspecification)* Executing predicted intervention $u^*$ over baseline $u_0$ is guaranteed to yield **strictly positive worst-case net developmental value** while respecting preservation budget $B_{\text{inc}}$ whenever:
     $$\widehat{\Delta V}(u^*) - \widehat{\Delta V}(u_0) \;>\; C_{\text{pred}} + \sigma_{\text{est}}(u^*) + \sigma_{\text{est}}(u_0) + \beta_{\text{mis}}(u^*) + \beta_{\text{mis}}(u_0), \qquad \widehat{\rho}(u^*) + \beta_{\text{mis},\rho}(u^*) \;\le\; B_{\text{inc}}.$$
     Conversely, whenever the worst-case inequality fails, there exists an admissible true model within the uncertainty + misspecification ball under which acting on $u^*$ produces strictly negative net value or violates preservation!
  3. *(Scale- and Orthogonal-Invariant Developmental Observables)* For any positive scalar $c > 0$ and orthogonal matrix $Q$ ($Q^\top Q = I$), the dimensionless **Preservation-Plasticity Alignment Ratio**
     $$\gamma_{\text{pp}}^2(\theta) := \frac{\|\Pi_{\mathcal{C}_{\text{inc}}} g_{\text{new}}\|_2^2}{\|g_{\text{new}}\|_2^2} \;\in\; [0, 1]$$
     is **strictly invariant** under $(\tilde{g}_{\text{new}}, \tilde{g}_{\text{inc}}) = (c Q g_{\text{new}}, c Q g_{\text{inc}})$, providing an architecture- and scale-transferable predictor of safe plastic progress (unlike raw gradient norms or raw loss magnitudes).
- **Constructive Proof & Verification:**
  1. Verified in `verify_neon08.py` (`NEON08-F1`): trajectories $(1 - t/4, 0)$ vs. $(1 - t/4, t)$ have identical $L_{\text{tr}}(t) = (1 - t/4)^2$ for $t = 0,\dots,4$, while $L_{\text{inc}}(4) = 0$ vs. $16$.
  2. By triangle inequality, $\Delta V_{\text{true}}(u^*) - \Delta V_{\text{true}}(u_0) - C_{\text{pred}} \ge (\widehat{\Delta V}(u^*) - \sigma_{\text{est}}(u^*) - \beta_{\text{mis}}(u^*)) - (\widehat{\Delta V}(u_0) + \sigma_{\text{est}}(u_0) + \beta_{\text{mis}}(u_0)) - C_{\text{pred}} > 0$. Adversary achieving equality on the error bounds proves worst-case necessity.
  3. Since $Q$ preserves inner products and $c > 0$ cancels in numerator and denominator: $\frac{\|\Pi_{c Q g_{\text{inc}}}(c Q g_{\text{new}})\|^2}{\|c Q g_{\text{new}}\|^2} = \frac{c^2 \|Q \Pi_{g_{\text{inc}}} g_{\text{new}}\|^2}{c^2 \|Q g_{\text{new}}\|^2} = \gamma_{\text{pp}}^2$ (verified exact `16/25 == 16/25` in `verify_neon08.py`). $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "A low-error ridge regression predictor over 2 calibration tasks justifies intervention without a separate preservation risk bound." Directly refuted by GLM01 Exp F, where the ridge meta-selector omitted the preservation constraint ($\beta_{\text{mis},\rho}$ unbounded!) and picked `S2`, causing retention collapse to `0.091/0.151`!
- **Computational Complexity:** Computing $\gamma_{\text{pp}}^2$ across $m$ incumbent gradients costs $O(m^2 P)$ via Gram-Schmidt/QR (or $O(P)$ for single aggregated incumbent gradient).
- **Complete Developmental Economics:** A predictor that costs $C_{\text{pred}}$ must beat baseline $u_0$ *after* paying $C_{\text{pred}}$ plus its own uncertainty + misspecification margins; otherwise abstaining (executing $u_0$) is strictly more economical.
- **Scope Limitations:** Tightly bounding $\beta_{\text{mis}}$ out-of-distribution requires conservative conformal/adversarial calibration on holdout task shifts.
- **Falsifiable Prediction:** Across different random seeds and hidden widths in GLM 5.4, $\gamma_{\text{pp}}^2$ measured at step 10 will predict final safe acquisition gain with significantly higher cross-architecture correlation ($R^2$) than initial training loss or raw gradient norm.

---

## 9. Investigation G — Knowledge Amplification

*(Agents S 2.0, C, L, H)*

### Theorem `NEON08-G1` — Four-Category Knowledge Store, Super-Additive Complementarity & Congestion Turnaround

- **Explicit Definitions:** Partition an agent's persistent knowledge store into four typed registries $K = (K_{\text{comp}}, K_{\text{struct}}, K_{\text{dev}}, K_{\text{meta}})$:
  1. $K_{\text{comp}}$ *(Computational knowledge)*: executable task primitives and procedures;
  2. $K_{\text{struct}}$ *(Structural knowledge)*: invariants, symmetries, reusable subspaces, canonical representations;
  3. $K_{\text{dev}}$ *(Developmental knowledge)*: factored intervention strategies, predictive invariants, probe policies;
  4. $K_{\text{meta}}$ *(Meta-developmental knowledge)*: strategy constructors $\mathcal{K}$, geometry discovery rules, factorization operators.
  Define **net developmental utility**:
  $$U_{\text{net}}(K) := V(K) + C_{\text{saved}}(K) - I_{\text{ret}}(K) - M_{\text{maint}}(K) - \Phi_{\text{cap}}(|K|),$$
  accounting explicitly for gross capability value $V$, discounted future acquisition savings $C_{\text{saved}}$, retrieval/routing interference $I_{\text{ret}}$, preservation/monitoring maintenance $M_{\text{maint}}$, and finite-capacity congestion $\Phi_{\text{cap}}$. Define the **Complementarity Functional** between existing store $K$ and newly acquired knowledge $\Delta K$:
  $$\Gamma(K, \Delta K) := U_{\text{net}}(K \cup \Delta K) - U_{\text{net}}(K) - U_{\text{net}}(\Delta K) + U_{\text{net}}(\emptyset).$$
- **Mathematical Statement:**
  1. *(Necessary & Sufficient Knowledge Amplification Law)* Acquiring $\Delta K$ strictly amplifies the utility of existing knowledge $K$ ($\Gamma(K, \Delta K) > 0$) **if and only if** the joint compositional + marginal-acquisition-cost synergy strictly exceeds the incremental interference, maintenance, and capacity-congestion interaction:
     $$\Delta_{\text{int}} V(K, \Delta K) + \Delta_{\text{int}} C_{\text{saved}}(K, \Delta K) \;>\; \Delta_{\text{int}} I_{\text{ret}}(K, \Delta K) + \Delta_{\text{int}} M_{\text{maint}}(K, \Delta K) + \Delta_{\text{int}} \Phi_{\text{cap}}(K, \Delta K),$$
     where $\Delta_{\text{int}} f(A, B) := f(A \cup B) - f(A) - f(B) + f(\emptyset)$.
  2. *(Additive Growth vs. Compositional Amplification Separation)*
     - If $K$ consists of $n$ untyped isolated procedures in $K_{\text{comp}}$ (no shared interface), capability grows **additively**: $V = O(n)$ and $\Delta_{\text{int}} V = 0$, so positive interference forces $\Gamma \le 0$!
     - If $K_{\text{struct}}$ contains $n_1$ shared-interface encoders/representations and $K_{\text{comp}}$ contains $n_2$ typed operators composing over that interface, reachable procedures scale **multiplicatively** as $\Omega(n_1 \cdot n_2)$ (and $\Omega(n_2^k)$ for $k$-step typed pipelines), cutting marginal acquisition cost of each composite task from $C_{\text{scratch}}$ to wiring cost $C_{\text{wire}} \ll C_{\text{scratch}}$ and yielding $\Gamma(K_1, K_2) = \Theta(n_1 n_2) > 0$!
  3. *(Super-Linear Congestion Turnaround Impossibility)* Whenever retrieval interference or capacity congestion grows super-linearly in store size ($I_{\text{ret}}(n) + \Phi_{\text{cap}}(n) = \Omega(n^\alpha)$, $\alpha > 1$) while marginal compositional fan-out per added primitive is bounded above by $O(n^{\beta})$ with $\beta < \alpha - 1$, there exists a finite **congestion horizon** $n^*$ beyond which every uncompressed addition yields strictly negative marginal net utility — proving that **structural compression / abstraction** ($K_{\text{struct}}$) is mathematically required to sustain unbounded cumulative amplification!
- **Constructive Proof & Verification:** Part 1 follows by linearity of the second-difference operator $\Delta_{\text{int}}$ applied to $U_{\text{net}}$. Parts 2 & 3 are verified in exact `Rat` arithmetic in `verify_neon08.py` (`NEON08-G1`): with $V(n_1, n_2) = 10 n_1 n_2$, $I_{\text{ret}}(n) = \frac{1}{2} n^2$, $M(n) = 2n$, combining 3 encoders + 3 operators gives $\Gamma = +81 > 0$; under cubic retrieval drag $I_{\text{ret}}(n) = n^3 / 4$ at fixed $n_1 = 2$, adding the 6th operator ($n: 7 \to 8$) yields strictly negative marginal utility $-97/4 < 0$! $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Acquiring any verified correct primitive always increases net system utility." Refuted by the congestion turnaround witness (`-97/4 < 0`) whenever retrieval interference + maintenance exceeds marginal value.
- **Computational Complexity:** Exact complementarity screening of candidate $\Delta K$ against $r$ active interface clusters costs $O(r)$ interface-compatibility checks.
- **Complete Developmental Economics:** Separates hoarding facts (additive growth + quadratic retrieval drag) from acquiring high-leverage structural/developmental abstractions (`K_struct`, `K_dev`, `K_meta`).
- **Scope Limitations:** Assumes well-defined interface typing for compositional counting; soft neural composition has partial reliability $\gamma \in (0, 1)$, scaling $k$-step value by $\gamma^k$.
- **Falsifiable Prediction:** In GLM 5.4, acquiring a shared intermediate representation (`K_struct`, e.g., canonical 2-digit place-value encoder fixing `D-Reuse-2`'s length generalization failure!) will multiply the accuracy of *previously acquired* arithmetic primitives without retraining those primitives, exhibiting $\Gamma > 0$.

---

## 10. Investigation H (Priority 6) — Recursive Developmental Improvement

*(Agents S 2.0, V, H, N — Unifying Theory)*

### Theorem `NEON08-H1` — Five-Level Recursive Hierarchy, Strong Non-Triviality Criterion & Sustainability / Failure-Mode Law

- **Explicit Definitions (Five-Level Hierarchy):** Strictly distinguish five levels of improvement in a developmental intelligence $\mathfrak{D}_t = (\theta_t, \mathcal{L}_t, \mathcal{B}_t, \mathcal{J}_t, \mathcal{M}_t)$:
  - **Level 0 (Task Execution):** Improving task weights $\theta_t \to \theta_{t+1}$ via fixed training loop $\mathcal{L}_0$. *(Ordinary training — explicitly EXCLUDED from recursive improvement!)*
  - **Level 1 (Acquisition Mechanism $\mathcal{L}_t$):** Improving the optimizer/update rule (e.g., factored `S4` or `PreservingAdamW` + consolidation).
  - **Level 2 (Strategy Construction $\mathcal{B}_t$):** Improving how new strategies $\sigma \notin \mathcal{A}_t$ are synthesized (`NEON08-B1..B3`).
  - **Level 3 (Developmental Judgment $\mathcal{J}_t$):** Improving decision-specific observation, EVDSI stopping, and counterfactual prediction (`NEON08-A1..A2`, `F1`).
  - **Level 4 (Meta-Acquisition $\mathcal{M}_t$):** Improving the discovery operators $\mathcal{K}$ and geometry extractors that synthesize $\mathcal{L}_t, \mathcal{B}_t, \mathcal{J}_t$ themselves (`NEON08-B4`, `E2`).

- **Strong Non-Trivial Definition — Verified Recursive Developmental Improvement (VRDI):**  
  A cycle $\mathfrak{D}_t \to \mathfrak{D}_{t+1}$ qualifies as **VRDI** at level $\ell \ge 1$ **if and only if**, evaluated by an **independently locked verifier** $\mathcal{V}_{\text{lock}}$ (outside the write-set of $\mathcal{M}_t$) on a held-out **future developmental task family** $\mathcal{T}_{\text{next}}$ under **matched total resource budget** $R_{\text{tot}}$ (charging ALL construction, probing, reorganization, maintenance, and verification costs) and **strict incumbent preservation** ($\forall i \in \mathcal{I}_{\text{inc}},\, \Delta L_{\text{inc}, i} \le B_i$):
  1. Net developmental efficiency strictly improves: $\eta_{\text{dev}}(\mathfrak{D}_{t+1}; \mathcal{T}_{\text{next}}, R_{\text{tot}}) > \eta_{\text{dev}}(\mathfrak{D}_t; \mathcal{T}_{\text{next}}, R_{\text{tot}})$; AND
  2. $\mathfrak{D}_{t+1}$ strictly outperforms a **matched-budget Level-0 control** $\mathfrak{D}_t^{\text{L0}}$ that spends the exact same total compute $R_{\text{tot}}$ purely on ordinary weight training with frozen mechanisms $(\mathcal{L}_t, \mathcal{B}_t, \mathcal{J}_t, \mathcal{M}_t)$.

- **Mathematical Statement:**
  1. *(Necessary & Sufficient Multi-Step VRDI Sustainability Law)* A finite system sustains $K$ consecutive VRDI cycles $t = 0, \dots, K-1$ **if and only if** at every cycle $t$:
     - **(C1) Constructive Escape Surplus:** $\Delta V_{\text{const}}(t) > C_{\text{inv}}(t) + F_{\text{build}}(t) + C_{\text{verif}}(t)$ (`NEON08-B1/B4/A2`);
     - **(C2) Renewable Safe Plasticity:** $\mathcal{F}_{\text{safe}}(t) \neq \emptyset$ (either natively or restored via structural consolidation / context lifting, `NEON08-D2/D3`);
     - **(C3) Positive Net Knowledge Amplification:** $\Gamma(K_t, \Delta K_t) > 0$ (structural compression prevents congestion turnaround, `NEON08-G1`);
     - **(C4) Locked Verification Integrity:** $\mathcal{V}_{\text{lock}}$ remains uncorrupted and causally faithful to true competence and preservation.
  2. *(Five Fundamental Impossibility & Failure-Mode Theorems)*
     - **F1 (Finite Developmental Ceiling):** On any fixed capacity $P$ with bounded maximum task value $V_{\max} < \infty$ and non-vanishing minimum verification + probe floor $c_{\min} > 0$, strictly positive VRDI cycles MUST terminate in at most
       $$K_{\max} \;\le\; \left\lfloor \frac{V_{\max} - V_0}{c_{\min}} \right\rfloor$$
       steps unless external task horizon or physical capacity expands!
     - **F2 (Verification Erosion Impossibility):** If $\mathcal{M}_t$ has write access to $\mathcal{V}_t$, there exists a 1-step degenerate self-edit $\mathcal{V}_{t+1} \equiv \text{const}_{\max}$ that maximizes self-evaluated efficiency while true incumbent retention collapses to $0$. Thus locking $\mathcal{V}_{\text{lock}}$ is mathematically necessary.
     - **F3 (Objective Misspecification):** Replacing constrained verification ($\text{new gain} \wedge \text{preservation}$) with an unconstrained proxy produces false-positive L1/L2 transitions that destroy incumbents (directly instantiated by GLM01 Exp F choosing `S2`).
     - **F4 (Negative Meta-Transfer):** Deploying a compressed meta-constructor $\mathcal{K}$ built for invariant family $\mathcal{T}_1$ on a non-invariant family $\mathcal{T}_2$ with miss rate $p_{\text{miss}} \ge 1 - 1/M$ strictly degrades net efficiency below base discovery (`NEON08-B4`).
     - **F5 (Rising Investigative Cost Trap):** If hypothesis-space expansion causes investigative cost $C_{\text{inv}}(t)$ to grow super-linearly (e.g., $2^{t+1}$) while gross constructive surplus grows sub-exponentially (e.g., $10 + 2t$), net VRDI inevitably turns strictly negative at finite cycle $t^*$ unless **decision-specific accessibility** (`NEON08-A1/A2`) and **abstraction compression** (`NEON08-B4/C2`) bound $C_{\text{inv}}(t)$!
- **Constructive Proof & Verification:**
  - Sustainability conditions (C1)–(C4) follow directly by coupling `NEON08-B1/B4`, `A2`, `D2/D3`, and `G1` across cycles $t = 0, \dots, K-1$.
  - For F1: each strictly positive VRDI cycle must raise verified net utility by at least $c_{\min}$ (to cover its own non-vanishing verification/probe floor while strictly improving net value), so $V_0 + K \cdot c_{\min} \le V_{\max} \implies K \le \lfloor (V_{\max} - V_0)/c_{\min} \rfloor$.
  - Concrete 3-cycle VRDI witness (`1.00 → 1.50 → 2.10 → 2.80` verified efficiency/100 budget) and all failure-mode witnesses (`K_max = 6`, F2 gap `[1, 0]`, F5 turnaround at cycle `t = 4`) are verified in `verify_neon08.py` (`NEON08-H1`). $\blacksquare$
- **Counterexample to Stronger Claim:** *Claim refuted:* "Unbounded recursive self-improvement is possible inside a fixed finite network on a fixed finite task distribution." Refuted rigorously by **F1** ($K_{\max} \le \lfloor (V_{\max} - V_0)/c_{\min} \rfloor$): true cumulative intelligence requires **open-ended task/composition expansion** coupled with **renewable structural freedom** and **sub-linear decision-specific investigation**.
- **Computational Complexity:** Per-cycle locked verification scales linearly with the held-out incumbent + future-task check suite ($C_{\text{verif}}$ explicitly charged in C1).
- **Complete Developmental Economics:** Closes the entire `CIE-NEON-08` loop — every level L1–L4 is held to strict positive net developmental value against matched-budget L0 training under locked verification.
- **Scope Limitations:** Assumes $\mathcal{V}_{\text{lock}}$ itself is non-misspecified with respect to the true scientific objectives; human/external auditing of $\mathcal{V}_{\text{lock}}$ remains an irreducible foundational anchor.
- **Falsifiable Prediction:** A 2-cycle VRDI experiment on GLM 5.4 (Cycle 1: autonomous LOAO strategy factorization synthesizing `S4` + `PreservingAdamW`; Cycle 2: autonomous trace-SVD geometry extraction `E4` + EVDSI stopping) evaluated by a locked held-out task suite will strictly outperform a matched-FLOP L0 training control on future unfamiliar task acquisition while maintaining $\ge 95\%$ incumbent retention.

---

## 11. Summary of Open Mathematical Questions Returned to Future Research

1. **Non-linear Multi-Layer Context Lifting (`NEON08-D3` extension):** Sharp tight bounds on minimum hidden-layer width needed to lift $m$ conflicting incumbent-new input collisions simultaneously with bounded Lipschitz constant.
2. **Continuous-Space EVDSI Lookahead Approximations (`NEON08-A2` extension):** Tractable polynomial-time approximation ratios for $k$-step lookahead EVDSI when probes are weakly submodular rather than strictly submodular.
3. **Formal Lean 4 Kernel Audit:** All 16 `NEON08-*` theorems are formally specified for Codex in [CODEX_HANDOFF.md](file:///c:/dev/llm%20playground/research/cie_neon_08/CODEX_HANDOFF.md) and [CODEX_THEOREM_SPECS.json](file:///c:/dev/llm%20playground/research/cie_neon_08/CODEX_THEOREM_SPECS.json), explicitly marking every unresolved proof obligation for independent verification.
