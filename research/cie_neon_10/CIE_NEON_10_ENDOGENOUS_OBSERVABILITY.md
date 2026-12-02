# CIE-NEON10 — Endogenous Observability, Strategy Discovery and Developmental Knowledge Compression

**Research Lineage:** `CIE-NEON10` (continuing directly from `CIE-NEON09`, commit `d6610db`, incorporating reported `BENCH33`/`BENCH34`, Agent L transactional optimization findings, recovered `CIE-GLM01`, and `CIE-FV02`)  
**Role Boundary:** NEON Mathematical Discovery. Independent Lean 4 formalization & kernel verification is owned by **Codex** (see [CODEX_HANDOFF_NEON10.md](file:///c:/dev/llm%20playground/research/cie_neon_10/CODEX_HANDOFF_NEON10.md)). Decisive empirical execution is owned by **GLM 5.4**, **Agent L**, and the **Constructed Neural Processor / BENCH34** (see [DECISIVE_EXPERIMENTS_NEON10.md](file:///c:/dev/llm%20playground/research/cie_neon_10/DECISIVE_EXPERIMENTS_NEON10.md)).

> **Verification & Evidence Discipline**
> - **Formal status of `NEON10-*` results:** **PROPOSED / INFORMALLY PROVED — NOT LEAN-VERIFIED.** Exact rational (`fractions.Fraction`) witnesses and counterexamples for all 8 deep principal theorems and both `NEON09` errata corrections have been verified via [verify_neon10.py](file:///c:/dev/llm%20playground/research/cie_neon_10/verify_neon10.py) (7/7 modules passed; artifact: [neon10_verification.json](file:///c:/dev/llm%20playground/research/cie_neon_10/neon10_verification.json)).
> - **Evidence classification:** `CIE-NEON09` (`d6610db`), `CIE-NEON-08` (`20ce0a4`), `CIE-FV02` (`b508a9b`), and `CIE-GLM01` are locally recovered artifacts; `BENCH32`, `BENCH33`, continuing `BENCH34`, and Agent L's transactional optimizer-state regressions are incorporated as reported findings.
> - **Central Mathematical Theme:** *Endogenous observability* — an existing computational procedure determines which operational evidence becomes visible and which remains censored, potentially concealing the exact evidence needed to improve itself.

---

## 0. Audit Corrections to `CIE-NEON09` Before Extension

Preserving commit `d6610db` unchanged, `CIE-NEON10` documents and corrects **two sharp scope refinements** exposed by endogenous censoring and explicit AdamW semantics:

| Audit ID | Affected `NEON09` Result | Identified Gap / Refinement | Exact Correction in `CIE-NEON10` |
|---|---|---|---|
| **`NEON09-ERR-1`** | `NEON09-05` (Passive Telemetry) | Treated marginal filter rejection rates $\{p_i\}$ as passively observable during normal execution of $e_1 ;_{\text{sc}} \dots ;_{\text{sc}} e_k$. Under short-circuit execution of *dependent* filters, passive telemetry observes **only** the survival chain $P(X_{\pi(1)}=1, \dots, X_{\pi(j)}=1)$ — censoring all $P(X_{\pi(j)} \mid \neg X_{\pi(i)})$! | Replaced marginal telemetry assumption with the **Exact Endogenous Identifiability Polytope & Censored Cost Interval** (`NEON10-A1`) and **Economical Counterfactual Shadow Probing** (`NEON10-B1`) |
| **`NEON09-ERR-2`** | `NEON09-10` (Optimizer-History Pollution) | Verified weight-only rollback pollution on a simplified unit-preconditioner, zero-weight-decay, no-bias-correction momentum update. Omitted bias-correction scaling, decoupled weight-decay interaction, and **pure second-moment ($v_t$) metric-warping pollution** | Verified against **explicit full AdamW** (`NEON10-F1`), proving bias-correction amplification $\frac{1}{1-\beta_1^{t_{\text{next}}}}$, decoupled weight-decay offset $-\eta\lambda g_{\text{inc}}^\top \theta$, AND a brand-new exact rational counterexample proving **pure $v_t$ pollution breaches preservation even at $\beta_1 = 0, \lambda = 0$**! |

---

## 1. Investigation A — Operational Observational Identifiability

*(Agents A, C, V)*

### 1.1 Five-Tier Operational Information Hierarchy

Let a short-circuit filter pipeline $\pi = (e_{\pi(1)} ;_{\text{sc}} \dots ;_{\text{sc}} e_{\pi(k)})$ execute on inputs drawn from an unknown joint environment distribution $P \in \Delta(\{0,1\}^k)$, where $X_i = 1$ denotes **pass** (continuation) and $X_i = 0$ denotes **reject** (early exit), with evaluation costs $c_i > 0$. Strictly distinguish five information objects:
1. **Complete operational information:** Full joint distribution $P \in \Delta(\{0,1\}^k)$ ($2^k - 1$ degrees of freedom) plus cost function $c(x)$.
2. **Passively observable information under $\pi$:** ONLY the $k$-tuple of survival-chain probabilities
   $$\mathcal{O}_{\text{pass}}(\pi, P) := \Big(P(X_{\pi(1)}=1),\; P(X_{\pi(1)}=1, X_{\pi(2)}=1),\; \dots,\; P\Big(\bigwedge_{j=1}^k X_{\pi(j)}=1\Big)\Big) \in [0, 1]^k.$$
3. **Censored computational observations:** All $2^k - 1 - k$ probabilities conditioned on at least one upstream rejection ($X_{\pi(j)} = 0$), which $\pi$ **never evaluates**.
4. **Counterfactual execution behavior:** Expected cost $J(\pi', P)$ of any alternative permutation/procedure $\pi' \neq \pi$.
5. **Decision-relevant operational information:** Whether $\min_{\pi'} J(\pi', P) < J(\pi, P)$ and the identity of an $\varepsilon$-optimal $\pi^*(P)$.

---

### Theorem `NEON10-A1` — Exact Endogenous Identification Polytope, Two-Filter Blind Zone & Passive Identifiability N&S Criterion

- **Explicit Definitions:** Given passive telemetry $\mathcal{O} = \mathcal{O}_{\text{pass}}(\pi, P)$, define the **Endogenously Indistinguishable Environment Polytope**:
  $$\mathcal{P}_{\text{id}}(\pi; \mathcal{O}) := \{Q \in \Delta(\{0,1\}^k) : \mathcal{O}_{\text{pass}}(\pi, Q) = \mathcal{O}\}.$$
  For two pure filters executing in order $\pi = (A ;_{\text{sc}} B)$ with positive costs $(c_A, c_B)$, passive telemetry observes exactly two numbers: $s_A := P(X_A = 1)$ and $s_{AB} := P(X_A = 1, X_B = 1)$ (with $0 \le s_{AB} \le s_A \le 1$), leaving the single **censored rejection probability**
  $$q := P(X_B = 0 \mid X_A = 0) \in [0, 1]$$
  completely unobserved whenever $s_A < 1$.
- **Assumptions:** Pure order-independent filters with state-independent costs $c_A, c_B > 0$ and $s_A < 1$.
- **Mathematical Statement:**
  1. *(Polytope Dimension)* For $k$ filters with positive rejection probability at every stage, $\dim \mathcal{P}_{\text{id}}(\pi; \mathcal{O}) = 2^k - 1 - k$. Passive telemetry fixes only $k$ linear constraints out of $2^k - 1$.
  2. *(Exact Two-Filter Counterfactual Cost Interval)* Under $\pi = (A ;_{\text{sc}} B)$ with current cost $J_{\text{cur}} = c_A + s_A c_B$, the counterfactual cost of $(B ;_{\text{sc}} A)$ is the exact affine function of censored $q \in [0, 1]$:
     $$J(B ;_{\text{sc}} A; q) \;=\; c_B + c_A \big(s_{AB} + (1 - s_A)(1 - q)\big) \;\in\; \Big[\underbrace{c_B + c_A s_{AB}}_{J_{\min}\,(q=1)},\; \underbrace{c_B + c_A(1 - s_A + s_{AB})}_{J_{\max}\,(q=0)}\Big].$$
  3. *(Necessary & Sufficient Condition for Passive Identifiability)* Passive telemetry $(s_A, s_{AB})$ uniquely identifies the optimal ordering among $\{A;_{\text{sc}} B,\, B;_{\text{sc}} A\}$ **if and only if** $J_{\text{cur}} \notin (J_{\min}, J_{\max})$:
     - **Passively Certified $A$-optimal (zero probes needed):** $J_{\text{cur}} \le J_{\min} \iff c_A(1 - s_{AB}) \le c_B(1 - s_A)$;
     - **Passively Certified $B$-optimal (zero probes needed):** $J_{\text{cur}} > J_{\max} \iff c_A(s_A - s_{AB}) > c_B(1 - s_A)$ (note $s_A - s_{AB} = P(X_A=1, X_B=0)$ is passively observed!);
     - **Endogenously Blind Zone:** $J_{\min} < J_{\text{cur}} \le J_{\max} \iff c_A(s_A - s_{AB}) \le c_B(1 - s_A) < c_A(1 - s_{AB})$.
  4. *(Minimum Distinguishing Evidence in the Blind Zone)* Inside the blind zone, **no amount of additional sampling on the $X_A = 1$ stratum** shrinks $[J_{\min}, J_{\max}]$. The minimum decision-relevant evidence is the **single 1-bit sign** of $q - q^*$ on the censored $X_A = 0$ stratum, where the exact indifference threshold is:
     $$q^* := 1 - \frac{c_A(1 - s_{AB}) - c_B(1 - s_A)}{c_A(1 - s_A)} \;\in\; [0, 1).$$
- **Constructive Proof & Prompt Counterexample Verification (`verify_neon10.py`, `NEON10-A1`):**
  By law of total probability, $P(X_B = 1) = P(X_A=1, X_B=1) + P(X_A=0) P(X_B=1 \mid X_A=0) = s_{AB} + (1 - s_A)(1 - q)$. Substituting into $J(B;_{\text{sc}} A) = c_B + c_A P(X_B = 1)$ gives the exact affine map decreasing linearly in $q \in [0, 1]$ from $J_{\max}$ ($q=0$) to $J_{\min}$ ($q=1$). Comparing $J_{\text{cur}} = c_A + s_A c_B$ to $J_{\min}$ and $J_{\max}$ yields the three exact algebraic regimes.
  - *Instantiation on the directive's counterexample* ($c_A = c_B = 1$, $s_A = 1/2$, $s_{AB} = 1/4$):
    - $J_{\text{cur}} = 1.50$;
    - Env 1 ($q = 1$, $B$ rejects all $A$-rejected): $P(1,1)=1/4, P(1,0)=1/4, P(0,1)=0, P(0,0)=1/2 \implies J(B;_{\text{sc}} A) = 1.25 < 1.50$;
    - Env 2 ($q = 0$, $B$ accepts all $A$-rejected): $P(1,1)=1/4, P(1,0)=1/4, P(0,1)=1/2, P(0,0)=0 \implies J(B;_{\text{sc}} A) = 1.75 > 1.50$;
    - Both yield identical passive observations $(1/2, 1/4)$! Exact indifference threshold is $q^* = 1/2$.
  - *Passively certified witnesses also verified:* $(c_A=1, c_B=4) \implies J_{\text{cur}} = 3 \le 4.25 = J_{\min}$ ($A$ certified optimal with 0 probes); $(c_A=10, c_B=1) \implies J_{\max} = 8.5 < 10.5 = J_{\text{cur}}$ ($B$ certified optimal with 0 probes!). $\blacksquare$
- **Generalization to $k$-Filter Pipelines & DAGs:** For any $k$-filter pipeline $\pi$, each alternative $\pi'$ has sharp counterfactual interval $[J_{\min}(\pi'), J_{\max}(\pi')]$ obtained by minimizing/maximizing the linear functional $J(\pi', Q)$ over the convex polytope $\mathcal{P}_{\text{id}}(\pi; \mathcal{O})$ (via LP or Fréchet-Hoeffding bounds). Passive telemetry certifies $\pi$ optimal with zero probing **iff** $J_{\text{cur}} \le \min_{\pi' \neq \pi} J_{\min}(\pi')$.

---

### Theorem `NEON10-A2` — Endogenous Censoring Across Caching, Conditional Branches & Stateful Procedures

- **Mathematical Statement (Three Non-Filter Censoring Obstructions):**
  1. *(Cache Hit Censoring)* Under $\mathrm{Memo}(e, \mathrm{key})$, every cache hit skips evaluating $e$, censoring both drift in $c(e)$ and silent semantic staleness if an unkeyed dependency mutates. Certifying cache soundness requires randomized **audit misses** at rate $\rho_{\text{audit}} > 0$ (charged as maintenance overhead).
  2. *(Conditional Branch Censoring)* Under $\mathrm{If}(p, S_1, S_2)$, outcomes of $S_2$ on $\{p=1\}$ and $S_1$ on $\{p=0\}$ are completely censored, mirroring two-arm bandit counterfactual identifiability.
  3. *(Stateful Filter Shadow-Bias Obstruction)* When filter $A$ mutates state $\Sigma_0 \mapsto \Sigma_A$ upon rejection, naive post-hoc shadow execution of $B$ on the *post-mutation* state $\Sigma_A$ estimates $P(X_B(\Sigma_A) = 0 \mid \neg A)$ rather than the true counterfactual $P(X_B(\Sigma_0) = 0 \mid \neg A)$!
- **Constructive Counterexample (`verify_neon10.py`, `NEON10-A2`):** Input $x_0 = -1$; stateful $A$ clamps $x \leftarrow \max(0, x)$ and returns `False`; filter $B$ tests $(x == 0)$. True counterfactual $B(x_0)$ is `False` ($0$), whereas post-mutation $B(A_{\text{state}}(x_0))$ is `True` ($1$) — 100% biased! Therefore sound shadow execution of stateful procedures **strictly requires pre-mutation state snapshots** (connecting directly to `NEON10-F1`). $\blacksquare$

---

## 2. Investigation B — Economical Counterfactual Investigation

*(Agents H, J 2.0, A)*

### Theorem `NEON10-B1` — Shadow Dominance, Interval Stopping Certificates & Finite-Sample Probing Impossibility

- **Explicit Definitions:** Inside the blind zone ($J_{\min} < J_{\text{cur}} \le J_{\max}$), define:
  - **Maximum Upside Gap:** $U_{\text{gap}}(\pi) := J_{\text{cur}} - \min_{\pi' \neq \pi} J_{\min}(\pi')$ (for 2 filters, $U_{\text{gap}} = c_A(1 - s_{AB}) - c_B(1 - s_A)$).
  - **Selective Shadow Execution:** Run $B$ on $m$ samples **conditioned on $X_A = 0$** (reading pre-mutation state $\Sigma_0$), paying $c_{\text{shad}} = c_B + c_{\text{log}}$ per probe (and **zero** order-swap regret or commit rollback!).
  - **Randomized Order Perturbation:** Execute $B ;_{\text{sc}} A$ on fraction $\epsilon$ of incoming episodes, paying transactional/rollback overhead $c_{\text{txn}}$ plus expected swap regret.
  - **Expected Value of Counterfactual Information ($\mathrm{EVCI}_m$):** For prior $\nu$ on censored $q \in [0, 1]$ and $m$ censored-stratum shadow samples $\hat{q}_m \sim \mathrm{Bin}(m, q)/m$,
    $$\mathrm{EVCI}_m(\nu; q^*) := c_A (1 - s_A) \cdot \mathbb{E}_\nu\Big[(q - q^*) \cdot \mathbf{1}\big\{\mathbb{E}[q \mid \hat{q}_m] > q^*\big\}\Big].$$
- **Mathematical Statement:**
  1. *(Prior-Free Interval Stopping Certificate)* Over future horizon $N \ge 1$, if
     $$N \cdot U_{\text{gap}}(\pi) \;\le\; c_{\text{probe,min}} + F_{\text{verif}},$$
     then **every** counterfactual probing policy has strictly non-positive net developmental value for **every** prior $\nu$ on the censored parameters. Immediate abstention is universally optimal!
  2. *(Exact Bayesian Probing Ceiling & Impossibility)* For every sample count $m \ge 1$,
     $$\mathrm{EVCI}_m(\nu; q^*) \;\le\; \mathrm{EVCI}_\infty(\nu; q^*) := c_A (1 - s_A) \cdot \mathbb{E}_\nu\big[\max(0, q - q^*)\big].$$
     A probe of $m$ shadow samples is economically justified over horizon $N$ **iff** $N \cdot \mathrm{EVCI}_m(\nu; q^*) > m \cdot c_{\text{shad}} + F_{\text{verif}}$. In particular, whenever $N \cdot \mathrm{EVCI}_\infty(\nu; q^*) \le m \cdot c_{\text{shad}} + F_{\text{verif}}$, probing $m$ samples is **mathematically impossible to justify** regardless of how informative the estimator is!
  3. *(Exact Shadow-vs-Perturbation Efficiency Separation)* To collect $m$ observations on the censored $X_A = 0$ stratum, selective shadow execution requires **exactly $m$** evaluations of $B$, whereas randomized order perturbation ($B ;_{\text{sc}} A$ on random episodes) requires in expectation $\frac{m}{1 - s_A}$ perturbed episodes — wasting a factor of $\frac{1}{1 - s_A}$ probes on the already-observed $X_A = 1$ stratum!
- **Constructive Proof & Exact Application to Prompt Counterexample (`verify_neon10.py`, `NEON10-B1`):**
  1. Even an omniscient oracle revealing the best possible environment in $\mathcal{P}_{\text{id}}$ saves at most $U_{\text{gap}}$ per episode, so gross value over $N$ episodes is $\le N \cdot U_{\text{gap}} \le c_{\text{probe,min}} + F_{\text{verif}}$.
  2. By Jensen's inequality on $\max(0, \cdot)$, $\mathrm{EVCI}_m \le \mathrm{EVCI}_\infty$. Under Uniform prior $\nu = \mathrm{Unif}[0,1]$, $\int_{q^*}^1 (q - q^*)\,dq = \frac{1}{2}(1 - q^*)^2$, giving $\mathrm{EVCI}_\infty = \frac{1}{2} c_A (1 - s_A)(1 - q^*)^2$.
  - *Plug in the prompt's two-filter counterexample* ($c_A = c_B = 1, s_A = 1/2, q^* = 1/2$):
    - $U_{\text{gap}} = 1.50 - 1.25 = 0.25$: if $N = 30$ and $c_{\text{probe,min}} + F_{\text{verif}} = 8$, then $30 \times 0.25 = 7.5 < 8$ (**prior-free universal stop!**).
    - Under Uniform prior: $\mathrm{EVCI}_\infty = \frac{1}{2} \cdot 1 \cdot \frac{1}{2} \cdot (\frac{1}{2})^2 = \frac{1}{16} = 0.0625$/episode! Probing $m = 10$ shadow samples ($c_{\text{shad}} = 1$, cost $10$) is **strictly unprofitable for all $N \le 160$**, and only turns profitable for $N > 160$ (e.g., $N = 200 \implies +2.5$ net)!
  3. At $s_A = 0.9$, randomized perturbation wastes $1/(1 - 0.9) = 10\times$ more probes than selective shadow execution! $\blacksquare$
- **Historical Dependency Reuse Bonus:** When historical experience (`NEON10-E1`) narrows the prior on $q$ from $[0, 1]$ to a tight interval $[q_L, q_U]$ not containing $q^*$, probing cost drops to **zero** immediately!

---

## 3. Investigation C — Correlation-Aware Strategy Synthesis

*(Agents B, C, S 2.0)*

### Theorem `NEON10-C1` — Exact Subset DP Validity, Complexity, Structural Collapses & Stateful Separation

- **Explicit Definitions:** Consider the subset dynamic programming recurrence over $S \subseteq [k] := \{1, \dots, k\}$:
  $$V(S) = \min_{i \notin S} \Big[\, c_i + P\big(X_i = 1 \mid \forall j \in S,\, X_j = 1\big) \cdot V(S \cup \{i\}) \,\Big], \qquad V([k]) = 0.$$
- **Mathematical Statement:**
  1. *(Exact Necessary & Sufficient Validity Conditions)* $V(\emptyset)$ equals the exact minimum expected execution cost over all $k!$ permutations **if and only if** the filter system satisfies:
     - **(A1) Pure Order-Independent Semantics:** Each filter outcome $X_i$ is a fixed random variable unaffected by which filters ran prior to $i$;
     - **(A2) State-Independent Evaluation Costs:** $\mathbb{E}[c_i(x) \mid \bigwedge_{j \in S} X_j = 1] \equiv c_i$ is constant across all conditioning subsets $S$;
     - **(A3) Pure-Rejection Termination:** Execution terminates early iff $X_i = 0$ (no early-accept shortcuts);
     - **(A4) Identifiability of Conditional Chain Probabilities:** Every $P(X_i = 1 \mid S)$ is known (requiring active counterfactual probing or low-dimensional structure per `NEON10-A1`).
  2. *(Exact Complexity)* Bottom-up subset DP evaluates $2^k$ states with $k - |S|$ transitions each: **$O(k \cdot 2^k)$** time and **$O(2^k)$** memory (exponentially improving over $O(k \cdot k!)$ permutation enumeration).
  3. *(Four Tractable Structural Collapses Replacing Exponential $2^k$ Search)*
     - **Sparse Dependency Components (Max Component Size $w$):** If the dependency graph decomposes into mutually independent connected components $C_1, \dots, C_r$ with $\max_j |C_j| \le w$, solving each component's internal DP ($O(w \cdot 2^w)$) and interleaving optimal irreducible blocks by descending block-level $p_{\text{blk}}/c_{\text{blk}}$ solves the global optimum in **$O(k \cdot 2^w + k \log k)$** (recovering Smith's $O(k \log k)$ at $w = 1$!).
     - **Symmetry / Exchangeability Quotient:** If a symmetry group $\Gamma \le S_k$ partitions $[k]$ into $r$ exchangeable orbits of sizes $n_1, \dots, n_r$, $V(S)$ depends only on orbit counts $(m_1, \dots, m_r)$, collapsing $2^k$ states to **$\prod_{j=1}^r (n_j + 1)$** ($O(k)$ states for fully exchangeable filters!).
     - **Series-Parallel Precedence Constraints:** With independent filters under a series-parallel partial order, Monma-Sidney block merging finds the exact optimum in **$O(k \log k)$**.
     - **Low-Rank Latent-Class Mixture ($m$ Latent Types):** When $P(X_1, \dots, X_k) = \sum_{z=1}^m w_z \prod_{i=1}^k P(X_i \mid Z = z)$, all $k \cdot 2^{k-1}$ conditional probabilities are determined by only **$m(k + 1) - 1$** parameters (resolvable with $O(m k)$ shadow probes instead of $2^k$!).
  4. *(State-Dependent Cost & Stateful Filter Separation)* When $c_i(x)$ depends on the input state $x$, the pure-filter recurrence using marginal mean $\mathbb{E}[c_i]$ can output the **strictly wrong optimal order**! Exactness is restored for order-independent filters ONLY by lifting $c_i \mapsto c_i(S) := \mathbb{E}[c_i(x) \mid \bigwedge_{j \in S} X_j = 1]$; for **stateful** filters (violating A1), subset invariance itself fails and DP must lift from subsets $S$ to ordered prefixes/abstract states $\Sigma$.
- **Constructive Proof & Verification (`verify_neon10.py`, `NEON10-C1`):**
  - Subset DP matches brute-force minimum over all $3! = 6$ permutations on the 3-filter correlated witness (`15/4 = 3.75`).
  - *State-dependent cost counterexample:* 2 equiprobable inputs $\{x_0, x_1\}$; both $A$ and $B$ pass $x_0$ and reject $x_1$ ($P(A)=P(B)=1/2$); $c_A \equiv 4$, while $c_B(x_0) = 10, c_B(x_1) = 0$ (marginal $\mathbb{E}[c_B] = 5$). Pure DP using $\mathbb{E}[c_B] = 5$ predicts $A;B = 6.5 < 7 = B;A$ (picks $A;B$!), whereas **true** costs are $A;B = 9$ vs. $B;A = 7$ (**opposite winner!**). Lifting to $c_B(\{A\}) = 10$ recovers exact $9$ and $7$! $\blacksquare$

---

## 4. Investigation D — Autonomous Construction of Discovery Operators

*(Agents B, C, S 2.0, H)*

### Theorem `NEON10-D1` — Five-Level Operator Hierarchy & Zero-Expressivity Law for Macro Encapsulation

- **Explicit Definitions:** Over base repertoire $\mathcal{A}_0$ and grammar $\mathcal{G}_0$, define five strictly ordered construction levels:
  1. **L1 (Selection):** Choose $a \in \mathcal{A}_0$ (cost bounded below by $J_{\text{ora}}(\mathcal{A}_0)$).
  2. **L2 (Parameter Adjustment):** Tune scalar/threshold parameters $\phi \in \Phi$ of existing operators (e.g., $f_{\text{crit}}$, shadow probe rate).
  3. **L3 (In-Grammar Composition):** Synthesize $\sigma = \tau_L \circ \dots \circ \tau_1(a) \in \mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0)$.
  4. **L4 (Macro Encapsulation):** Factor a recurring parametric composition $\tau_L \circ \dots \circ \tau_1$ into an atomic higher-order primitive $\omega_{\text{macro}} \in \mathcal{G}_1 := \mathcal{G}_0 \cup \{\omega_{\text{macro}}\}$.
  5. **L5 (Out-of-Grammar Operator Synthesis):** Construct a new primitive $\omega_{\text{ext}}$ not expressible as any finite derivation in $\mathcal{G}_0$ (e.g., **selective shadow probing** breaking `NEON10-A1`'s endogenous blindness, or **algebraic filter fusion** breaking `NEON09-09`'s unique-key cost lower bound).
- **Mathematical Statement:**
  1. *(Zero Expressivity Expansion of Macro Encapsulation)* For **every** macro $\omega_{\text{macro}} = \tau_L \circ \dots \circ \tau_1$ built purely from rules in $\mathcal{G}_0$,
     $$\mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0 \cup \{\omega_{\text{macro}}\}) \;=\; \mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0).$$
     Thus **L4 macro encapsulation never expands computational expressivity** — its sole mathematical function is **search-depth compression** ($L \to 1$).
  2. *(Exact 6-Cost Amortization Condition for Factoring a Higher-Order Primitive)* Separating original discovery $C_{\text{orig}}$, subsequent pattern recognition $c_{\text{recog}}$, applicability matching $c_{\text{match}}$, execution $J_{\text{exec}}$, verification $F_{\text{verif}}$, and maintenance $c_{\text{maint}}$, encapsulating $\omega_{\text{macro}}$ over $T$ future tasks with match frequency $q_\omega$ strictly improves net efficiency over base discovery cost $C_{\text{disc},0}(\omega)$ **if and only if**:
     $$q_\omega \cdot \big(C_{\text{disc},0}(\omega) - c_{\text{recog}}(\omega) - c_{\text{match}}(\omega)\big) \;>\; (1 - q_\omega)\,\Delta_{\text{branch}}(\omega) + c_{\text{maint}}(\omega) + \frac{C_{\text{orig}}(\omega) + F_{\text{verif}}(\omega)}{T}.$$
  3. *(Strict Expressive Value of L5)* Only **L5** can lower the asymptotic optimal execution cost below $\inf_{\sigma \in \mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0)} J(\sigma)$ or resolve an endogenously unidentifiable blind zone (`NEON10-A1`).
- **Constructive Proof & Verification (`verify_neon10.py`, `NEON10-D1`):** Every derivation using $\omega_{\text{macro}}$ expands syntactically by substituting $\tau_L \circ \dots \circ \tau_1$, proving set equality of closures. Economic iff follows by summing all 6 costs over $T$ tasks (verified exact in `verify_neon10.py`: $C_{\text{disc},0}=80, c_{\text{recog}}=4, c_{\text{match}}=6, \Delta_{\text{branch}}=10, c_{\text{maint}}=2, (C_{\text{orig}}+F_{\text{verif}})/T=8 \implies q_{\text{crit}} = 1/4$). $\blacksquare$

---

## 5. Investigation E — Developmental Knowledge Compression

*(Agents C, H, S 2.0)*

### Theorem `NEON10-E1` — Decision-Sufficient Compression, Negative-Certificate Pruning & Hierarchical Indexing Extension of Grammar Bloat

- **Explicit Definitions:** Order six historical knowledge tiers by progressive compression: (1) complete execution traces $\to$ (2) causal operational dependencies $\to$ (3) successful strategy transformations $\to$ (4) sound failure certificates $\to$ (5) reusable investigative abstractions $\to$ (6) meta-developmental selection rules.
- **Mathematical Statement:**
  1. *(Decision-Sufficient Lossless Compression for Discovery)* Retaining only causal dependency statistics (`NEON10-C1` sparse/low-rank sufficient parameters) plus sound failure certificates preserves **100% of optimal strategy-discovery decisions** while reducing memory from $O(N_{\text{ep}} \cdot k)$ raw traces to $O(k \cdot 2^w)$ or $O(m k)$ — **provided** future tasks share the same causal signature class.
  2. *(Exact Profitability Law for Retaining Negative Results / Failure Certificates)* Storing a sound failure certificate (pruning an equivalence class of $M_{\text{pruned}}$ unsound/dominated candidates on hit probability $p_{\text{hit,neg}}$) strictly reduces future discovery cost **if and only if**:
     $$p_{\text{hit,neg}} \cdot M_{\text{pruned}} \cdot (c_{\text{eval}} + c_{\text{txn}}) \;>\; c_{\text{ret,neg}} + c_{\text{val,neg}} + c_{\text{maint,neg}}.$$
     Whenever stale negative certificates fail validation or $c_{\text{ret,neg}} + c_{\text{val,neg}} + c_{\text{maint,neg}}$ exceeds expected pruning savings, retaining negative history is strictly harmful!
  3. *(Hierarchical / Selectively Activated Operator Libraries — Extending `NEON09-12`)* Replace `NEON09-12`'s flat library branching cost $\Delta_{\text{branch,flat}} = |\mathcal{G}|$ with a **2-level selectively activated index** (routing cost $c_{\text{route}}(B) = \log_2 B$ activating only a bucket of size $b_{\text{act}} = |\mathcal{G}| / B$). Then the critical admission threshold strictly drops from
     $$q_{\text{crit,flat}} = \frac{|\mathcal{G}| + c_{\text{ov}}}{\Delta_{\text{match}} + |\mathcal{G}|} \quad\text{to}\quad q_{\text{crit,hier}} = \frac{\log_2 B + |\mathcal{G}|/B + c_{\text{ov}}}{\Delta_{\text{match}} + \log_2 B + |\mathcal{G}|/B},$$
     strictly expanding the economically sustainable operator library size — **until** routing + validation overhead $\log_2 B + b_{\text{act}} + c_{\text{val}}$ itself drives $q_{\text{crit,hier}}$ above incoming operator frequencies!
- **Constructive Proof & Verification (`verify_neon10.py`, `NEON10-E1`):** Verified exact in `verify_neon10.py`:
  - Negative certificate witness ($p_{\text{hit}}=1/3, M_{\text{pruned}}=12, c_{\text{eval}}+c_{\text{txn}}=5$, retrieval+val+maint $= 6$): net saving $+14 > 0$.
  - Hierarchical index witness ($|\mathcal{G}| = 64, B = 8, b_{\text{act}} = 8, \Delta_{\text{match}} = 100, c_{\text{ov}} = 5$): $q_{\text{crit,flat}} = 69/164 \approx 0.421$ vs. $q_{\text{crit,hier}} = 16/111 \approx 0.144$ — an operator with $q = 1/4$ causes grammar bloat in a flat library yet yields strictly positive recursive gain in a selectively indexed library! $\blacksquare$

---

## 6. Investigation F — Transactional Strategy Construction & Full AdamW Verification

*(Agents L, N, V)*

### Theorem `NEON10-F1` — Full-State Developmental Equivalence, Explicit AdamW Pollution Decomposition & Split-Transaction Learning from Rejection

- **Explicit Definitions:** Partition the **9-Component Complete Developmental State** $\Sigma = (\Sigma_{\text{exec}}, \mathcal{K}_{\text{dev}})$ into:
  - **Execution & Optimization State (8 components):** $\Sigma_{\text{exec}} := (\theta, m, v, t, \mathrm{sched}, \mathrm{rng}, \mathrm{data}, \mathrm{buf})$ (parameters, first & second moments, step counter, LR schedule state, PRNG state, data-sampler cursor, computational buffers);
  - **Persistent Developmental Memory (1 component):** $\mathcal{K}_{\text{dev}}$ (historical dependency & failure-certificate store, read-only during inner gradient steps).
  Distinguish strictly:
  1. *Exact Physical Restoration:* $\Sigma' = \Sigma$ bit-for-bit across all 9 components.
  2. *Behavioral Equivalence:* $\forall x,\, f_{\theta'}(x) = f_\theta(x)$ (restoring $\theta$ alone — **insufficient**!).
  3. *Developmental Equivalence:* $\Sigma'_{\text{exec}} = \Sigma_{\text{exec}}$ (identical future training trajectory under any subsequent clean step sequence), while permitting append-only updates $\mathcal{K}_{\text{dev}} \mapsto \mathcal{K}_{\text{dev}} \cup \{\mathrm{cert}_{\text{fail}}\}$!
- **Mathematical Statement:**
  1. *(Explicit Verification of `NEON09-10` Against Full AdamW)* Under exact AdamW update semantics ($\hat{m}_t = m_t / (1-\beta_1^t)$, $\hat{v}_t = v_t / (1-\beta_2^t)$, $D_t = \operatorname{diag}(\sqrt{\hat{v}_t} + \epsilon)$, $\delta_t = -\eta\lambda \theta_{t-1} - \eta D_t^{-1}\hat{m}_t$), after an aborted probe with gradient $g_{\text{bad}}$ under **weight-only rollback** (leaving $m, v$ mutated), the next step with a clean-metric incumbent-orthogonal gradient ($g_{\text{inc}}^\top D_{\text{clean}}^{-1} g_{\text{good}} = 0$, $m_{t-1} = 0$) satisfies the **exact 3-channel pollution identity**:
     $$g_{\text{inc}}^\top \delta_{\text{poll}}^{\text{AdamW}} \;=\; \underbrace{-\eta\lambda (g_{\text{inc}}^\top \theta_{t-1})}_{\text{decoupled weight decay}} \;-\; \underbrace{\frac{\eta \beta_1 (1 - \beta_1)}{1 - \beta_1^{t_{\text{next}}}} \langle g_{\text{inc}}, D_{\text{poll}}^{-1} g_{\text{bad}} \rangle}_{\text{bias-corrected } m_t \text{ pollution}} \;-\; \underbrace{\frac{\eta (1 - \beta_1)}{1 - \beta_1^{t_{\text{next}}}} \langle g_{\text{inc}}, (D_{\text{poll}}^{-1} - D_{\text{clean}}^{-1}) g_{\text{good}} \rangle}_{\text{pure } v_t \text{ metric-warping pollution}}.$$
  2. *(Pure Second-Moment $v_t$-Pollution Impossibility — Even at $\beta_1 = 0, \lambda = 0$!)* Even with **zero momentum** ($\beta_1 = 0$, or exact $m_t$ rollback) and **zero weight decay** ($\lambda = 0$), failing to roll back $v_t$ alone warps the diagonal preconditioner $D_{\text{poll}}^{-1} \neq D_{\text{clean}}^{-1}$, strictly violating incumbent preservation ($g_{\text{inc}}^\top \delta_{\text{poll}}^{\text{AdamW}} > 0$) on a subsequent clean-orthogonal safe step!
  3. *(Minimal Sufficient Journaling & Split-Transaction Negative Learning)* Exact developmental equivalence requires journaling **only** the touched write-set $W_{\text{exec}}(\sigma_{\text{cand}}) \subseteq \Sigma_{\text{exec}}$ (sparse parameter/moment slices + scalar counters $(t, \mathrm{sched}, \mathrm{rng}, \mathrm{data})$). Under the **Split-Transaction Rule** (roll back $\Sigma_{\text{exec}}$ atomically; commit ONLY an immutable failure certificate into $\mathcal{K}_{\text{dev}}$), rejected interventions inject **zero optimization corruption** while strictly reducing future search cost whenever $W(\mathcal{K}_{\text{dev}}) \cap R(\text{Step}_{\text{exec}}) = \emptyset$ and `NEON10-E1` holds!
- **Constructive Proof & Exact Rational Verification (`verify_neon10.py`, `NEON10-F1`):**
  - *Full AdamW witness* ($\beta_1=1/2, \beta_2=1/4, \eta=1, \lambda=1/10, \theta_0=[2,0], g_{\text{inc}}=[1,0], g_{\text{bad}}=[-4,0], g_{\text{good}}=[0,-2]$): clean full rollback gives $g_{\text{inc}}^\top \delta = -1/5 \le 0$ (safe); weight-only rollback gives $\hat{v}_0 = 4$ ($\sqrt{\hat{v}_0} = 2$ exact rational!), $g_{\text{inc}}^\top \delta = -1/5 + 1 = +4/5 > 0$ (breach!).
  - *Pure $v_t$-pollution witness at $\beta_1 = 0, \lambda = 0$* ($\beta_2 = 3/4, v_{\text{init}} = [1, 1], g_{\text{inc}} = [1, 1], g_{\text{good}} = [-1, 1], g_{\text{bad}} = [1, 2]$): clean $v_{\text{clean}} = [1, 1] \implies g_{\text{inc}}^\top \delta_{\text{clean}} = 0$; polluted $v_{\text{next}} = [1, 25/16]$ ($\sqrt{v_{\text{next}}} = [1, 5/4]$ exact rational!) $\implies \delta_{\text{poll}} = [+1, -4/5] \implies g_{\text{inc}}^\top \delta_{\text{poll}} = +1/5 > 0$! $\blacksquare$

---

## 7. Investigation G — Recursive Improvement of Investigative Methods

*(Agents S 2.0, V, H, N)*

### Theorem `NEON10-G1` — Endogenously Observable Recursive Investigative Improvement & Five Impossibility Boundaries

- **Explicit Definitions:** Let an **Investigative Constructor** $\mathcal{I}_t = (\mathcal{G}_t, \mathcal{H}_t, \Pi_{\text{probe},t}, \mathrm{Txn}_t)$ map an unfamiliar task $\tau$ to a verified computational procedure $\mathcal{I}_t(\tau)$ at total end-to-end expenditure:
  $$C_{\text{tot}}(\mathcal{I}_t, \tau) := c_{\text{tel}}(\tau) + C_{\text{probe}}(\Pi_{\text{probe},t}, \tau) + C_{\text{txn}}(\mathrm{Txn}_t, \tau) + C_{\text{lib}}(\mathcal{G}_t, \mathcal{H}_t, \tau) + J_{\text{exec}}(\mathcal{I}_t(\tau), \tau).$$
- **Mathematical Statement:**
  1. *(Necessary & Sufficient Recursive Investigative Improvement Criterion)* Under immutable locked verification $\mathcal{V}_{\text{lock}}$, strict incumbent preservation ($\forall i,\, \Delta L_{\text{inc}, i} \le B_i$), and matched total resource budget on a fresh unfamiliar task sequence $\tau_1, \dots, \tau_T$, upgrading the constructor itself $\mathcal{I}_0 \to \mathcal{I}_1$ yields genuine recursive investigative improvement **if and only if**:
     $$\sum_{r=1}^{T} \Big[C_{\text{tot}}(\mathcal{I}_0, \tau_r) - C_{\text{tot}}(\mathcal{I}_1, \tau_r)\Big] \;>\; F_{\text{build}}(\mathcal{I}_1) + C_{\text{verif}}(\mathcal{I}_1),$$
     strictly exceeding both frozen $\mathcal{I}_0$ AND a matched-budget task-execution-only (Level-0) control.
  2. *(Five Sharp Impossibility Regimes Where Improved Discovery Cannot Justify Itself)*
     - **(I1) Observational Blindness Impossibility:** Whenever $N \cdot U_{\text{gap}}(\pi) \le c_{\text{probe,min}} + F_{\text{verif}}$, even an optimal shadow-probe constructor must abstain (`NEON10-B1`).
     - **(I2) Short-Horizon Amortization Impossibility:** Whenever $T \cdot \overline{\Delta C} \le F_{\text{build}}(\mathcal{I}_1) + C_{\text{verif}}(\mathcal{I}_1)$ (verified in `verify_neon10.py`: break-even $T = 5$ gives net `0`; $T = 8$ gives `+90 > 0`).
     - **(I3) Out-of-Distribution Negative Transfer:** When unfamiliar tasks invert operational selectivity beyond `NEON09-07`'s shift margin and cached dependencies misroute search.
     - **(I4) Hierarchical Index Congestion:** When library routing + validation + maintenance cost $c_{\text{route}}(B) + b_{\text{act}} + c_{\text{val}}$ surpasses pruning savings (`NEON10-E1`).
     - **(I5) Verification Erosion:** Unlocking $\mathcal{V}_{\text{lock}}$ allows self-certified invalid rewrites that collapse true semantic/incumbent integrity.
- **Constructive Proof & Agent Synthesis:** Directly couples `NEON10-A1` (detecting blind zones via $[J_{\min}, J_{\max}]$), `NEON10-B1` (selective shadow probing only when $N \cdot \mathrm{EVCI} > \text{cost}$), `NEON10-C1` (tractable low-dimensional DP synthesis), `NEON10-D1` (L5 shadow/fusion operators + gated L4 macros), `NEON10-E1` (hierarchical negative-certificate compression), and `NEON10-F1` (split-transaction full AdamW rollback). $\blacksquare$

---

### Nine-Agent Responsibility Mapping (Section 9)
- **Agent A:** `NEON10-A1`, `A2`, `B1` (endogenous observational identifiability & shadow probing).
- **Agent B:** `NEON10-C1`, `D1` (correlation-aware synthesis & L1–L5 operator construction).
- **Agent C:** `NEON10-A2`, `C1`, `D1`, `E1` (stateful rewrites, structural collapses, knowledge compression).
- **Agent H:** `NEON10-B1`, `D1`, `E1`, `G1` (EVCI probing economics, 6-cost macro accounting, hierarchical indexing).
- **Agent J 2.0:** `NEON10-B1` (interval-valued cost bounds & adaptive probe stopping).
- **Agent L:** `NEON10-F1` (full AdamW transactional optimization, pure $v_t$ pollution & split-transaction negative memory).
- **Agent N:** `NEON10-F1`, `G1` (persistent split-state integration & locked-verifier recursion).
- **Agent S 2.0:** `NEON10-C1`, `D1`, `E1`, `G1` (unified foundations of recursive investigative improvement).
- **Agent V:** `NEON09-ERR-1/2`, `NEON10-A1`, `A2`, `F1`, `G1` (adversarial counterexamples, impossibility regimes & verification integrity).
