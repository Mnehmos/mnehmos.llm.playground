# CIE-NEON09 — Constructive Developmental Strategy Algebra

**Research Lineage:** `CIE-NEON09` (continuing `CIE-NEON-08` from commit `20ce0a4`, incorporating reported `BENCH33` findings)  
**Role Boundary:** NEON Mathematical Discovery. Independent Lean 4 formalization & kernel verification is owned by **Codex** (see [CODEX_HANDOFF_NEON09.md](file:///c:/dev/llm%20playground/research/cie_neon_09/CODEX_HANDOFF_NEON09.md)). Empirical execution is owned by **BENCH34** and **GLM 5.4** (see [BENCH34_GLM_SPECS.md](file:///c:/dev/llm%20playground/research/cie_neon_09/BENCH34_GLM_SPECS.md)).

> **Verification & Evidence Discipline**
> - **Formal status of `NEON09-*` results:** **PROPOSED / INFORMALLY PROVED — NOT LEAN-VERIFIED.** Exact rational (`fractions.Fraction`) witnesses and counterexamples for all 12 principal theorems and the `NEON08` audit corrections have been checked via [verify_neon09.py](file:///c:/dev/llm%20playground/research/cie_neon_09/verify_neon09.py) (10/10 modules passed; artifact: [neon09_verification.json](file:///c:/dev/llm%20playground/research/cie_neon_09/neon09_verification.json)). Lean 4 kernel checking awaits Codex.
> - **Evidence classification:**
>   - *Locally recovered artifacts:* `CIE-NEON-08` (commit `20ce0a4`), `CIE-FV02` (`b508a9b`), `CIE-GLM01`.
>   - *Reported evidence (no local executable archive in this workspace):* `BENCH32` and `BENCH33` (researcher-designed operational reorganization outperforming perfect retrospective selection among the original investigative strategies; historical constraint reuse reducing subsequent acquisition expenditure).
> - **Central Economic Question:** *How can a finite intelligence discover better methods of discovery without spending more resources on searching, testing, rolling back, and verifying than the resulting improvement is worth?*

---

## 0. Critical Audit & Corrections of `CIE-NEON-08` Before Extension

Before extending `NEON08`, an adversarial audit identified **six genuine overstatements or scope omissions** in [CIE_NEON_08_THEORY.md](file:///c:/dev/llm%20playground/research/cie_neon_08/CIE_NEON_08_THEORY.md) (preserved unchanged at `20ce0a4`). All six are corrected explicitly here and propagated to Codex:

| Audit ID | Affected `NEON08` Claim | Identified Overstatement / Gap | Exact Correction Adopted in `NEON09` |
|---|---|---|---|
| **`NEON08-ERR-1`** | `NEON08-B1` (Part 2 & 3) | Claimed conditional strategies cannot beat $J_{\text{ora}}(\mathcal{A}_0)$, conflating *state-free top-level selection* with *mid-execution adaptive branching*; also omitted **search & failed-candidate rollback cost** $C_{\text{search}}(\mathcal{S})$ from the escape inequality | Separate state-free top-level selection (truly capped by $J_{\text{ora}}$) from mid-execution prefix-sharing conditional execution (witness in `verify_neon09.py`: cost `8 < 10 = J_ora`). Charge full $C_{\text{search}}(\mathcal{S}) + F_{\text{verif}}$ in `NEON09-04` |
| **`NEON08-ERR-2`** | `NEON08-B3` (Part 2) | "No-Masked-Synergy" was partially circular and missed **non-monotone safety-path traps** where removing two coupled atoms together is safe & optimal, while every single-atom safe removal either violates safety or raises loss | Refuted by explicit 3-atom witness (`verify_neon09.py`: `{1,2,3}` has `(L=10, D=0)`, single drops are unsafe or `L=12`, yet `{3}` achieves `(L=5, D=0)`). Replace with non-circular bounded-order / separable-subgraph guarantees (`NEON09-03`, `09-06`) |
| **`NEON08-ERR-3`** | `NEON08-B2` & `B3` | Modeled state abstractly without **optimizer moments $(m_t, v_t)$**, caches, or constraint buffers; omitted probe pollution from weight-only rollback | Formalize full developmental state $\Sigma = (\theta, m_t, v_t, t, \mathcal{K}_{\text{hist}}, \mathcal{C}_{\text{cache}})$ and prove the **Optimizer-History Pollution Theorem** (`NEON09-10`) |
| **`NEON08-ERR-4`** | `NEON08-B4` | Implicitly assumed zero-cost sound miss detection absorbed into $c_{\mathcal{K}}$ | Separate certificate cost $c_{\text{cert}}$ and false-acceptance penalty $\alpha_{\text{FA}} L_{\text{pen}}$ explicitly (`NEON09-08`, `09-11`) |
| **`NEON08-ERR-5`** | `NEON08-H1` (F1) | Claimed each strictly positive VRDI cycle raises *net* utility by $\ge c_{\min}$; in fact a cycle with gross gain $c_{\min} + \epsilon$ raises *net* utility by only $\epsilon$, though it consumes $\ge c_{\min}$ of *gross headroom* (unamortized) or *budget* $R_{\text{tot}}$ | State F1 sharply as a **gross-headroom ceiling** $K_{\max} \le \lfloor(V_{\max}-V_0)/c_{\min}\rfloor$ for unamortized cycles (or budget ceiling $\lfloor R_{\text{tot}}/c_{\min}\rfloor$), noting amortization over $N_t$ episodes shrinks per-episode verification cost to $c_{\min}/N_t$ (`verify_neon09.py`: 6 vs. 60 cycles) |
| **`NEON08-ERR-6`** | `NEON08-D2` (Part 2) | Treated orthogonal parameter rotations $Q$ as generally function-preserving across neural networks | Restrict exact function-preserving $GL(r)/O(r)$ rotations to linear sub-blocks ($W_Q^\top W_K$, $W_O W_V$, linear readouts); elementwise nonlinear layers ($\mathrm{ReLU}/\mathrm{GeLU}$) admit only positive-diagonal-permutation symmetries |

---

## 1. Constructive Algebra of Computational Strategies & Procedure Transformations *(Priority 1)*

### Theorem `NEON09-01` — Typed Stateful Strategy Algebra & Exact Operational Cost Semantics

- **Explicit Definitions:** Over an ordered field $(K, +, \cdot, \le)$ (`CIE_FV02.OrderedField K`), define:
  1. **Full Developmental State:** $\Sigma = (\theta, \Omega, \mathcal{K}_{\text{hist}}, \mathcal{C}_{\text{cache}})$, where $\theta \in K^P$ are weights, $\Omega = (m_t, v_t, t, \eta)$ is optimizer history, $\mathcal{K}_{\text{hist}}$ is the persistent historical constraint store, and $\mathcal{C}_{\text{cache}}$ is the ephemeral memoization cache.
  2. **Atomic Operational Step:** An operator $e = (\mathrm{sem}_e, R(e), W(e), c_e, \mathrm{fail}_e)$ where $\mathrm{sem}_e : \Sigma \to \Sigma$ is deterministic state transition, $R(e), W(e) \subseteq \mathcal{V}$ are its read and write variable sets, $c_e : \Sigma \to K_{\ge 0}$ is execution cost, and $\mathrm{fail}_e : \Sigma \to \{0, 1\}$ is an optional short-circuit rejection predicate (for investigative filters/verifiers).
  3. **Constructive Strategy Term Grammar $\mathcal{L}_{\text{strat}}$:**
     $$S \;\;::=\;\; \mathrm{Skip} \;\mid\; e \;\mid\; S_1 ; S_2 \;\mid\; S_1 ;_{\text{sc}} S_2 \;\mid\; \mathrm{If}(p, S_1, S_2) \;\mid\; \mathrm{Memo}(e, \mathrm{key}) \;\mid\; \mathrm{Txn}(S, \mathcal{V}_{\text{lock}})$$
     where $;$ is unconditional sequence, $;_{\text{sc}}$ is short-circuit sequence (halting if $S_1$ raises $\mathrm{fail}$), $\mathrm{If}$ is conditional execution, $\mathrm{Memo}$ is keyed caching, and $\mathrm{Txn}$ is atomic transactional evaluation (`NEON09-10`).
  4. **Six Constructive Rewrite Operators $\mathcal{G}_0 = \{\mathrm{Reorder}, \mathrm{Factor}, \mathrm{Dedup}, \mathrm{Cache}, \mathrm{Spec}, \mathrm{Cond}\}$:** Partial endomorphisms $\tau : \mathcal{L}_{\text{strat}} \rightharpoonup \mathcal{L}_{\text{strat}}$ acting on strategy subterms.
- **Mathematical Statement (Exact Operational Cost Composition Laws):**
  Under input distribution $\mu$ over initial states $\Sigma$:
  1. *(Unconditional Sequence)* $\mathbb{E}_\mu[c(S_1 ; S_2)] = \mathbb{E}_\mu[c(S_1)] + \mathbb{E}_{\llbracket S_1 \rrbracket_\# \mu}[c(S_2)]$.
  2. *(Short-Circuit Sequence)* Letting $p_{\text{fail}}(S_1) := \Pr_\mu[\mathrm{fail}(S_1) = 1]$,
     $$\mathbb{E}_\mu[c(S_1 ;_{\text{sc}} S_2)] = \mathbb{E}_\mu[c(S_1)] + (1 - p_{\text{fail}}(S_1)) \cdot \mathbb{E}_\mu\big[c(S_2) \mid \mathrm{fail}(S_1) = 0\big].$$
  3. *(Memoized Step)* With cache-hit probability $f_{\text{dup}} \in [0, 1]$, lookup cost $c_{\text{lk}}$, store cost $c_{\text{st}}$, and per-query maintenance $c_{\text{m}}$,
     $$\mathbb{E}_\mu[c(\mathrm{Memo}(e, \mathrm{key}))] = c_{\text{lk}} + c_{\text{m}} + (1 - f_{\text{dup}}) \cdot \big(\mathbb{E}_\mu[c(e) \mid \text{miss}] + c_{\text{st}}\big).$$
  4. *(Rewrite Monoid Structure)* Valid rewrites form a partial monoid $(\mathcal{G}_0^*, \circ, \mathrm{id})$ under composition, which is **non-commutative** and **non-confluent** in general (`NEON09-03`).
- **Constructive Proof:** Direct structural induction on $\mathcal{L}_{\text{strat}}$ and law of total expectation over $\mathrm{fail}(S_1) \in \{0, 1\}$ and $\text{hit} \in \{0, 1\}$. Verified in `verify_neon09.py` (`NEON09-01`: $c_1=2, p_1=3/4, c_2=20 \implies \mathbb{E}[c]=7 < 22$). $\blacksquare$
- **Computational Complexity:** Evaluating exact operational cost on a DAG of $|V|$ nodes from empirical telemetry statistics takes $O(|V|)$.
- **Scope Limitations:** Assumes additive resource cost metric (FLOPs, latency, or probe counts); non-additive parallel wall-clock time replaces $+$ with $\max$ on parallel branches.

---

## 2. Semantic Preservation Under Procedure Transformations *(Priority 2)*

### Theorem `NEON09-02` — Exact Semantic-Preservation Soundness Conditions & Tight Violation Counterexamples

- **Explicit Definitions:** Two strategy terms $S, S' \in \mathcal{L}_{\text{strat}}$ are **observationally semantically equivalent on domain $\mathcal{D} \subseteq \Sigma$** ($S \equiv_{\mathcal{D}} S'$) iff for every $s \in \mathcal{D}$, $\pi_{\text{obs}}(\llbracket S \rrbracket(s)) = \pi_{\text{obs}}(\llbracket S' \rrbracket(s))$ (identical persistent outputs, accepted hypothesis set, and external state projection $\pi_{\text{obs}}$, ignoring ephemeral cache $\mathcal{C}_{\text{cache}}$).
- **Mathematical Statement (Soundness Conditions for All 6 Rewrites):**
  1. **Reorder ($e_1 ; e_2 \mapsto e_2 ; e_1$, or $e_1 ;_{\text{sc}} e_2 \mapsto e_2 ;_{\text{sc}} e_1$):** Sound whenever **Bernstein Independence** holds:
     $$W(e_1) \cap R(e_2) = \emptyset \;\wedge\; W(e_2) \cap R(e_1) = \emptyset \;\wedge\; W(e_1) \cap W(e_2) = \emptyset$$
     (or semantic commutativity $\llbracket e_2 \rrbracket \circ \llbracket e_1 \rrbracket = \llbracket e_1 \rrbracket \circ \llbracket e_2 \rrbracket$ on $\mathcal{D}$), and for $;_{\text{sc}}$ both steps are side-effect-free on failure (so accepted set $\{s : \neg \mathrm{fail}_1(s) \wedge \neg \mathrm{fail}_2(s)\}$ is symmetric).
  2. **Factor ($\mathrm{If}(p, e_0 ; S_1, e_0 ; S_2) \mapsto e_0 ; \mathrm{If}(p, S_1, S_2)$):** Sound **if** $W(e_0) \cap R(p) = \emptyset$ (hoisted prefix $e_0$ does not mutate any variable read by branch guard $p$).
  3. **Deduplicate ($e ; S ; e \mapsto e ; S$):** Sound **if** $W(S) \cap R(e) = \emptyset$ AND $e$ is **idempotent** on reachable states ($\llbracket e \rrbracket \circ \llbracket e \rrbracket = \llbracket e \rrbracket$).
  4. **Cache / Memoize ($e \mapsto \mathrm{Memo}(e, \mathrm{key})$):** Sound **iff** $\mathrm{key}$ is a **sufficient invariant** for $e$ ($\mathrm{key}(s_1) = \mathrm{key}(s_2) \implies \mathrm{out}_e(s_1) = \mathrm{out}_e(s_2)$) AND every write to $R(e)$ invalidates or version-bumps $\mathrm{key}$ (zero stale hits).
  5. **Specialize ($S \mapsto \mathrm{Spec}(S, \mathcal{D})$):** Sound on $\mathcal{D}$ **iff** $\mathcal{D}$ is a certified entry invariant ($\forall s \in \mathcal{D},\, \llbracket \mathrm{Spec}(S, \mathcal{D}) \rrbracket(s) = \llbracket S \rrbracket(s)$); unconditionally sound only when guarded as $\mathrm{If}(s \in \mathcal{D}, \mathrm{Spec}(S, \mathcal{D}), S)$.
  6. **Conditional / Short-Circuit Guarding ($e_1 ; e_2 \mapsto e_1 ;_{\text{sc}} e_2$):** Sound **iff** downstream consumers ignore $\llbracket e_2 \rrbracket$ whenever $\mathrm{fail}_1(s) = 1$ AND $W(e_2)$ contains no persistent side effects required by later episodes.
- **Constructive Proof & Tight Counterexamples (All 6 Verified in `verify_neon09.py`):**
  Each soundness claim follows directly from frame preservation ($x \notin W(e) \implies \llbracket e \rrbracket(s)[x] = s[x]$). Violating ANY single side condition breaks semantics:
  - *Reorder violation:* $e_1: x \leftarrow x+1$, $e_3: y \leftarrow 2x$ ($W(e_1) \cap R(e_3) = \{x\}$): at $s_0 = (3,5,7)$, $e_3(e_1(s_0)) = (4, 8, 7) \neq (4, 6, 7) = e_1(e_3(s_0))$.
  - *Factor violation:* $p(s) = (x == 3)$, $e_1: x \leftarrow x+1$: hoisting $e_1$ flips $p$ from true to false ($z = 17$ vs. $z = -3$).
  - *Dedup violation:* Non-idempotent $e_1: x \leftarrow x+1$ yields $x = 5 \neq 4$.
  - *Stale Cache violation:* Caching $x^2 = 9$ without invalidating after $x \leftarrow 4$ returns $9 \neq 16$.
  - *Specialize violation:* Replacing $|x|$ with $x$ fails at $x = -3$ ($3 \neq -3$). $\blacksquare$
- **Computational Complexity:** Static read/write Bernstein check takes $O(|R| + |W|)$ via bitsets; dynamic invariant check requires guard overhead $c_{\text{guard}}$ charged in `NEON09-04`.
- **Complete Developmental Economics:** Unsound rewrites can create fake speedups with catastrophic semantic/preservation errors; therefore soundness preconditions are **hard constraints** checked prior to cost optimization.

---

## 3. Transformation Composition Interference *(Priority 3)*

### Theorem `NEON09-03` — Rewrite Non-Confluence, Destructive Composition Interference & The $k = 3$ Correlation Threshold

- **Explicit Definitions:** For strategy $S$ and two individually sound, individually profitable rewrites $\tau_1, \tau_2$ ($\Delta J(\tau_1) = J(\tau_1(S)) - J(S) < 0$, $\Delta J(\tau_2) < 0$), define the **Rewrite Composition Interaction Residual**:
  $$\mathcal{I}_{\text{rw}}(\tau_1, \tau_2; S) := \big(J(\tau_2(\tau_1(S))) - J(S)\big) - \big(\Delta J(\tau_1) + \Delta J(\tau_2)\big).$$
  $\tau_1, \tau_2$ exhibit **destructive interference** when $\mathcal{I}_{\text{rw}} > 0$, and **strictly self-defeating composition** when $J(\tau_2(\tau_1(S))) > \min(J(\tau_1(S)), J(\tau_2(S)))$.
- **Mathematical Statement:**
  1. *(Three Exact Mechanisms of Destructive Composition Interference)* Individually sound and profitable transformations interfere destructively under composition in three distinct algebraic ways:
     - **(M1) Cache-Key Breakage:** $\tau_1$ (specialization/relabeling) reduces step execution cost yet splits cache keys ($f_{\text{dup}} \downarrow$), turning $\tau_2$ (caching) from net-saving into net-loss due to lookup/store overhead, yielding $J(\tau_2 \circ \tau_1) > \max(J(\tau_1), J(\tau_2))$!
     - **(M2) Correlated Short-Circuit Filter-Selectivity Inversion (Exact $k = 3$ Threshold!):**
       - For **$k = 2$** short-circuit filters $(f_1, f_2)$, correlation **cannot** invert the pairwise ordering criterion: $\mathbb{E}[c(f_1 ;_{\text{sc}} f_2)] - \mathbb{E}[c(f_2 ;_{\text{sc}} f_1)] = p_2 c_1 - p_1 c_2$ depends *solely* on marginal rejection probabilities $p_1, p_2$!
       - Starting at **$k = 3$** filters, positive correlation breaks marginal Smith-Rule sorting: placing two positively correlated high-$p/c$ filters adjacent wastes the second filter's work, whereas interleaving a disjoint lower-marginal-$p/c$ filter strictly beats marginal Smith sorting!
     - **(M3) Precondition Destruction (Soundness Interference):** $\tau_1$ mutates a variable in $R(p)$ or $R(e)$, rendering $\tau_2(\tau_1(S))$ semantically **unsound** even though $\tau_1(S)$ and $\tau_2(S)$ are individually sound.
  2. *(Sufficient Non-Interference & Confluence Condition)* If $\tau_1, \tau_2$ rewrite **read/write-disjoint, cache-key-disjoint subgraphs** $G_1, G_2$ of $S$ whose short-circuit failure events are conditionally independent, then $\mathcal{I}_{\text{rw}}(\tau_1, \tau_2; S) = 0$ and $\tau_2 \circ \tau_1(S) \equiv \tau_1 \circ \tau_2(S)$ (both semantically and operationally confluent).
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-03`):**
  - *M1 witness:* $J(S_0) = 20$. $\tau_1$ (specialize) drops cost to $15$ ($\Delta = -5$) but breaks 50% cache key repeats to 0%. $\tau_2$ (cache, lookup $2$) drops $S_0$ to $12$ ($\Delta = -8$). Composing $\tau_2 \circ \tau_1$ yields cost $15 + 2 = 17$, **strictly worse than BOTH $\tau_1$ ($15$) and $\tau_2$ ($12$)**, with exact destructive residual $\mathcal{I}_{\text{rw}} = +10 > 0$!
  - *M2 exact $k=2$ algebraic proof:* $\mathbb{E}[c(f_1;_{\text{sc}} f_2)] = c_1 + (1-p_1)c_2$ and $\mathbb{E}[c(f_2;_{\text{sc}} f_1)] = c_2 + (1-p_2)c_1$; their difference $(c_1 + c_2 - p_1 c_2) - (c_2 + c_1 - p_2 c_1) = p_2 c_1 - p_1 c_2$ cancels joint probability $\Pr[\mathrm{fail}_1 \wedge \mathrm{fail}_2]$ identically!
  - *M2 exact $k=3$ witness:* On 8 equiprobable inputs $\{0..7\}$: $f_1, f_2$ (cost $2$ each) both reject $\{0,1,2,3\}$ ($p/c = 1/4$); $f_3$ (cost $3$) rejects $\{4,5,6\}$ ($p/c = 1/8$). Marginal Smith sort $(f_1; f_2; f_3)$ costs $9/2 = 4.50$; optimal correlated order $(f_1; f_3; f_2)$ costs $15/4 = 3.75 < 4.50$! $\blacksquare$
- **Computational Complexity:** Checking subgraph disjointness for non-interference takes $O(|V| + |E|)$; pairwise interference screening over $r$ active rewrites takes $O(r^2)$.
- **Falsifiable Prediction:** In BENCH34, composing specialization + caching without key-canonicalization will produce $\mathcal{I}_{\text{rw}} > 0$ (slower than caching alone), and on correlated 3-constraint pipelines, conditional-selectivity sorting will beat marginal $p/c$ sorting.

---

## 4. Exceeding the Economic Ceiling of the Original Repertoire *(Priority 4)*

### Theorem `NEON09-04` — Search-Inclusive Ceiling Escape & Exact Smith-Rule Reordering Gain *(Correcting `NEON08-B1` & Explaining `BENCH33`)*

- **Explicit Definitions:** Let $\mathcal{A}_0$ be the original finite repertoire with retrospective oracle cost $J_{\text{ora}}(\mathcal{A}_0, \mu) = \mathbb{E}_\mu[\min_{a \in \mathcal{A}_0} J(a, h)]$. Let an autonomous search procedure $\mathcal{S}$ spend total search + candidate-probe + transactional-rollback cost $C_{\text{search}}(\mathcal{S})$ and verification cost $F_{\text{verif}}(\sigma^*)$ to synthesize $\sigma^* \notin \mathcal{A}_0$, with per-episode constructive surplus $S_{\text{const}}(\sigma^*) := J_{\text{ora}}(\mathcal{A}_0, \mu) - \mathbb{E}_\mu[J_{\text{exec}}(\sigma^*, h)]$, recurring maintenance cost $c_{\text{maint}}$, and fallback probability $p_{\text{fb}}$ incurring excess fallback cost $\Delta_{\text{fb}}$.
- **Mathematical Statement:**
  1. *(Necessary & Sufficient Search-Inclusive Ceiling Escape)* Over $N \ge 1$ future episodes, autonomous synthesis of $\sigma^*$ via $\mathcal{S}$ achieves strictly lower total expenditure than the **omniscient retrospective oracle** over $\mathcal{A}_0$ **if and only if**
     $$S_{\text{const}}(\sigma^*) - c_{\text{maint}} - p_{\text{fb}} \cdot \Delta_{\text{fb}} \;>\; \frac{C_{\text{search}}(\mathcal{S}) + F_{\text{verif}}(\sigma^*)}{N}.$$
  2. *(Economic Undiscoverability Corollary)* Even if a strategy $\sigma^* \in \mathcal{W}$ exists with $s^* := S_{\text{const}}(\sigma^*) - c_{\text{maint}} - p_{\text{fb}}\Delta_{\text{fb}} > 0$, any search procedure requiring $K_{\text{req}} \ge (N \cdot s^* - F_{\text{verif}}) / c_{\text{eval}}$ evaluations achieves **strictly non-positive net value** against the oracle!
  3. *(Exact Smith-Rule Operational Escape — Explaining `BENCH33`)* For any independent short-circuit filter pipeline $e_1 ;_{\text{sc}} \dots ;_{\text{sc}} e_k$ with $c_i > 0, p_i \in (0, 1]$, sorting steps in descending order of $p_i / c_i$ uniquely minimizes expected cost. Every adjacent inversion $p_{i+1}/c_{i+1} > p_i/c_i$ yields exact per-episode swap saving
     $$\Delta J_{\text{swap}}(i, i+1) = \Big(\prod_{j < i} (1 - p_j)\Big) \cdot (p_{i+1} c_i - p_i c_{i+1}) \;>\; 0.$$
     Consequently, whenever **every** strategy in $\mathcal{A}_0$ contains an inverted or unfactored operational sequence, operational reorganization strictly exceeds $J_{\text{ora}}(\mathcal{A}_0, \mu)$!
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-04`):**
  1. Rearranging $N \cdot J_{\text{ora}} > C_{\text{search}} + F_{\text{verif}} + N \cdot (\mathbb{E}[J_{\text{exec}}] + c_{\text{maint}} + p_{\text{fb}} \Delta_{\text{fb}})$ and dividing by $N > 0$ gives the exact iff.
  2. Immediate by setting $C_{\text{search}} = K_{\text{req}} c_{\text{eval}}$.
  3. Standard adjacent-exchange argument on $c_i + (1-p_i)c_{i+1}$ vs. $c_{i+1} + (1-p_{i+1})c_i$ weighted by prefix survival probability $\prod_{j < i}(1-p_j) > 0$. Verified in `verify_neon09.py`: swapping $(c_A=10, p_A=1/5)$ and $(c_B=2, p_B=3/5)$ saves exact `28/5 = 5.6`/episode; guided search (`K=3`, cost `20`) achieves net `+30 > 0` over $N=10$, while unguided search (`K=20`, cost `88`) yields `-38 < 0` (economically undiscoverable at $N=10$)! $\blacksquare$
- **Scope Limitations:** Smith's rule requires conditional independence of filters; for correlated $k \ge 3$ filters, greedy conditional $p(e \mid \text{prefix})/c(e)$ gives a provable 4-approximation (classic pipelined-filter scheduling) while exact optimality is NP-hard!

---

## 5. Minimal Operational Observations Sufficient for Transformation Discovery *(Priority 5)*

### Theorem `NEON09-05` — Minimal Sufficient Operational Telemetry & Exact Caching Break-Even Law

- **Explicit Definitions:** Let $\mathcal{T}_{\text{pass}}(S, n)$ denote **passive operational telemetry** collected *during normal execution* of baseline strategies in $\mathcal{A}_0$ over $n$ episodes (at negligible instrumentation overhead $c_{\text{log}} \ll c_{\text{eval}}$, zero off-policy probes!).
- **Mathematical Statement (Minimal Sufficient Statistics per Rewrite Class):**
  1. **Reorder (Independent Filters):** The $2k$ scalars $\{(\hat{c}_i, \hat{p}_i)\}_{i=1}^k$ are **minimal sufficient** to identify the globally optimal permutation ($O(k)$ memory, zero full trace storage!). *Tight lower bound:* Under correlated $k \ge 3$ filters (`NEON09-03`), $O(k)$ marginal scalars are strictly **insufficient**; at least pairwise/conditional rejection counts $\hat{p}_{j \mid i}$ ($O(k^2)$ scalars) are necessary to detect redundancy.
  2. **Cache / Memoize (Exact Break-Even Theorem):** The 4 scalars $(f_{\text{dup}}(e), c(e), c_{\text{lk}}, c_{\text{st}})$ plus $c_{\text{m}}$ are **necessary and sufficient**: caching step $e$ strictly reduces expected cost **if and only if**
     $$f_{\text{dup}}(e) \;>\; f_{\text{crit}}(e) := \frac{c_{\text{lk}} + c_{\text{st}} + c_{\text{m}}}{c(e) + c_{\text{st}}}.$$
  3. **Factor & Dedup:** Static read/write bitsets $(R(e), W(e), R(p))$ ($O(|V|)$ bits) plus branch entry frequency $\Pr[p]$ are sufficient to identify all sound profitable hoists and idempotent deduplications.
  4. **Finite-Sample Passive Certification:** With bounded step costs $c_i \in [0, C_{\max}]$, an observed swap gain $\hat{\Delta}_{ij} = \hat{p}_j \hat{c}_i - \hat{p}_i \hat{c}_j$ from $n$ passive executions certifies true positivity ($\Delta_{ij} > 0$) with probability $\ge 1 - \delta$ whenever $\hat{\Delta}_{ij} > 2 C_{\max} \sqrt{\frac{\ln(4/\delta)}{2n}}$ (Hoeffding bound) — requiring **zero** exploratory probes!
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-05`):**
  For caching: $c(e) > c_{\text{lk}} + c_{\text{m}} + (1 - f_{\text{dup}})(c(e) + c_{\text{st}}) \iff f_{\text{dup}}(c(e) + c_{\text{st}}) > c_{\text{lk}} + c_{\text{st}} + c_{\text{m}} \iff f_{\text{dup}} > f_{\text{crit}}$. Verified exact in `verify_neon09.py`: for $c(e)=20, c_{\text{lk}}=2, c_{\text{st}}=4, c_{\text{m}}=1$, $f_{\text{crit}} = 7/24$ (`saving(7/24) = 0`, `saving(1/3) = +1`, `saving(1/4) = -1`). $\blacksquare$
- **Complete Developmental Economics:** Replaces BENCH32's exhaustive $O(|H|^2)$ pair extraction (`126,430` pairs) with $O(k)$ passive counters collected for free during normal operation!

---

## 6. Bounds on the Cost of Searching for Improved Procedures *(Priority 6)*

### Theorem `NEON09-06` — Black-Box Search Lower Bound vs. Telemetry-Guided Polynomial Upper Bound & Optimal Search Stopping

- **Explicit Definitions:** Let $\mathcal{W}_L(\mathcal{G}_0)$ be the space of rewrite derivations of depth $\le L$ under grammar $\mathcal{G}_0$ with branching factor $b = |\mathcal{G}_0|$ ($|\mathcal{W}_L| = \Theta(b^L)$).
- **Mathematical Statement:**
  1. *(Black-Box Impossibility Lower Bound)* If an unknown profitable strategy $\sigma^*$ is hidden uniformly among $M = |\mathcal{W}_L|$ syntactically valid derivations with no structural telemetry correlation, **every** randomized black-box search algorithm finding $\sigma^*$ with probability $\ge 1/2$ requires at least $M / 2 = \Omega(b^L)$ candidate evaluations (total cost $\Omega(b^L c_{\text{eval}})$). For any depth $L > \log_b(2 N s^* / c_{\text{eval}})$, black-box discovery is **mathematically guaranteed to have negative expected net developmental value**!
  2. *(Telemetry-Guided Polynomial Collapse)* Using passive sufficient statistics (`NEON09-05`):
     - Reordering $k$ independent filters collapses from $k!$ (black-box lower bound $k!/2$) to **$O(k \log k)$** comparisons and **$0$ extra online evaluations** (e.g., for $k=8$: $20{,}160$ evals $\to 24$ comparisons, verified in `verify_neon09.py`!).
     - Caching/deduplication over $k$ independent steps collapses from $2^k$ subsets to **$O(k)$** threshold checks (`f_dup > f_crit`).
     - Bounded pairwise interference screening (`NEON09-03`) runs in **$O(k^2)$**.
  3. *(Exact Economic Search-Stopping Rule)* For sequential search over ranked candidates $1, 2, \dots$ with residual expected improvement $\mathbb{E}[\Delta_j^+]$ for candidate $j$, search MUST halt at the first $j$ where $N \cdot \mathbb{E}[\Delta_j^+] \le c_{\text{eval}} + c_{\text{txn}}$; continuing beyond this horizon strictly lowers expected net developmental value.
- **Constructive Proof:** Part 1 follows by Yao's minimax principle: any deterministic ordering inspecting $q$ of $M$ uniformly placed needles hits with probability $q / M$, hence $q / M \ge 1/2 \implies q \ge M / 2$. Part 2 follows directly from `NEON09-04` (Smith sorting) and `NEON09-05` (per-node threshold). Part 3 is the exact marginal Bellman condition for optimal stopping under linear evaluation cost. $\blacksquare$
- **Scope Limitations:** When the true optimal transformation involves *non-local* correlated multi-step interactions ($k \ge 3$ filters or coupled cache-specialization), telemetry reduces search from $b^L$ to a small Pareto frontier, not always to $0$ online probes.

---

## 7. Generalization Across Unfamiliar Mathematical Environments *(Priority 7)*

### Theorem `NEON09-07` — Structural Soundness Transfer vs. Operational Shift Margin Bound & Negative-Transfer Witness

- **Explicit Definitions:** Consider source environment $\mathcal{E}_1$ and unfamiliar target environment $\mathcal{E}_2$ sharing the operational step interface $\mathcal{E}$ with possibly shifted operational statistics $(c_{i,2}, p_{i,2})$ satisfying $|p_{i,2} - p_{i,1}| \le \delta_p$ and $|c_{i,2} - c_{i,1}| \le \delta_c$ (with $c_{i,1} \le C_{\max}$, $p_{i,1} \in [0, 1]$).
- **Mathematical Statement:**
  1. *(Invariant Soundness Transfer)* A rewrite $\tau$ discovered on $\mathcal{E}_1$ remains **semantically sound** on $\mathcal{E}_2$ **iff** its algebraic precondition predicate $\Phi_{\text{sound}}(\tau)$ (`NEON09-02`: Bernstein disjointness, idempotence, key sufficiency) holds in $\mathcal{E}_2$ — completely independent of data distribution shift!
  2. *(Exact Operational Shift Margin Bound for Profitability Transfer)* For an independent-filter swap $(i, j)$ with source margin $M_1 := p_{j,1} c_{i,1} - p_{i,1} c_{j,1} > 0$, the swap is **guaranteed to remain strictly profitable on every unfamiliar environment $\mathcal{E}_2$** within shift box $(\delta_p, \delta_c)$ whenever:
     $$M_1 \;>\; 2 C_{\max} \delta_p + 2 \delta_c + 2 \delta_p \delta_c.$$
  3. *(Sound-but-Harmful Negative Transfer)* Semantic soundness transfer does **not** imply economic generalization: whenever selectivity order flips across environments ($p_{j,2}/c_{j,2} < p_{i,2}/c_{i,2}$), transplanting a 100% semantically sound rewrite from $\mathcal{E}_1$ strictly degrades performance on $\mathcal{E}_2$.
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-07`):**
  Expand the worst-case drop in $M_2 = p_{j,2} c_{i,2} - p_{i,2} c_{j,2}$:
  $$M_2 \ge (p_{j,1} - \delta_p)(c_{i,1} - \delta_c) - (p_{i,1} + \delta_p)(c_{j,1} + \delta_c) = M_1 - \delta_p(c_{i,1} + c_{j,1}) - \delta_c(p_{j,1} + p_{i,1}) - 2\delta_p\delta_c \ge M_1 - (2 C_{\max}\delta_p + 2\delta_c + 2\delta_p\delta_c) > 0.$$
  Verified exact in `verify_neon09.py`: $M_1 = 38/5 = 7.6 > 26/5 = 5.2 \implies M_{2,\text{worst}} = 47/10 = 4.7 > 0$; whereas flipping selectivities to $p'_1 = 4/5, p'_2 = 1/10$ yields $M_{2,\text{bad}} = -3/5 < 0$ despite identical semantics! $\blacksquare$
- **Complete Developmental Economics:** Explains why transferred rewrites should enter unfamiliar environments as **warm-start priors verified by passive telemetry** (`NEON09-05`), never blindly locked in!

---

## 8. Historical Developmental Experience & Constraint Reuse *(Priority 8 — Explaining `BENCH33`)*

### Theorem `NEON09-08` — Experience-Guided Search Contraction & Stale-Memory Turnaround Law

- **Explicit Definitions:** Let $\mathcal{H}_t = \{(g_r, \mathrm{sig}_r, \tau_r)\}_{r=1}^{M_t}$ be an experience store of $M_t$ historical constraints and verified rewrite templates. On a new task with fresh discovery/acquisition cost $C_{\text{fresh}}$, historical reuse pays index-lookup cost $c_{\text{lookup}}(M_t)$, verifies $k_{\text{hit}}$ matched constraints at cost $c_{\text{check}}$ each, contracts remaining search by factor $\gamma_{\text{prune}} \in (0, 1]$, and incurs stale/false-transfer recovery penalty $p_{\text{stale}} C_{\text{recover}}$.
- **Mathematical Statement:**
  1. *(Necessary & Sufficient Reuse Profitability Law)* Historical constraint/experience reuse strictly reduces acquisition expenditure below fresh discovery **if and only if**
     $$(1 - \gamma_{\text{prune}}) \cdot C_{\text{fresh}} \;>\; c_{\text{lookup}}(M_t) + k_{\text{hit}} c_{\text{check}} + p_{\text{stale}} C_{\text{recover}}.$$
  2. *(Exponential Contraction via Shared Invariants — Explaining `BENCH33`)* When $k_{\text{shared}}$ verified independent binary constraints transfer cleanly from $\mathcal{H}_t$ (with hash/trie lookup $c_{\text{lookup}}(M_t) = O(\log M_t)$ and $p_{\text{stale}} \approx 0$), surviving hypothesis/rewrite space contracts by $\gamma_{\text{prune}} \le 2^{-k_{\text{shared}}}$, producing exponential reduction in subsequent acquisition cost.
  3. *(Unindexed Bloat & Stale-Constraint Turnaround)* If $M_t$ grows unchecked with linear scan lookup $c_{\text{lookup}}(M_t) = \Omega(M_t)$ OR if unverified stale constraints drive $p_{\text{stale}} C_{\text{recover}}$ above $(1 - \gamma_{\text{prune}}) C_{\text{fresh}}$, historical reuse becomes **strictly more expensive than starting from scratch**!
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-08`):** Direct cost inequality verified in `verify_neon09.py`: $C_{\text{fresh}} = 100$, 3 shared constraints ($\gamma = 1/8$), indexed lookup `2`, check `9`, stale `2` $\implies C_{\text{reuse}} = 25.5$ (**74.5% savings!**); unindexed bloated store (`lookup = 60`, `p_stale = 1/2`) $\implies C_{\text{reuse}} = 107.5 > 100$ (strictly worse than fresh!). $\blacksquare$
- **Computational Complexity:** Requires $O(\log M_t)$ signature indexing + LRU/utility eviction (`NEON09-12`) to prevent $c_{\text{lookup}}(M_t)$ from crossing the turnaround boundary.

---

## 9. Supplied Grammar Discovery vs. Autonomous Operator Construction *(Priority 9)*

### Theorem `NEON09-09` — Expressive-Closure Separation & Macro-Operator Search-Depth Collapse

- **Explicit Definitions:** Let $\mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0)$ denote the set of all strategies reachable by finite sequences of rewrites from researcher-supplied grammar $\mathcal{G}_0$. Distinguish:
  - **In-Grammar Strategy Discovery:** Finding $\sigma \in \mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0)$.
  - **Autonomous Operator Construction:** Synthesizing a new rewrite/computational operator $\omega_{\text{new}} \notin \mathcal{G}_0$ either by **(a) Macro-Encapsulation** (abstracting a recurring depth-$L$ parametric rewrite subgraph into a depth-1 atomic operator $\omega_{\text{macro}}$) or **(b) Algebra-Extending Primitive Synthesis** (introducing a fused semantic operator or new invariant key not expressible in $\mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0)$).
- **Mathematical Statement:**
  1. *(Strict Semantic Expressive Separation)* Suppose every rule in $\mathcal{G}_0$ preserves an operational lower-bound invariant $I(S) \ge I_{\min}$ (e.g., $\mathcal{G}_0 = \{\mathrm{Reorder}, \mathrm{Dedup}\}$ preserves the count $k_{\text{uniq}}$ of distinct primitive evaluations on unique-key inputs, forcing cost $\ge k_{\text{uniq}} c_{\min}$). Then **no** finite search within $\mathrm{Cl}(\mathcal{A}_0, \mathcal{G}_0)$ can ever beat $I_{\min}$; breaking $I_{\min}$ strictly requires **algebra-extending operator synthesis** (e.g., fusing $k_{\text{uniq}}$ linear checks into a single joint operator or canonicalizer).
  2. *(Search-Depth Collapse via Macro-Encapsulation)* If a recurring structural pattern requires depth $L \ge 2$ in $\mathcal{G}_0$ (black-box search cost $\Omega(b^L)$ per `NEON09-06`), encapsulating it as a single macro-operator in $\mathcal{G}_1 = \mathcal{G}_0 \cup \{\omega_{\text{macro}}\}$ collapses future search depth on matching environments from $L$ to $1$ (search cost $O(b + 1)$), achieving exponential search speedup $(b^L / (b + 1))$ whenever grammar size stays bounded (`NEON09-12`).
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-09`):**
  1. Structural induction on derivations in $\mathcal{G}_0 = \{\mathrm{Reorder}, \mathrm{Dedup}\}$: neither rule reduces the set of distinct non-redundant primitive signatures, so cost $\ge k_{\text{uniq}} c_{\min}$ (`4 * 5 = 20`), whereas a synthesized fused operator achieves cost `7 < 20`.
  2. For $b = 6, L = 3$: $b^L = 216$ vs. $b + 1 = 7$ (**30.8×** search reduction!). $\blacksquare$
- **Counterexample to Stronger Claim:** Blindly adding macro-operators for rare patterns slows search on non-matching tasks (`NEON09-12` Grammar-Bloat Collapse!).

---

## 10. Transactional Developmental-State Preservation Including Optimizer History *(Priority 10)*

### Theorem `NEON09-10` — Transactional State Isolation & The Optimizer-History Pollution Theorem

- **Explicit Definitions:** Let the complete persistent neural developmental state be $\Sigma_t = (\theta_t, m_t, v_t, t, \mathcal{B}_t, \mathcal{C}_t)$ (weights, Adam/AdamW first & second moments, step counter, constraint/replay buffer, cache). Define the **Transactional Strategy Operator** $\mathrm{Txn}(\sigma_{\text{cand}}, \Sigma_t, \mathcal{V}_{\text{lock}})$:
  1. Save exact snapshot $\Sigma_{\text{snap}} \leftarrow \Sigma_t$ (or exact sparse delta journal on touched subspace indices $I_{\text{touch}}$);
  2. Execute $\Sigma' \leftarrow \llbracket \sigma_{\text{cand}} \rrbracket(\Sigma_t)$;
  3. Commit $\Sigma'$ **iff** $\mathcal{V}_{\text{lock}}(\Sigma')$ certifies incumbent preservation ($\forall i,\, \Delta L_{\text{inc}, i} \le B_i$) and target progress; otherwise **atomically restore** $\Sigma_t \leftarrow \Sigma_{\text{snap}}$;
  4. Charge total transactional cost $c_{\text{txn}} = c_{\text{snap}} + c_{\text{eval}}(\sigma_{\text{cand}}) + c_{\text{verif}} + \mathbf{1}_{\text{abort}} c_{\text{restore}}$ to search expenditure `NEON09-04`.
- **Mathematical Statement:**
  1. *(Zero-Leakage Safety of Full Transactional Rollback)* Under atomic snapshot-restore of the **complete** state $\Sigma_t$ (including $(m_t, v_t, t)$), any aborted candidate probe leaves **identically zero** perturbation to subsequent optimizer displacements, preserving all `CIE-FV02` total-update invariants (`total_update_safe_proj_optimal`).
  2. *(Optimizer-History Pollution Impossibility — Refuting Weight-Only Rollback!)* Suppose a system rolls back **only weights $\theta_t$** after an aborted unsafe probe with gradient $g_{\text{bad}}$ (leaving Adam first moment mutated to $m_{\text{poll}} = \beta_1 m_t + (1-\beta_1) g_{\text{bad}}$ with $\beta_1 \in (0, 1)$). Then on the very next step with an **individually safe, perfectly incumbent-orthogonal gradient** $g_{\text{good}}$ ($g_{\text{inc}}^\top g_{\text{good}} = 0$) under unit preconditioner $M = I$, $\eta > 0$, $\lambda = 0$, the resulting displacement $\delta_{\text{poll}} = -\eta(\beta_1 m_{\text{poll}} + (1-\beta_1)g_{\text{good}})$ satisfies:
     $$g_{\text{inc}}^\top \delta_{\text{poll}} \;=\; -\eta \beta_1^2 (g_{\text{inc}}^\top m_t) \;-\; \eta \beta_1 (1 - \beta_1) (g_{\text{inc}}^\top g_{\text{bad}}).$$
     Whenever $m_t = 0$ and $g_{\text{inc}}^\top g_{\text{bad}} < 0$ (the probe attempted to increase incumbent loss!), **weight-only rollback provably violates incumbent preservation** ($g_{\text{inc}}^\top \delta_{\text{poll}} > 0$) on the subsequent safe step!
  3. *(Sparse/Subspace Transactional Overhead Bound)* Full dense AdamW snapshot requires $3P$ scalars; for subspace/LoRA/reclaimed-slot probes touching $k_{\text{touch}} \ll P$ coordinates (`CIE-FV02` `RenewableFreedom`), exact delta-journal checkpointing reduces transactional memory & copy cost by factor $P / k_{\text{touch}}$.
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-10`):**
  Direct substitution of $m_{\text{after}} = \beta_1(\beta_1 m_t + (1-\beta_1)g_{\text{bad}}) + (1-\beta_1)g_{\text{good}}$ into $g_{\text{inc}}^\top (-\eta m_{\text{after}})$ using $g_{\text{inc}}^\top g_{\text{good}} = 0$. Verified exact in `verify_neon09.py`: $\beta_1 = 1/2, \eta = 1, g_{\text{inc}} = [1,0], g_{\text{bad}} = [-4,0], g_{\text{good}} = [0,-2]$: full transactional rollback gives $g_{\text{inc}}^\top \delta = 0 \le 0$ (safe), while weight-only rollback gives $g_{\text{inc}}^\top \delta = +1 > 0$ (catastrophic silent preservation breach!). $\blacksquare$
- **Complete Developmental Economics:** Full $(\theta, m, v)$ rollback is mandatory for sound neural strategy search; sparse subspace journaling makes it cheap enough to pay for itself in GLM 5.4 (`3 × 95,751 ≈ 287K` floats dense, or `< 5K` floats sparse!).

---

## 11. Recursive Improvement of the Strategy-Construction Mechanism *(Priority 11)*

### Theorem `NEON09-11` & `NEON09-12` — Meta-Constructor Self-Improvement & The Operator-Admission / Grammar-Bloat Law

- **Explicit Definitions:** Let $\mathcal{C}_t = (\mathcal{G}_t, \mathcal{T}_t, \mathcal{H}_t, \mathcal{S}_t)$ be the strategy-construction mechanism at meta-cycle $t$ (grammar, telemetry schema, historical experience store, and transactional search policy). A meta-edit $\mathcal{C}_t \to \mathcal{C}_{t+1}$ (costing $F_{\text{meta}} + C_{\text{verif}}$) upgrades the constructor itself (e.g., admitting a macro-operator $\omega$, refining telemetry statistics, or indexing constraints).
- **Mathematical Statement:**
  1. *(`NEON09-11` — N&S Condition for Genuine Strategy-Constructor Recursive Improvement)* Evaluated by independently locked verifier $\mathcal{V}_{\text{lock}}$ on a held-out future task sequence $\tau_1, \dots, \tau_T$ under full transactional preservation and matched total resource budget, upgrading $\mathcal{C}_0 \to \mathcal{C}_1$ yields genuine Level-2/Level-4 recursive developmental improvement **if and only if**:
     $$\sum_{t=1}^{T} \Big[\big(C_{\text{disc}}(\mathcal{C}_0, \tau_t) + J(\mathcal{C}_0(\tau_t), \tau_t)\big) - \big(C_{\text{disc}}(\mathcal{C}_1, \tau_t) + J(\mathcal{C}_1(\tau_t), \tau_t) + c_{\text{txn},1}(\tau_t) + c_{\text{maint},1}(\tau_t)\big)\Big] \;>\; F_{\text{meta}} + C_{\text{verif}}.$$
  2. *(`NEON09-12` — Exact Operator-Admission Threshold & Grammar-Bloat Collapse Law)* Suppose adding a newly synthesized operator $\omega$ to grammar $\mathcal{G}_t$ matches a fraction $q_\omega \in [0, 1]$ of future tasks (saving $\Delta_{\text{match}}(\omega) > 0$ in search + execution cost per matching task), while increasing the search branching penalty by $\Delta_{\text{branch}}(\omega, |\mathcal{G}_t|) > 0$ on the remaining $(1 - q_\omega)$ non-matching tasks, with per-task maintenance $c_{\text{m}}(\omega)$ and amortized meta-cost $F_{\text{meta}}(\omega)/T$. Then admitting $\omega$ into $\mathcal{G}_t$ strictly improves expected developmental efficiency **if and only if** its future applicability frequency strictly exceeds the **Critical Admission Threshold**:
     $$q_\omega \;>\; q_{\text{crit}}(\omega) := \frac{\Delta_{\text{branch}}(\omega, |\mathcal{G}_t|) + c_{\text{m}}(\omega) + F_{\text{meta}}(\omega)/T}{\Delta_{\text{match}}(\omega) + \Delta_{\text{branch}}(\omega, |\mathcal{G}_t|)}.$$
     **Grammar-Bloat Collapse Corollary:** If an intelligence monotonically accumulates every historically useful operator whose future frequency decays ($q_{\omega_i} \to 0$) without **frequency-weighted pruning/eviction**, marginal meta-improvement inevitably turns strictly negative at finite index $i^*$ (where $q_{\omega_{i^*}} \le q_{\text{crit}}$), causing recursive search degradation rather than acceleration!
- **Constructive Proof & Verification (`verify_neon09.py`, `NEON09-11` & `09-12`):**
  1. Direct total-cost difference over $\tau_1, \dots, \tau_T$ charging all discovery, execution, transactional, maintenance, meta-construction, and verification costs.
  2. Expected net gain per task of adding $\omega$ is $q_\omega \Delta_{\text{match}} - (1 - q_\omega) \Delta_{\text{branch}} - c_{\text{m}} - F_{\text{meta}}/T = q_\omega(\Delta_{\text{match}} + \Delta_{\text{branch}}) - (\Delta_{\text{branch}} + c_{\text{m}} + F_{\text{meta}}/T) > 0 \iff q_\omega > q_{\text{crit}}$. Verified exact in `verify_neon09.py`: with $\Delta_{\text{match}} = 100, \Delta_{\text{branch}} = 20, c_{\text{m}} = 2, F_{\text{meta}}/T = 3$, $q_{\text{crit}} = 5/24$; $q = 1/2$ yields $+35 > 0$, $q = 1/10$ yields $-13 < 0$, and decaying frequencies $q_i = 2^{-i}$ turn strictly negative at $i^* = 3$ ($q_3 = 1/8 < 5/24$)! $\blacksquare$
- **Complete Developmental Economics (Answering the Central Question of `CIE-NEON09`):**  
  An intelligence discovers better methods of discovery **without spending more than the improvement is worth** if and only if it couples five mathematically essential mechanisms:
  1. **Zero-extra-probe passive telemetry** (`NEON09-05`) to collapse search from $\Omega(b^L)$ to $O(k \log k)$–$O(k^2)$ (`NEON09-06`);
  2. **Soundness-guarded algebraic rewrites** (`NEON09-02`) with **interference screening** (`NEON09-03`);
  3. **Sparse transactional state & optimizer-history rollback** (`NEON09-10`) preventing silent probe pollution;
  4. **Indexed, verified historical constraint reuse** (`NEON09-08`) contracting future search space; and
  5. **Threshold-gated operator admission & grammar pruning** ($q_\omega > q_{\text{crit}}$, `NEON09-12`) under **locked verification** (`NEON09-11`).
