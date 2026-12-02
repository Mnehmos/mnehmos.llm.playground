# CIE-GLM01: Context-Conditioned Computational Reorganization and Cumulative Linguistic Intelligence

**Assigned Researcher:** GLM 5.4  
**Research Program:** Computational Inductive Engineering (CIE)  
**Lineage:** `CIE-GLM01` (new persistent lineage; historical Agent L checkpoints unavailable in repository)  
**Branch:** `research/cie-glm01`  
**Environment:** Local CPU-only laptop workspace (12-core AMD64 Family 25 Model 117, 16.4 GB RAM, Python 3.13.1, PyTorch 2.15.0+cpu, NumPy 2.5.5)

---

## 1. Executive Summary & Qualification Scorecard

We constructed, trained, mechanistically diagnosed, intervened on, and independently verified a single persistent recurrent neural lineage (`CCCR-Net` / `CanonicalCCCRNet`, **95,751 stored FP32 parameters** total — strictly within the 100,000-parameter budget) investigating the central CIE-GLM01 hypothesis: **can a small recurrent network dynamically reorganize its computational pathways by context so that possessing knowledge translates into reliable native use, compositional reuse, and faster future acquisition?**

### Key Causal Findings

1. **Organization dominates parameter count on zero-shot conversational binding (Experiments A & B):** Monolithic recurrent networks — including a parameter-matched wider baseline (`B6_param_matched_wide`, **92,345 params**) — scored **`0.000`** complete free-running exact match on unseen identifiers even under identical $O(d_e)$-equivariant training. Under the exact same training, our smaller context-conditioned workspace architecture (`CCCR-Net`, **78,083 params**) jumped from **`0.047` (Phase 1)** to **`0.967` (`145/150`)** on sealed unseen identifiers (`1.000` on identity, preference, correction, and coreference; `0.833` on ownership), **`0.693`** zero-shot on unseen adversarial paraphrases, **`1.000` native causal utilization** (state patching), and collapsed to **`0.000` under context ablation** (`z`-ablation).
2. **Mechanistic bottleneck discovery & zero-parameter repair:** Phase 1 failed on unseen identifiers (`0.047` exact despite `0.400` on seen identifiers and `0.613` prefix). Direct internal gate/norm inspection exposed three exact mechanisms: (a) a **50× readout norm collapse** (`||syntax_out|| = 10.81` drowning `||V_max|| = 0.21`), (b) **permutation-symmetric empty-slot collapse** smearing all writes across all 8 workspace slots (`"your locket is locket."`), and (c) a **training-identifier memorization shortcut** (`"calligraphy"` $\to$ `"cycling"`). Fixing all three with **0 added parameters** (`norm_aligned_readout`, `asymmetric_slot_alloc`, and $O(d_e)$ orthogonal-equivariant training) produced the Phase 2 breakthrough while monolithic controls remained at `0.000`.
3. **Trained vs. Programmed vs. Hybrid paradigms on epistemic induction (Experiment C):** On unseen predicates and unseen operands (`11..30`), purely gradient-trained `CCCR-Net` (`C1`) learned epistemic abstention (`0.633` ambiguous, `0.900` unsupported) but failed completely on unseen-operand arithmetic (`0.000` known, `0.000` inferable). A rigid programmed template baseline (`C3`) achieved `0.925` on standard phrasing but collapsed to **`0.342`** on adversarial paraphrases. Our unified **`CanonicalCCCRNet` (`C2`, 95,751 total params)** acquired all 4 known primitives (`dax`, `fep`, `blick`, `tupa`) conversationally and achieved **`0.908` sealed standard (`1.000` known, `1.000` inferable, `0.933` unsupported, `0.700` ambiguous)**, **`0.858` on adversarial paraphrases**, and **`1.000` (100%) conversational retention** via an autonomous learned domain router.
4. **Compositional reuse & causal ablation (Experiment D):** Across 7 progressive compositional families on `sealed_qual`, `CanonicalCCCRNet` scored **`0.926` (`162/175`)** (`1.000` conditional, recurrence, revision, variable binding; `0.960` explanation; `0.800` nested; `0.720` self-composition). Causally ablating `dax` in persistent primitive memory dropped `dax`-based compositions **`0.714 → 0.000`** while leaving non-`dax` compositions untouched (`0.722 → 0.722`). Live revision (`dax: 2x+1 → 3x+1`) immediately shifted `wug(3)`'s computed value from **`15 → 31`** with zero weight updates. **Honest failure:** training `comp_twice` only on 1-digit operands (`1..6`) caused a genuine 2-digit length-generalization failure of the causal role tagger on `21..35` (`D-Reuse-2` OOD = `0.000`), and `wug`'s output label fell back to `"dax"` on the live-revision probe (`"a dax of 3 is 31."`).
5. **When developmental geometry facilitates vs. obstructs (Experiment E):** Researcher-designed hard block-orthogonal masks (`E3_designed_math`, `overlap = 0.000`) and mid-training mask activation (`E5_obs_triggered`) **obstructed** development (`0.073` and `0.027` sealed), confirming that passive orthogonality does not imply competence. Conversely, **SVD basis transfer from previously successful computation (`E4_extracted_geom`)** ranked #1 (`0.496` val, `0.267` sealed, `10×` faster emergence at step 200), followed by **soft network-discovered orthogonality (`E6_network_discovered`)** (`0.200` sealed, `overlap = 0.008`, positive gradient alignment throughout).
6. **Developmental knowledge transfer & the plasticity–stability catch (Experiment F):** Equipped with 4-category `DevelopmentalMemory`, `Canonical_DevKnowledge` reduced updates to reach 70%/80% accuracy on genuinely unfamiliar held-out task families from **`200 → 50` updates (`4×` faster than conventional, `2×` faster than best fixed)** on `F3_three_entity_pref` and from **`150 → 0` updates (`0.900` zero-shot)** on `F4_distractor_invariance`. However, the initial meta-selector chose a zero-replay strategy (`S2`), exposing severe forgetting (`prior_ret = 0.091 / 0.151`). A causal follow-up decoupling 35% replay from PCGrad (`S4_equivariant_replay`) restored prior retention to **`0.742` (F3) / `0.939` (F4)** while raising F3 sealed accuracy to **`0.783`** and keeping F4 at **`1.000`**.

### Qualification Scorecard (Section 13 Targets — Unmodified Benchmarks)

| Target | Criterion | Measured Sealed Result | Status |
| :--- | :--- | :--- | :--- |
| Complete free-running conversational responses | $\ge 80\%$ | **`96.7%`** (`145/150`, unseen identifiers, standard phrasing); **`69.3%`** (`104/150`, zero-shot unseen adversarial paraphrases) | **PASS (std) / PARTIAL (zero-shot adv)** |
| Exact execution of qualified elementary computations | $\ge 95\%$ | **`100.0%`** `math_known` (`30/30`), **`100.0%`** `math_infer` (`30/30`); `90.8%` overall including epistemic `ambig` (`70.0%`) & `unsup` (`93.3%`) | **PASS (elementary exec) / PARTIAL (ambig)** |
| Held-out compositions of qualified primitives | $\ge 90\%$ | **`92.6%`** (`162/175`) across all 7 families (`100%` cond/recur/revise/varbind, `96%` explain, `80%` nested, `72%` twice) | **PASS** |
| Retention after developmental interventions | $\ge 95\%$ | **`98.1%`** (Exp B polish), **`100.0%`** (Exp C/D math integration); **`93.9%` / `74.2%`** (Exp F replay-protected F4/F3; `15.1%`/`9.1%` without replay) | **PASS (Exp B, C/D) / PARTIAL (Exp F)** |
| Generalization to unfamiliar identifiers & paraphrases | Demonstrated | **`96.7%`** unseen IDs (Exp B), **`85.8%`** adversarial paraphrases + unseen predicates/operands (Exp C vs `34.2%` rigid template) | **PASS** |
| Verified improvement in subsequent acquisition efficiency | Demonstrated | `F3`: **`50`** vs `100` (best fixed) vs `200` (conv) updates; `F4`: **`0`** (`0.900` zero-shot) vs `150` (conv) vs `>250` (best fixed) | **PASS (acquisition efficiency)** |

---

## 2. Historical Lineage Recovery & Independent Verification

We cloned `Mnehmos/mnehmos.llm.playground` and audited `main` plus all 158 remote branches:

- **Agent L (`CIE-L11-49`, 96,448 params):** **Not present** on `main` or any remote branch of `mnehmos.llm.playground`. Per Section 2, we did not attempt to fabricate historical originals and established `CIE-GLM01` as a clearly identified new persistent lineage.
- **Constructed Neural Processor (`CIE-CPU01` / `BENCH24–BENCH27`):** Draft reports exist on `origin/research/cie-bench27-counterexample-theories` (`BENCH27_CHECKPOINT.md` reports frozen graph SHA-256 `8560a23a...`, 12,333 stored / 10,987 nonzero params; full ZIP archive external). We **independently executed** `research/cie_cpu01/repo_core.py` from `origin/research/cie-cpu01-native-processor` and verified the exact reported signature:
  `524 8126 29dde0cc135f897042c96baa25b699f78efc3d682fec71885659f22597a69387`.
- **`CIE-IM01` (trained, programmed, hybrid math):** Present on `origin/claude/awesome-archimedes-9foebw` (`research/im01/IM01_SYNTHESIS.md`, `IM-T.v3.pt`, `IM-H.v2.pt`). Its core lesson — that final-answer gradient learning shortcuts procedures while search+verification over a declared space succeeds — directly informed our Experiment C/D paradigm comparison.
- **`H01` hybrid smoke demo on `main`:** Independently verified via `python research/hybrid_math/h01_smoke.py` (`169/169` digit adder, `27/13` evaluation, `PASS`).

---

## 3. Canonical Architecture (`CCCR-Net` & `CanonicalCCCRNet`)

Our canonical recurrent architecture implements the Section 4 dynamical form:
$$h(t+1) = \mathrm{LN}\!\left(h(t) + g(t) \odot \sum_{r=1}^{R} \alpha_r(z(t))\, U_r \tanh\!\big(V_r [h(t); x(t); m_{\mathrm{read}}(t)]\big)\right)$$
$$z(t+1) = \mathrm{GRUCell}(h(t+1), z(t))$$

- **Open-vocabulary neural character encoder (`CharTokenEmbedding`, $d_e = 48$):** Structural words combine a learned embedding with character features; content identifiers (names, objects, colors, preferences, predicates — including completely unseen sealed identifiers) are mapped purely through a frozen orthogonal multiplicative character-position encoder (`mean pairwise cosine = 0.062` across sealed identifiers) and decoded via tied normalized cosine logits with zero identifier bias. Integers are tokenized digit-by-digit (`0`–`9`, `neg`).
- **Context-conditioned multi-subspace update ($d_h = 80$, $d_z = 24$, $R = 4$, rank $18$):** $z(t)$ dynamically weights 4 low-rank residual operators.
- **Content-addressable recurrent workspace ($M = 8$ slots, $d_k = 32$, $d_v = 48$; 752 workspace floats):** Context-gated read (`m_read`), write (`g_write`), correction overwrite (`g_overwrite` matching existing keys vs. asymmetric free-slot allocation), direct input vector copy (`g_copy`), and unit-sphere norm-aligned output blending (`g_mem_out`).
- **Unified Persistent Network (`CanonicalCCCRNet`, 95,751 stored parameters total):** Shares `CharTokenEmbedding` between `core` (`CCCRNet`, 78,083 params) and `math_sub` (`NeuralMathSubspace`, 17,538 learned recurrent perception params + 120-float declared affine hypothesis buffer + 16-slot persistent neural primitive memory `prim_mem`) plus an autonomous 130-parameter `domain_router` operating purely on raw token IDs (zero host parser, zero external solver, zero oracle labels).

---

## 4. Experiments A & B — Information Availability, Interference, Specialization, and Causal Intervention

### 4.1 Experiment A & B Phase 1 (Initial 6-Arm Baseline, 500 Updates)

Manifest `manifests/exp_ab_manifest.json` (`SHA-256: 5d3c4ba54dfdfdd9...`): strictly separated `train` (1,080), `dev_diag` (150), `val_select` (150, unseen `VAL_*` IDs), and `sealed_qual` (180, unseen `SEALED_*` IDs + adversarial paraphrases).

| Arm | Stored Params | `dev_diag` Exact (Seen IDs) | `sealed` Conv5 Exact | `sealed` Prefix | `sealed` Value | Info Probe (`h_enc`) | Contextual Binding | Causal Util (Patch) | `z`-Ablated Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_conventional` | 49,841 | 0.233 | 0.000 | 0.193 | 0.000 | 0.178 | 0.000 | 0.000 | n/a |
| `B2_random_spec` | 78,083 | 0.500 | 0.033 | 0.560 | 0.127 | 0.178 | 0.000 | 0.900 | 0.067 |
| `B3_fixed_prog` | 78,083 | 0.433 | 0.053 | 0.693 | 0.087 | 0.156 | 0.000 | 0.889 | 0.000 |
| `B4_learned_ccsr` | 78,083 | 0.400 | 0.040 | 0.567 | 0.067 | 0.133 | 0.000 | 0.625 | 0.000 |
| `B5_adaptive_dev` | 78,083 | 0.400 | 0.047 | 0.613 | 0.073 | 0.111 | 0.000 | 1.000 | 0.000 |
| `B6_param_matched_wide` | 92,345 | 0.150 | 0.000 | 0.220 | 0.000 | 0.133 | 0.000 | 0.000 | n/a |

- **Agent L Interference Probe on `B1_conventional` (`chk01_baseline_conventional.pt`):** Negative prefix-vs-value gradient cosines appeared during training (`-0.063`, `-0.088` on `B1`; `-0.678` on `B2`; `-0.434` on `B3`). Targeted value-only repair on `B1` degraded `val_select` prefix accuracy from `0.260 → 0.207` without recovering unseen values (`0.000`).
- **Phase 1 Adaptive Supervision (`B5_adaptive_dev`):** At step 100, `sharpen_context_routing` was preserved (`0.000 → 0.007`); at steps 200, 300, and 400, premature hard orthogonal masking and PCGrad were **rolled back** upon failing `val_select` retention/gain checks.

### 4.2 Mechanistic Diagnosis of the Phase 1 Bottleneck

Inspecting `chk02_canonical_ccsr.pt` gate and norm traces on `"User: I own a amber lantern. kael owns a teal lantern. User: What color is my lantern?"` exposed three exact defects:
1. **50× readout norm imbalance:** At `t=23 ("is")`, `g_mem_out = 0.97`, yet `||syntax_out|| = 10.81` vs `||V_max|| = 0.27`, allowing `0.03 * 10.81 = 0.324` to drown out `0.97 * 0.27 = 0.262`.
2. **Slot-allocation symmetry collapse:** Initial uniform usage `u = 0` made `free_attn = softmax(-6u) = 1/8` uniform across all 8 slots, smearing every write over every slot and turning memory into a 1-slot recency echo (`"your locket is locket."`, `"your lantern is lantern."`).
3. **Training-identifier memorization shortcut:** Only 8 training colors/preferences let `syntax_out` memorize training labels (`"calligraphy" → "cycling"`, `"ochre" → "orange"`).

### 4.3 Experiment B Phase 2 & 2c — Zero-Parameter Mechanistic Intervention Results

Applying our 3 zero-parameter fixes (`norm_aligned_readout`, `asymmetric_slot_alloc`, and $O(d_e)$ orthogonal-equivariant identifier rotation during training) across all arms — including monolithic controls under identical $O(d_e)$-equivariant training:

| Arm (Phase 2 / 2c) | Stored Params | `val_select` Exact (Unseen IDs) | `sealed_std` Exact (Unseen IDs) | `sealed_adv` Exact (Adversarial Para) | `sealed` Prefix | `sealed` Binding | Causal Util | `z`-Ablated Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P2_B1_conventional` | 49,841 | 0.000 | — | 0.000 | 0.173 | 0.000 | 1.000 | n/a |
| `P2_B6_wide_monolith` | 92,345 | 0.000 | — | 0.000 | 0.333 | 0.000 | 1.000 | n/a |
| `P2_B2_random_spec` | 78,083 | 0.784 | — | 0.533 | 0.820 | 0.600 | 0.892 | 0.000 |
| `P2_B4_learned_ccsr` (flat LR) | 78,083 | 0.744* (step 500) | — | 0.320 (step 600) | 0.573 | 0.650 | 0.840 | 0.000 |
| `P2c_learned_ccsr_polish` | 78,083 | 0.584 | **0.607** | 0.427 | 0.792 | 0.325 | 0.975 | 0.000 |
| `P2_B3_fixed_prog` (flat LR) | 78,083 | **0.936** | — | **0.753** | 0.920 | 0.700 | 1.000 | 0.000 |
| **`P2c_fixed_prog_polish` (`chk02b`)** | **78,083** | **0.896** | **0.967** (`145/150`) | **0.693** (`104/150`) | **1.000** (std) | **0.725** | **1.000** | **0.000** |

- **Negative results recorded transparently:** (1) In Phase 2, `P2_B5_adaptive_dev` stalled at `0.000` because our initial `PCGrad` omitted `.`/`<eos>` tokens and the supervisor accepted a `0.000 == 0.000` tie at step 100. (2) Even after fixing PCGrad to cover all tokens and requiring strict improvement (`Phase 2b`), PCGrad was rolled back on all 5 supervisor checks (`steps 300–700`), and immediate cosine decay starved the slot-alignment phase transition (`fixed_prog` dropped `0.936 → 0.608`). (3) Holding `lr = 4e-3` flat across the phase transition followed by `1e-3` polish (`Phase 2c`) achieved **`0.967` sealed_std** (`1.000` identity/preference/correction/coref, `0.833` ownership) with **`0.981` retention**. (4) On zero-shot adversarial paraphrases (`sealed_adv`), `chk02b` achieved `1.000` preference/coref, `0.833` ownership, `0.633` correction, and `0.000` on the unseen identity phrasing `"My name is X and Y has a ... Who am I?"`.

---

## 5. Experiment C — Learning New Computational Knowledge Through Conversation

Declared hypothesis class $\mathcal{H}$: affine integer relations $f(x) = a x + b$, $a \in \{-2,-1,1,2,3,4\}$, $b \in \{-4,\dots,5\}$ (60 hypotheses stored explicitly as a 120-float tensor buffer inside `NeuralMathSubspace`). Manifest `manifests/exp_c_manifest.json` (`SHA-256: 16dbbf1cdb55...`). Sealed splits use unseen predicates (`zorp, blix, kren, tov, quib, wug`) and unseen operands (`11..30`).

| Arm / Paradigm | Stored Params | Sealed Std Overall | `KNOWN` | `INFERABLE` | `AMBIGUOUS` | `UNSUPPORTED` | Sealed Adversarial Paraphrases | Prior Conv Retention |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_pure_trained` (pure gradient RNN) | 78,083 | 0.383 | 0.000 | 0.000 | 0.633 | 0.900 | 0.417 | n/a |
| `C3_programmed_template` (rigid parser) | 0 | 0.925 | 1.000 | 1.000 | 0.700 | 1.000 | **0.342** | n/a |
| **`C2_canonical_hybrid` (`chk03`)** | **95,751** | **0.908** | **1.000** | **1.000** | **0.700** | **0.933** | **0.858** | **1.000** (`100%`) |

- **Conversational acquisition of `KNOWN` primitives:** Rather than hardcoding rules, we fed conversational observation sequences with `persist_inferred=True`. `CanonicalCCCRNet` autonomously inferred and stored all 4 rules in its neural primitive memory: `dax=[2, 1]`, `fep=[3, -1]`, `blick=[1, 4]`, `tupa=[2, -3]`.
- **Why `AMBIGUOUS` scored `0.700` across both `C2` and `C3`:** Notice that even exact oracle verification (`C3`) got `0.700` on `math_ambig`! In 9/30 cases where $(x_0, y_0)$ was near the boundary of the finite box $[-2,4]\times[-4,5]$ (e.g., $x_0 = 8, y_0 = 29$), only ONE $(a, b) \in \mathcal{H}$ satisfied $a \cdot 8 + b = 29$ (`a=4, b=-3`), so the single observation was mathematically unique within the bounded box $\mathcal{H}$ rather than genuinely ambiguous. We left the benchmark untouched and report this exact boundary artifact transparently.
- **Autonomous domain routing:** On `sealed_std` and `sealed_para`, `domain_router` routed `1.000` (`100%`) of mathematical queries to `math_sub` and `0.827` of adversarial conversational queries to `core` with **`1.000` retention** (`0.693 → 0.693`) of all previously correct conversational responses.

---

## 6. Experiment D — Compositional Intellectual Development

Evaluated on `manifests/exp_d_manifest.json` (`SHA-256: 9e8b16c4a8d8...`, 175 sealed compositional problems using unseen derived predicate names and unseen operands) via `chk04_canonical_compositional.pt` (95,751 total stored params):

| Compositional Family | `val_select` (`n=15` each) | `sealed_qual` (`n=25` each) |
| :--- | ---: | ---: |
| `comp_cond` (conditional parity `if even ... else ...`) | 1.000 | **1.000** |
| `comp_recur` (bounded recurrence `apply p k times`) | 1.000 | **1.000** |
| `comp_revise` (revise `p` then compose twice) | 0.933 | **1.000** |
| `comp_varbind` (`let k be p1(x); p2(k)`) | 1.000 | **1.000** |
| `comp_explain` (mathematical explanation of rule) | 0.933 | **0.960** |
| `comp_nested` (binary nested `p1 then p2`) | 0.600 | **0.800** |
| `comp_twice` (self-composition `applying p twice`) | 1.000 | **0.720** |
| **Overall (7 families)** | **0.924** (`97/105`) | **0.926** (`162/175`) |

### Causal Reuse vs. Memorization & Relearning Proofs

1. **D-Reuse-1 (Selective Causal Primitive Ablation):** Erasing ONLY the `dax` slot in `prim_mem` caused `dax`-dependent compositions to drop **`0.714 → 0.000`**, while non-`dax` compositions (`fep`, `blick`, `tupa`) remained **`0.722 → 0.722`** (zero collateral damage). This proves causally that compositions retrieve and execute the stored primitive rather than memorizing expanded formulas.
2. **D-Reuse-2 (Acquisition With vs. Without Prior Primitive — Honest Failure Report):** A fresh `CCCR-Net` trained from scratch on 20 numeric `(x, wug(x))` pairs (`x=1..20`, 200 updates) memorized in-distribution (`0.800` ID) but failed completely OOD (`0.000` on `x=21..35`). Testing `CanonicalCCCRNet` with prior `dax` on `x=21..35` ALSO failed (`0.000`, outputting `unsupported`) because `comp_twice` training only exposed 1-digit operands (`1..6`), so the causal RNN `role_head` did not tag the second digit of 2-digit operands (`21..35`) as `query_x_end`. This same 1-digit-to-2-digit boundary explains why `comp_twice` (`0.720`) and `comp_nested` (`0.800`) missed 2-digit items (`10..12`) in `d_sealed`.
3. **D-Reuse-3 (Live Knowledge Revision Propagation):** Querying `"A wug is the result of applying dax twice. What is a wug of 3?"` initially produced `"a dax of 3 is 15."`. Feeding `"A dax of 2 is 7. A dax of 4 is 13. What is a dax of 5?"` (`persist_inferred=True`) updated `dax` in persistent memory to `[3.0, 1.0]`, and re-querying `wug(3)` immediately produced `"a dax of 3 is 31."` with zero weight retraining — exact numerical propagation (`15 → 31`), while exposing a residual label-tag fallback (`"dax"` instead of `"wug"`).

---

## 7. Experiment E — Developmental Geometry & Causal Subspace Verification

All 6 geometric conditions trained from fresh `learned_ccsr` seeds (78,083 params, 400 updates, $O(d_e)$-equivariant training) and tested with causal top-25%-variance vs. bottom-25%-control subspace ablation on `sealed_adv`:

| Condition | Mechanism | `val_select` Exact | `sealed_adv` Exact | Eff. Rank | Mode Overlap | Top-25% Ablated | Bot-25% Control Ablated | Causal Specificity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_unrestricted` | Unconstrained | 0.408 | 0.173 | 1.6 | 0.037 | 0.000 | 0.100 | `+0.100` |
| `E2_random_geom` | Frozen random orthogonal basis | 0.248 | 0.193 | 2.4 | 0.042 | 0.000 | 0.050 | `+0.050` |
| `E3_designed_math` | Hard block-orthogonal mode masks | 0.128 | **0.073** | 1.9 | **0.000** | 0.000 | 0.000 | `+0.000` |
| **`E4_extracted_geom` (`chk05`)** | **SVD basis from `chk02b`** | **0.496** | **0.267** | 1.8 | 0.040 | 0.000 | 0.067 | `+0.067` |
| `E5_obs_triggered` | Hard masks triggered @ step 200 | 0.232 | **0.027** | 1.5 | 0.014 | 0.000 | 0.000 | `+0.000` |
| **`E6_network_discovered`** | **Soft orthogonality (`0.30`)** | 0.272 | **0.200** | **2.5** | **0.008** | 0.000 | 0.050 | `+0.050` |

**Mechanistic takeaway:** Hard coordinate-block orthogonality (`E3`, `E5`) achieves near-zero passive overlap (`0.000`–`0.014`) yet **severely obstructs** development (`0.073` / `0.027`) by cutting cross-mode transport pathways. In contrast, transferring the empirical SVD basis from a previously successful network (`E4`) accelerates early emergence **10×** at step 200 (`0.224` vs `0.024`) and wins overall, while soft self-discovered orthogonality (`E6`) achieves both low overlap (`0.008`), highest effective rank (`2.5`), and consistently positive gradient cosine (`+0.454` to `+0.669`).

---

## 8. Experiment F — 4-Category Developmental Knowledge & Meta-Developmental Transfer

We persisted all four required categories in `results/developmental_memory.json` (1. Computational, 2. Structural, 3. Empirical Developmental Ledger calibrated on unfamiliar tasks `F1_double_correction` and `F2_gift_transfer`, 4. Ridge-calibrated Meta-Developmental Strategy Selector), then evaluated on **two strictly held-out unfamiliar task families** (`F3_three_entity_pref`, `F4_distractor_invariance`; manifest `manifests/exp_f_manifest.json`, `SHA-256: 85423fc9980b...`) under a **matched 250-update total budget**:

| Held-Out Unfamiliar Task | Arm (78,083 params each) | Zero-Shot Val | Updates to 70% | Updates to 80% | Sealed Exact | Prior Conv Retention |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `F3_three_entity_pref` | `Fresh_Conventional` (`S0`) | 0.000 | 200 | 200 | 0.617 | n/a |
| `F3_three_entity_pref` | `Fresh_Best_Fixed` (`S2`) | 0.000 | 100 | 100 | 0.683 | n/a |
| `F3_three_entity_pref` | `Canonical_DevKnowledge` (meta $\to$ `S2`, no replay) | **0.320** | **50** | **50** | 0.733 | **0.091** (forgetting!) |
| `F3_three_entity_pref` | `Canonical_DevKnowledge` + Replay (`S4`, no PCGrad) | **0.320** | **50** | **50** | **0.783** | **0.742** |
| `F4_distractor_invariance` | `Fresh_Conventional` (`S0`) | 0.000 | 150 | 150 | 1.000 | n/a |
| `F4_distractor_invariance` | `Fresh_Best_Fixed` (`S2`) | 0.000 | >250 | >250 | 0.183 | n/a |
| `F4_distractor_invariance` | `Canonical_DevKnowledge` (meta $\to$ `S2`, no replay) | **0.900** | **0** | **0** | **1.000** | **0.151** (forgetting!) |
| `F4_distractor_invariance` | `Canonical_DevKnowledge` + Replay (`S4`, `chk06`) | **0.900** | **0** | **0** | **1.000** | **0.939** |

**Honest conclusion on meta-developmental judgment:** Retained computational and structural knowledge produced large, verified acquisition-efficiency gains (**`4×` fewer updates on F3, `0` updates / `90%` zero-shot on F4**). However, the ridge meta-selector over the 2-task calibration ledger over-penalized `S3` because `S3` bundled replay with PCGrad (which slowed `F2`), causing it to pick zero-replay `S2` and triggering forgetting (`0.091 / 0.151`). Decoupling replay from PCGrad (`S4`) immediately recovered retention to `0.742 / 0.939` while further raising F3 sealed accuracy to `0.783`. Like `BENCH27`, autonomous meta-strategy selection requires richer multi-objective calibration (explicit retention constraints) to reliably beat a well-chosen replay-protected fixed policy.

---

## 9. Resource Accounting & Reproducibility Manifest

### Model & Memory Footprint (Exact Accounting, FP32)

| Model / Checkpoint | Stored Params | Trainable | Frozen | Nonzero | Param Bytes | Buffers (Elems / Bytes) | Persistent Mem Elems | Recurrent Workspace (Floats / Bytes) | Optimizer Bytes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chk01_baseline_conventional.pt` | 49,841 | 44,705 | 5,136 | 49,793 | 199,364 | 2,754 / 22,032 | 0 | 80 / 320 | 357,640 |
| `chk02b_canonical_ccsr.pt` | 78,083 | 72,947 | 5,136 | 78,035 | 312,332 | 9,570 / 49,296 | 0 | 752 / 3,008 | 582,876 |
| `chk04_canonical_compositional.pt` | **95,751** | **90,615** | 5,136 | **95,703** | **383,004** | 10,517 / 53,128 | **936** | **1,654 / 6,616** | 0 (eval) |

- **Peak traced Python memory:** `< 2 MB` (PyTorch tensor peak well under 250 MB RSS on 16.4 GB laptop).
- **Wall-clock training times (CPU):** `chk02b` (650 updates): `220.9 s`; `chk03/chk04` math perception + router (550 updates): `29.9 s`.
- **Full accounting of failed / diagnostic trials:** All Phase 1, Phase 2, Phase 2b, and Experiment E/F failed branches, supervisor rollbacks, and diagnostic updates are preserved in `results/*.json`.

### Checkpoint Lineage & SHA-256 Verification (`verify_all.py` = `PASS`)

| Checkpoint | Lineage Step | Parent | Stored Params | Bytes | SHA-256 |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `chk01_baseline_conventional.pt` | 1 | `None` | 49,841 | 641,230 | `a099f1df577b1bce53c43d8eaf11d225bfb71f320d7e59915dac281bc8a6db8a` |
| `chk02_canonical_ccsr.pt` | 2 | `chk01_baseline_conventional.pt` | 78,083 | 995,412 | `f6d4c6e7ba7c4dc8e948b913467689429f2811d64e54ec38585c8c781a0bdde5` |
| `chk02b_canonical_ccsr.pt` | 2.5 | `chk02_canonical_ccsr.pt` | 78,083 | 992,455 | `97feca9bc813e1f5a55adcb3a1e41204a215399e4c81e0a997957b8d24f07723` |
| `chk03_canonical_math.pt` | 3 | `chk02b_canonical_ccsr.pt` | 95,751 | 470,049 | `5f1c565058ddb1d2cc4ba7de69fcee0134b12243d421adf921bd677d56712afd` |
| `chk04_canonical_compositional.pt` | 4 | `chk03_canonical_math.pt` | 95,751 | 470,863 | `57a57f4cc71450f13023a84af158f519803214e43399bf10aa3ca6367485a67c` |
| `chk05_best_geometry.pt` | 5 | `chk02b_canonical_ccsr.pt` | 78,083 | 994,713 | `57e5033aafdb867274dc53aed58b6e70b352219ea5f2057555eb93c3a390ae41` |
| `chk06_canonical_dev_transfer.pt` | 6 | `chk02b_canonical_ccsr.pt` | 78,083 | 388,713 | `014929238e65eb1a091776bee15a8dafa0dcf6e8270cbb1be8070f1f47f28f66` |

### Reproduction Command

```sh
python research/cie_glm01/verify_all.py
```

---

## 10. Open Limitations & Next Steps

1. **Closing the trained-vs-programmed phase-discovery gap:** `P2c_fixed_prog_polish` (`0.967` sealed_std) outperformed purely end-to-end `P2c_learned_ccsr_polish` (`0.607` sealed_std) at 650 updates. Discovering phase specialization purely from $z(t)$ without token-cue scaffolding at equal sample efficiency remains open.
2. **Multi-digit length generalization in neural role tagging:** Training `comp_twice` with variable digit lengths (1–3 digits) and digit-span boundary pooling is required so `D-Reuse-2` generalizes cleanly to 2- and 3-digit operands.
3. **Retention-constrained meta-developmental policies:** Experiment F showed that unconstrained acquisition-speed optimization selects zero-replay strategies that forget prior tasks; explicit retention-floor constraints should be built into the meta-developmental policy objective.
4. **Beyond declared hypothesis banks:** `NeuralMathSubspace` uses an explicit 60-hypothesis affine tensor bank; expanding to autonomous hypothesis-space expansion (e.g., quadratic/piecewise discovery without pre-enumerated parameter boxes) remains an open frontier.
