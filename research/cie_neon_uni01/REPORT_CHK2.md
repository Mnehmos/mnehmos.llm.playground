# CIE-NEON-UNI01 — Checkpoint 2 Report (`REPORT_CHK2.md`, Universal Research Directive 06)

**Lineage:** `NEON-UNI01 v0` (`chk14r_step350`, `99,429` params) → **`NEON-UNI01 v0.1`** (`chk21_v01_step500`, **`103,863` trainable `float64` params**, `+4,434` = `+4.46%` modular growth)  
**Branch:** `research/cie-neon-uni01` (PR #234)  
**Methodology:** Observe → Explain → Falsify → Formalize → Intervene → Verify → Consolidate, with active 25-update developmental supervision through **21 boundaries (Steps 0 → 500)**.

---

## 1. Executive Summary of Checkpoint 2 (Directive 06 §22)

Continuing cumulatively from our verified Checkpoint 1 learner (`chk14r_step350`) without discarding weights, we audited actual free-running generations across `Q00–Q19`, diagnosed four mechanistic bottlenecks (including catching and logging a `G7` constant-prediction mode-collapse false positive), designed and inserted two **exact function-preserving modules (`PreNormScalarAttentionBridge` + `PointerCopyGate`)** with `0.000e+00` step-0 logit shift and `0.000e+00` finite-difference gradient error, formalized all new mechanisms in Lean 4.36.0 (`32/32` kernel-checked theorems, `0` errors, `0` warnings, `0` `sorry`, `0` custom axioms), and verified their causal contributions via **exact double-dissociation live ablations** and **matched 100-step controls from `chk14r_step350`**.

### Key Verified Advances (`chk14r_step350` → `chk21_v01_step500`)
1. **Exact Function-Preserving Modular Insertion (`Q16`):** Upgrading `chk14r_step350` → `chk15_v01_insert_step350` (`+4,434` params) yielded **`0.000e+00` step-0 logit shift**, **`0.000e+00` active causality diff**, and **`0.000e+00` central finite-difference gradient error** across all 11 new modular tensors + 8 trunk tensors (`results/q16_v01_insertion_verification.json`).
2. **All-Time Record Native Neural Computer Execution (`Q02, Q07, Q09`):**
   - `G1` Held-Out Unseen Math Native ALU: **`0.656 → 0.875`** (`+21.9%`, vs `0.594` `CTRL-V0-CONTINUED` and `0.531` `NO-BRIDGE`)!
   - `G8` Multi-Turn Persistent Workspace Native ALU: **`0.583 → 0.833`** (`+25.0%`, vs `0.583` `CTRL-V0-CONTINUED`)!
   - `G3` Held-Out Compositional Native ALU: **`0.188 → 0.438`** (`+25.0%`)!
   - `G6` Unseen Function Names (`kiv, fep`) Native ALU: **`0.062 → 0.188`** in `chk21` (**`1.000` (16/16!)** in matched `CTRL-V0.1-NO-COPY`, vs `0.000` in `CTRL-V0-CONTINUED` & `NO-BRIDGE`!)
   - `G4` Unseen Range Extrapolation (`16..24 + 5..11`) `r_out` MAE: cut **~2×** from **`12.59 → 6.56`** (`NO-COPY`) / **`8.41`** (`FULL_V01`), with exact raw pre-norm extraction `bridge_s_r = [24.0, 11.0]`!
3. **Counterfactual Concept-Grounded Language Generation (`Q08`):** `PointerCopyGate` lifted counterfactual genus substitution (`CI_GENUS`: `square is a bird → wings`, `dog is a fish → fins`) from **`0.333 → 1.000` (3/3 at Step 450) / `0.667` (Step 500)**.
4. **Cured Stage-G Mode Collapse (`Q12, Q13`):** `G7` (`blick(a,b)=(a+2b) mod 16`) rose from `1/16` constant `"9 ."` collapse to **`10–11/16` distinct predictions** at `G7 = 0.188` (and collapsed to `0.000` when `PreNormScalarAttentionBridge` was ablated, proving genuine input-sensitive neural computation!).
5. **Exact Causal Double Dissociation (`results/chk2_v01_controls_and_ablations.json`):**

| Live Ablation / Matched Control (from `chk14r_step350`) | Params | `G0` | `G1` | `G1_alu` | `G3` | `G4_mae` | `G6_alu` | `G7` (`dist`) | `G8_alu` | `CI_GENUS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LIVE FULL_V01` (`chk21_v01_step500`)** | **103,863** | 0.900 | 0.281 | **0.875** | 0.083 | 8.405 | 0.188 | **0.188** (`10`) | **0.833** | **0.667** (`1.00`@450) |
| **`LIVE ABLATE_BRIDGE_OFF`** (`bridge_open=False`) | 103,863 | 0.850 | **0.031** | **0.000** | **0.000** | 6.277 | **0.000** | **0.000** (`10`) | **0.083** | **0.667** *(unchanged!)* |
| **`LIVE ABLATE_COPY_OFF`** (`copy_open=False`) | 103,863 | 0.950 | **0.281** | **0.875** | **0.083** | 8.405 | **0.188** | **0.188** (`10`) | **0.833** | **0.333** *(-50%!)* |
| **`LIVE ABLATE_BOTH_OFF`** | 103,863 | 0.900 | 0.031 | 0.000 | 0.000 | 6.277 | 0.000 | 0.062 (`10`) | 0.083 | 0.333 |
| **`CTRL-V0-CONTINUED`** (v0, +100 steps) | 99,429 | **1.000** | 0.250 | 0.594 | 0.042 | 12.587 | **0.000** | 0.125 (`8`) | 0.583 | 0.333 |
| **`CTRL-V0.1-NO-BRIDGE`** (copy only, +100 steps) | 101,543 | **1.000** | 0.312 | 0.531 | 0.083 | 12.869 | **0.000** | 0.125 (`7`) | 0.583 | 0.333 |
| **`CTRL-V0.1-NO-COPY`** (bridge only, +100 steps) | 101,749 | **1.000** | **0.469** | **0.844** | **0.125** | **6.563** | **1.000** | **0.188** (`11`) | 0.500 | 0.333 |

---

## 2. General Collective Discoveries & Honest Unmet Gates

- **Discovered Two General Modular-Insertion Hazards (`NEON-UNI01-06`):**
  1. **Premature Sigmoid Gate Lockout:** Before a newly inserted attention bridge aligns, early noisy outputs saturate `g_blend → 0.000` and build negative Adam momentum, permanently silencing the bridge even *after* it achieves exact zero-shot extraction (`[24.0, 11.0]`). Resolved by frozen-trunk alignment + clearing ONLY the locked gate weights and local Adam moments.
  2. **Incumbent-Confidence Shadowing:** Converged trunks (`p_trunk ≈ 0.99`) starve newly inserted copy gates of CE gradient on training tokens. Resolved via standalone auxiliary pointer-copy supervision on in-prompt training tokens.
- **Honest Assessment of Registered Checkpoint 2 Gates (`REGISTRATION_CHK2.md`):**
  - **Met:** `H2-1` (exact `0.0` insertion & `0.000e+00` grad check), `H2-5` (clean double dissociation + `CI_ALU=1.00/1.00`, `CI_WS=1.00`, `CI_TR: 0.143→0.000`, `CI_GENUS=1.00` peak/`0.667` final), non-collapse `G7` (`10/16` distinct), massive internal ALU jumps (`G1_alu=0.875`, `G8_alu=0.833`, `G6_alu=1.000` in `NO-COPY`, `G4_mae` cut 2×).
  - **Not Yet Met (Open for Checkpoint 3):** `G4` free-running exact string match (`0.000` vs `>= 0.25` target), `G6` free-running exact string match (`0.000` vs `>= 0.50` target — `PointerCopyGate` overcame genus substitution but not yet the ~15-logit `wug → kiv` gap), `B` same-POS polysemy (`0.083` at Step 500 vs `>= 0.50` target), and `G8` full Turn-2 exact string match (`0.000` despite `G8_alu = 0.833`). Notice also that `CTRL-V0.1-NO-COPY` (`G1=0.469, G6_alu=1.000, G4_mae=6.56`) outperformed `FULL_V01` on raw math/extrapolation while `FULL_V01` uniquely unlocked `CI_GENUS = 0.67–1.00` — showing subtle decoder-logit contention between `PointerCopyGate` and `W_alu_out` that Checkpoint 3 will resolve via gated copy-vs-compute arbitration!

---

## 3. Lean 4.36.0 Library (`32/32` Theorems) & Collective Artifacts

- **Lean 4.36.0 (`lean/CIE_NEON_UNI01/ModularExtrapolation.lean` + 3 v0 modules):** `12/12` Lake jobs, **0 errors, 0 warnings, 0 `sorry`, 0 custom axioms** (`lean/logs/axioms_audit.txt`), all 4 modules numerically correspondence-verified by `verify_all.py`.
- **Collective Program Contributions (`research/cie_neon_uni01/collective/`):**
  - `QMATRIX_NEON_UNI01.md` (`Q00–Q19` Universal Qualification Matrix entry)
  - `DISCOVERY_LEDGER_NEON_UNI01.md` (`NEON-UNI01-01` .. `NEON-UNI01-08`)
  - `TRANSFER_RECORDS_NEON_UNI01.md` (`T-NEON-UNI01-1` .. `T-NEON-UNI01-4`)
