# CIE-NEON-UNI01 — Active Developmental Supervision Log

**Canonical Lineage:** `chk00_step0` → `chk14r_step350` (fresh initialization, seed `20261203`, `99,429` trainable `float64` params).  
**Supervision Cadence:** Direct principal-scientist inspection every **25 optimizer updates** (14 boundaries + 1 rolled-back Stage-G regression boundary + 1 matched forgetting control). All raw boundary JSON logs are preserved in `logs/boundary_*.json`.

---

## Summary Trajectory Across All 25-Update Boundaries

| Boundary | Step | Mode / Intervention | Total Loss | `G0` | `B` (Poly) | `G1` (Math) | `G3` (Comp) | `G7` (Stage G) | `ALU G1` | `ALU G8` | `CI_ALU` (Shift/Exact) | `CI_WS` (Flip/Exact) | `CI_TR` (Open→`Wtr=0`) | Cumul. GFLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 0 | Verified init (`chk00_step0`) | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | — | — | — | 13.7 |
| B1 | 25 | Standard A–F (`lr=0.008, wd=0.05`) | 2.047 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.031 | 0.083 | 0.20 / 0.40 | 0.00 / 0.00 | 0.000→0.000 | 40.7 |
| B2 | 50 | `w_alu=0.50, w_concept=0.20, wd=0.08` | 0.880 | 0.050 | 0.083 | 0.031 | 0.000 | 0.000 | 0.000 | 0.000 | 0.20 / 0.00 | 0.00 / 0.00 | 0.029→0.000 | 64.4 |
| B3 | 75 | `w_alu=1.0, w_concept=0.35, wd=0.10` | 0.801 | 0.600 | 0.250 | 0.062 | 0.000 | 0.000 | 0.062 | 0.000 | 0.20 / 0.20 | 0.00 / 0.00 | 0.057→0.029 | 87.9 |
| B4 | 100 | `w_alu=1.2, wd=0.12` (caught ALU osc.) | 1.606 | 0.650 | **0.333** | 0.125 | 0.042 | 0.000 | 0.062 | 0.083 | 0.20 / 0.00 | 0.00 / 0.00 | 0.086→0.086 | 111.4 |
| B5 | 125 | **Interv 1:** ALU grounded at `t_ans=L-3`, `lr=0.004` | 0.512 | 0.850 | 0.167 | 0.031 | 0.042 | 0.000 | 0.094 | 0.083 | 0.00 / 0.00 | 0.00 / 0.00 | 0.000→0.000 | 134.9 |
| B6 | 150 | **Interv 2:** Direct ALU access edit (`W_alu_out ×2.5, b_alu=0.5`) + `3.5×` ans weight | 0.978 | 0.950 | 0.250 | 0.062 | 0.000 | 0.000 | 0.062 | 0.083 | 0.00 / 0.00 | **1.00** / 0.00 | 0.029→0.029 | 158.0 |
| B7 | 175 | **Interv 3:** Direct 5D phase-torus edit `E[num,59:64]` + `/4.0` reg scale | 1.472 | 0.850 | 0.250 | 0.031 | 0.000 | 0.000 | 0.188 | 0.083 | 0.20 / 0.40 | 1.00 / 0.00 | 0.000→0.000 | 181.2 |
| B8 | 200 | `bs=48, lr=0.004` (**Phase transition!**) | 0.813 | **1.000** | 0.083 | 0.188 | 0.000 | 0.000 | 0.188 | 0.000 | **0.80 / 0.60** | **1.00 / 0.50** | 0.057→0.029 | 213.6 |
| B9 | 225 | `lr=0.0035, B:5, w_concept=0.40` | 0.818 | 0.900 | 0.083 | 0.156 | 0.000 | 0.000 | 0.312 | **0.583** | **1.00 / 0.80** | **1.00 / 0.50** | 0.029→0.029 | 247.1 |
| B10 | 250 | `lr=0.0025, w_alu=1.4` (`7+5=12` exact!) | 0.594 | **1.000** | 0.083 | 0.250 | 0.000 | 0.000 | 0.094 | 0.083 | **1.00 / 0.60** | 1.00 / 0.00 | **0.143→0.029** | 279.8 |
| B11 | 275 | `lr=0.0020` (`dax(4)=11` exact!) | 0.548 | **1.000** | 0.083 | 0.125 | 0.042 | 0.000 | 0.281 | 0.083 | **1.00** / 0.20 | 1.00 / 0.00 | **0.057→0.000** | 312.2 |
| B12 | 300 | `lr=0.0015` (Canonical A–F base `chk12_step300`) | 0.457 | **1.000** | 0.083 | 0.344 | 0.042 | 0.000 | 0.625 | 0.417 | **1.00 / 1.00** | **1.00** / 0.25 | **0.229→0.000** | 344.7 |
| *B13* | *325* | *REJECTED: 1-constraint zero-replay `eps_max=0.35` (curvature escape!)* | *0.987* | *0.250* | *0.083* | *0.000* | *0.000* | *0.062* | *0.062* | *0.333* | *1.00 / 0.20* | *1.00 / 0.00* | *0.000→0.000* | *379.3* |
| *Ctrl* | *325* | *`CTRL-UNCONSTR-ADAMW` (forgetting control)* | *1.359* | ***0.000*** | *0.000* | ***0.000*** | *0.000* | *0.125* | *0.031* | *0.000* | *0.00 / 0.00* | *0.00 / 0.00* | *0.000→0.000* | *353.1* |
| **B13R** | **325** | **ROLLBACK to Step 300 → 2-constraint `PreservingAdamW` (`eps_max=0.08`) + selective replay** | 0.854 | **1.000** | 0.167 | **0.406** | 0.000 | 0.125 | 0.625 | 0.500 | **1.00 / 0.80** | **1.00** / 0.25 | **0.200→0.000** | 395.6 |
| **B14R** | **350** | **Canonical Checkpoint 1 `chk14r_step350`: 2-constraint `PreservingAdamW` Stage G** | **0.336** | **1.000** | 0.167 | **0.438** | **0.083** | **0.188** *(1/16 collapse!)* | **0.656** | **0.583** | **1.00 / 0.60** | **1.00** / 0.25 | **0.229→0.000** | **446.1** |
| **Q16** | **350** | **v0 → v0.1 exact modular insertion (`chk15_v01_insert_step350`, +4,434 params, `0.0` pert)** | — | **1.000** | 0.167 | **0.438** | 0.083 | 0.188 | 0.656 | 0.583 | 1.00 / 0.60 | 1.00 / 0.25 | 0.229→0.000 | 446.1 |
| *B15* | *375* | *Joint v01_preserve (`eps_max=0.14`): caught bilinear scale starvation (`G8 ALU=0.750`, `G7_dist=8/16`)* | 0.675 | 1.000 | 0.167 | 0.156 | 0.042 | 0.188 (`8/16`) | 0.281 | 0.750 | 1.00 / 0.80 | 1.00 / 0.50 | 0.057→0.000 | 482.5 |
| B16b | 375 | Frozen-trunk warmup + number-key mask + anti-shadowing copy (`s_r=[24.0, 11.0]` exact!) | 0.650 | **1.000** | 0.167 | **0.438** | 0.083 | 0.188 (`8/16`) | 0.656 | 0.583 | 1.00 / 0.60 | 1.00 / 0.25 | 0.229→0.000 | 476.3 |
| B17b | 400 | Frozen-trunk warmup (`G1=0.469`, diagnosed premature sigmoid gate lockout `g_blend=0.000`) | 0.755 | **1.000** | 0.083 | **0.469** | 0.083 | 0.188 (`8/16`) | 0.656 | 0.583 | 1.00 / 0.60 | 1.00 / 0.25 | **0.257→0.000** | 506.6 |
| B18 | 425 | Partial reopen (`blick(5,3)=11` exact; diagnosed residual negative `W_blend` + Adam momentum) | 0.474 | **1.000** | 0.083 | **0.469** | 0.042 | 0.188 (`8/16`) | 0.625 | 0.500 | 1.00 / 0.60 | 1.00 / 0.25 | 0.229→0.000 | 536.9 |
| B19 | 450 | **Clean gate reopen + 3-constraint `v01_preserve`: `CI_GENUS=1.00` (3/3!), `G4` `r_out` 12.3→19.6** | 0.716 | 0.950 | 0.083 | 0.156 | 0.000 | 0.125 (`7/16`) | 0.531 | 0.417 | 1.00 / 0.60 | 1.00 / 0.00 | 0.086→0.000 | 586.8 |
| B20 | 475 | 3-constraint `v01_preserve` (`lr=0.0025`, `G7_dist=11/16`, `G5 ALU=1.00`) | 0.781 | **1.000** | 0.083 | 0.281 | 0.000 | 0.125 (`11/16`) | 0.594 | 0.333 | 1.00 / 0.80 | 1.00 / 0.00 | 0.143→0.000 | 636.9 |
| **B21** | **500** | **Canonical Checkpoint 2 `chk21_v01_step500`: `G1_alu=0.875`, `G8_alu=0.833`, `CI_ALU=1.00/1.00`** | 1.008 | 0.900 | 0.083 | 0.281 | **0.083** | **0.188** (`10/16`) | **0.875** | **0.833** | **1.00 / 1.00** | **1.00** / 0.25 | **0.143→0.000** | **697.8** |

---

## Key Active-Supervision Diagnoses & Interventions

1. **Boundary 1 (Step 25):** Rapid emergence of causal syntax and `<EOS>` termination (7/8 iconic prompts); ANLU `type_acc = 85.97%`; `CI_ALU` already nonzero (`shift=0.20`). Diagnosed high same-POS cross-sense cosine (`+0.46`) and under-pinned ALU registers → raised `w_concept=0.20, w_alu=0.50, wd=0.08`.
2. **Boundary 2 (Step 50):** First exact free-running syllogism (`yes . a square has four right angles because it is a rectangle .`, `CI_GENUS=0.33`); Native ALU computed `r_out=12.47` on `7 + 5`. Raised `w_alu=1.0, w_concept=0.35, B:4, C:5`.
3. **Boundary 3 (Step 75):** Native ALU read English number words (`seven, five` → `regs=[7.10, 5.35], r_out=12.46`), digits (`7, 5` → `r_out=12.32`), and **multi-turn workspace state** (`Turn 1: let x be 7` → `Turn 2: regs[0]=7.18` without seeing `7` in Turn 2!). `G0` leapt `0.05 -> 0.60`, held-out same-POS polysemy `B` rose `0.083 -> 0.250`.
4. **Boundary 4 (Step 100):** Held-out same-POS polysemy hit `0.333` (`poly_bank_river -> 'edge of river water .'`, `poly_bank_money -> 'place money .'`). Caught `alu_loss` oscillation (`0.25 -> 0.94`) at `lr=0.008` and diagnosed temporal misalignment (ALU only grounded at `<A>`, 4 tokens before answer token) → **Intervention 1:** aligned ALU grounding to both `<A>` and `t_ans = L - 3`, decayed `lr=0.004`.
5. **Boundary 5 (Step 125):** `alu_loss` crashed `0.94 -> 0.106`; `dax(4)` ALU hit `r_out=10.94` (true `11.0`, `op=SCALE2_ADD(0.99)`). Internal norm inspection exposed a **20× norm-drowning bottleneck** (`||h1||=7.14`, `||rte||=2.11` vs `||alu||=0.37, g_alu=0.18`) caused by 6-to-1 boilerplate echo token weighting → **Intervention 2:** CIE direct accessibility edit (`W_alu_out *= 2.5, b_alu_gate = 0.5`) + `3.5×` answer-token LM weight.
6. **Boundary 6 (Step 150):** **`CI_WS(flip=1.00)`** achieved (100% workspace causal control); `G0 = 0.950`; `ANLU type_acc = 97.96%`. Rediscovered CIE Phase VIII `S3` live: random Gaussian number embeddings prevented crisp integer register reading and `G4` extrapolation → **Intervention 3:** CIE direct 5D numerical phase-torus alignment on `E[num, 59:64]` + ALU torus bridge `W_alu_out[10:15, 59:64]` (preserving lexical dims `0..58`) + `/4.0` register MSE scaling.
7. **Boundaries 7–12 (Steps 175 → 300):** Sharp phase transition at Step 200 (`G0=1.000`, `CI_ALU=0.80/0.60`, `CI_WS=1.00/0.50`), culminating at **Step 300 (`chk12_step300`)** with **`G0=1.000`, `G1=0.344`, `ALU_G1=0.625`, `CI_ALU=1.00/1.00` (5/5 exact counterfactual new sums!), `CI_WS=1.00`, `CI_TR(0.229 -> 0.000)`**, and exact free-running generation of all three Section 8 iconic targets (`7 plus 5 is 12 .`, `dax of 4 is 11 .`, `yes . a square has four right angles because it is a rectangle .`).
8. **Boundary 13 Rollback & Recovery (`B13` → `B13R` → `B14R`, Steps 300 → 350):** Zero-replay 1-constraint `PreservingAdamW` (`eps_max=0.35`) outperformed unconstrained AdamW (`G0: 0.250 vs 0.000`, `CI_ALU: 1.00 vs 0.00`) but still suffered finite-step curvature escape (`G0: 1.000 -> 0.250`). **Rolled back cleanly to `chk12_step300`**, upgraded to **2-constraint `PreservingAdamW` (`[g_lang_inc, g_math_inc]`, `eps_max=0.08`, anchor-centered WD, deadband barrier) + selective replay**, achieving **`G0=1.000`, `G1=0.438`, `G3=0.083`, `G7=0.188` (3× chance), `ALU_G1=0.656`, `ALU_G8=0.583`, `ANLU type_acc=99.32%`** at Step 350 (`chk14r_step350`).
