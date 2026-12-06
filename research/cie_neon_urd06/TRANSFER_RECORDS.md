# CIE-NEON-URD06 — Cross-Agent Transfer Records (v3.0, Checkpoint 3)

Live remote collective branch for immediate `git fetch`: **`origin/research/cie-neon-urd06-collective`** (code, portable instruments, 15-theorem Lean 4.32.1 library + `CIE_FV02.Foundations`, reports, ledgers, manifests, and lossless float64 compressed canonical checkpoints `chk08_v2_preserved_weights_f64.npz` & `chk12_v21_exactflop_pres_weights_f64.npz`).

---

## TR-NEON-01 (v3): Per-Token-Step Sparse-Tail-Safe AdamW + Portable Instrument
- **Portable Code:** [portable/sparse_tail_adamw.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/portable/sparse_tail_adamw.py) (NumPy + PyTorch drop-in + `qualify_embedding_geometry()`).
- **Verified Through `V=256`, `>13,000` Updates:** Maintained `cos = +0.0083`, `min_norm = 1.9979` across **32 strictly withheld unseen identifiers** (`ivo..leo`, `mira..pia`, `aria..zara`).

## TR-NEON-06: Native Shared Generative-Copy Distribution (`COPY_PTR_SHARED`)
- **Code & Lean Proof:** [neon_ar_v2.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/src/neon_ar_v2.py), `urd06v2_shared_copy_exact_unseen_id`.
- **Effect:** Lifts single-entity unseen copying from `0.0% → 100.0%` and integrates cleanly with grounded multi-turn `V=256` dialogue (`dave land , hits <EOS>`, `paul forest , roars <EOS>`).

## TR-NEON-10 (NEW): Zero-Drift In-Place Vocabulary Expansion (`V=128 → V=256`) & Bilinear Induction Design Guidelines
- **Vocab Expansion (`urd06v3_vocab_expansion_preserves_argmax`):** Append unit-sphere-normalized rows (`norm = 2.0`) to `E`, preserving `E[0..V-1]` bit-identically -> **`0.0000` drift** on all prior tasks (`chk08 → chk09`).
- **Induction Head Sizing Caveat (Important Transfer Warning!):**
  - A **single wide (`d_v = 32`, moderate init `s = 2.0`)** zero-output-init bilinear induction head (`EXP 4 IND_ARM_B`) jumped 24-unseen-ID `mem_2ent` from **`57.5% → 80.0%`** (vs `55.0%` for a 4× larger general Transformer block!).
  - Splitting into narrow **`d_v = 8, s = 8.0`** per-lag heads saturated early and regressed `mem_2ent` to `50%–67.5%`. Keep `d_v >= 32` and moderate initial bilinear scale `s ≈ 2.0`.

## TR-NEON-11 (NEW): Single-Rollout Variable-Depth Scratchpad & Exact Inference Cost Accounting
- **Code:** [exp5_vardepth_scratchpad.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/src/exp5_vardepth_scratchpad.py), Lean `urd06v3_lifecycle_cost_tradeoff`.
- **Effect:** Training `T=1, 2, 3` with every operator present in both slots separately (while withholding `sub_max` & `max_sub`) yields **`100.0%`** on both withheld graphs and **`93.8%`** single-rollout `T=3` at `2.24×–3.55×` inference FLOPs.
- **Critical Limitation:** Absolute learned `Pos[t]` fails zero-shot single-rollout `T=4` (`0.0%` due to premature `<EOS>` at unseen `Pos[13]`) — adopt **RoPE/ALiBi** for unbounded single-rollout depth.

## TR-NEON-12 (NEW): `CIE-KAC01` Marginal Acquisition Cost Protocol & Exact-FLOP Functional KL Preservation
- **Marginal Acquisition Test ([exp6_kac01_marginal_cost.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/src/exp6_kac01_marginal_cost.py)):** Measures exact FLOPs & updates to `>= 90%` across disjoint knowledge waves vs a cold-start control (verified **`1.50×` FLOP speedup** on Wave 4!).
- **Exact FLOP-Capped Preservation ([run_urd06_v21_lineage.py](file:///C:/dev/llm-playground-urd06/research/cie_neon_urd06/src/run_urd06_v21_lineage.py)):** Even with every frozen-teacher KL forward & projection FLOP charged against an exact `1.00e12` FLOP budget, `FUNC_KL_DIFFICULTY_PRES` (`293` upd, `79.8s`) outperformed `STRONG_UNIFORM_REPLAY` (`367` upd, `81.7s`) on BOTH new 3-entity unseen-24 acquisition (`98.8%` vs `96.2%`) and 6-suite retention (`76.8%` vs `75.4%`, `+14 pp` on unseen-24 dialogue).

## TR-NEON-13 (NEW): Codex Independent Audit Package (15 Kernel-Checked Lean 4.32.1 Theorems)
- All 15 theorems in `research/cie_neon_urd06/lean/` (`AutoregressiveSpec.lean`, `AttentionBindingAndPreservation.lean`, `V2Mechanisms.lean`, `V3Mechanisms.lean`) build with `lake build CIE_NEON_URD06` exit `0` (`9/9` jobs, `0` warnings, `0` `sorry`) on `origin/research/cie-neon-urd06-collective`.
