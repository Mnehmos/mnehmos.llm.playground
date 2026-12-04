"""M0 Verification Suite: Initialization, Exact Native ALU, Causality, Gradients, Rollback & Step-0 Checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from cie_neon_uni01.src.vocab import UnifiedVocab
from cie_neon_uni01.src.model import NEONUNI01Model, UNI01Config, ConventionalLM, NativeNeuralALU
from cie_neon_uni01.src.optimizer import PreservingAdamW, SplitTransactionManager, save_checkpoint, load_checkpoint
from cie_neon_uni01.src.curriculum import build_curriculum, make_batch
from cie_neon_uni01.src.losses_and_eval import (
    compute_unified_loss_and_grads,
    compute_conv_lm_loss_and_grads,
    evaluate_free_running,
    inspect_geometry_and_routing,
)


def verify_native_alu() -> dict:
    """Exhaustively verify all 10 compiled NativeNeuralALU primitives on exact integer grids."""
    errors = {}
    # ADD, SUB, SCALE2_ADD, MUL, CMP_GT, CMP_EQ over a, b in [0..31]
    grid = [(a, b) for a in range(32) for b in range(32)]
    regs = np.zeros((len(grid), 4), dtype=np.float64)
    for i, (a, b) in enumerate(grid):
        regs[i, 0] = a
        regs[i, 1] = b
    out, _ = NativeNeuralALU.forward(regs)
    a_arr = regs[:, 0]
    b_arr = regs[:, 1]
    errors["ADD"] = float(np.max(np.abs(out[:, 0] - (a_arr + b_arr))))
    errors["SUB"] = float(np.max(np.abs(out[:, 1] - (a_arr - b_arr))))
    errors["SCALE2_ADD"] = float(np.max(np.abs(out[:, 2] - (2 * a_arr + b_arr))))
    errors["MUL"] = float(np.max(np.abs(out[:, 3] - (a_arr * b_arr))))
    errors["CMP_GT"] = float(np.max(np.abs(out[:, 4] - (a_arr > b_arr).astype(np.float64))))
    errors["CMP_EQ"] = float(np.max(np.abs(out[:, 5] - (a_arr == b_arr).astype(np.float64))))

    # BOOL_AND, BOOL_NAND over {0,1}^2
    bgrid = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=np.float64)
    bout, _ = NativeNeuralALU.forward(bgrid)
    errors["BOOL_AND"] = float(np.max(np.abs(bout[:, 6] - np.array([0, 0, 0, 1]))))
    errors["BOOL_NAND"] = float(np.max(np.abs(bout[:, 7] - np.array([1, 1, 1, 0]))))

    # SELECT over a, b in [0..64] (step 4), cond in {0, 1}
    srows = [[a, b, 0, c] for c in (0, 1) for a in range(0, 65, 4) for b in range(0, 65, 4)]
    sarr = np.array(srows, dtype=np.float64)
    sout, _ = NativeNeuralALU.forward(sarr)
    expected_sel = np.where(sarr[:, 3] == 1, sarr[:, 0], sarr[:, 1])
    errors["SELECT"] = float(np.max(np.abs(sout[:, 8] - expected_sel)))

    # MOD16 over a in [0..63]
    marr = np.zeros((64, 4), dtype=np.float64)
    marr[:, 0] = np.arange(64, dtype=np.float64)
    mout, _ = NativeNeuralALU.forward(marr)
    errors["MOD16"] = float(np.max(np.abs(mout[:, 9] - (marr[:, 0] % 16))))

    max_err = max(errors.values())
    assert max_err == 0.0, f"NativeNeuralALU non-exact error: {errors}"
    return {"exact_all_10_ops": True, "max_abs_error": max_err, "per_op_error": errors}


def verify_causality(model: NEONUNI01Model) -> dict:
    """Verify strict causal masking: perturbing future tokens causes exact 0.0 shift on past logits."""
    rng = np.random.default_rng(42)
    x1 = rng.integers(1, 100, size=(2, 12), dtype=np.int64)
    x2 = x1.copy()
    x2[:, 6:] = rng.integers(100, 200, size=(2, 6), dtype=np.int64)
    out1 = model.forward(x1, meter_kind="verification")
    out2 = model.forward(x2, meter_kind="verification")
    past_diff = float(np.max(np.abs(out1["logits"][:, :6, :] - out2["logits"][:, :6, :])))
    future_diff = float(np.max(np.abs(out1["logits"][:, 6:, :] - out2["logits"][:, 6:, :])))
    assert past_diff == 0.0, f"Causality violated: past_diff={past_diff}"
    assert future_diff > 1e-4, f"Future tokens had no effect: future_diff={future_diff}"
    return {"strictly_causal": True, "past_max_diff": past_diff, "future_max_diff": round(future_diff, 6)}


def verify_gradients_uni01(model: NEONUNI01Model, vocab: UnifiedVocab) -> dict:
    """Central finite-difference gradient check across ALL 47 tensors (including multi-turn BPTT)."""
    curr = build_curriculum()
    # Pick a mixed mini-batch exercising LM, ANLU types, concept contrast, ALU grounding, AND multi-turn workspace BPTT!
    sample_ex = [
        curr["train"][0],   # Stage A def (concept_id)
        curr["train"][2],   # Stage A def (concept_id)
        [e for e in curr["train"] if e.family == "math_add"][0],        # Stage C ALU
        [e for e in curr["train"] if e.family == "multiturn_bind"][0],  # Stage F multi-turn WS BPTT
    ]
    batch = make_batch(sample_ex, vocab)
    _, grads = compute_unified_loss_and_grads(model, batch)

    eps = 1e-6
    rng = np.random.default_rng(777)
    per_tensor = {}
    max_rel = 0.0
    max_abs = 0.0
    checked_entries = 0

    for name in sorted(model.params.keys()):
        arr = model.params[name]
        g_ana = grads[name]
        # Skip U_rel/V_rel only if unused by loss (check them too — both ana & num should be 0.0!)
        flat_size = arr.size
        idxs = list(range(flat_size)) if flat_size <= 4 else list(rng.choice(flat_size, size=3, replace=False))
        t_max_rel = 0.0
        for flat_i in idxs:
            multi_i = np.unravel_index(int(flat_i), arr.shape)
            orig = float(arr[multi_i])
            arr[multi_i] = orig + eps
            lp, _ = compute_unified_loss_and_grads(model, batch)
            arr[multi_i] = orig - eps
            lm, _ = compute_unified_loss_and_grads(model, batch)
            arr[multi_i] = orig

            g_num = (lp["total_loss"] - lm["total_loss"]) / (2.0 * eps)
            g_a = float(g_ana[multi_i])
            abs_e = abs(g_a - g_num)
            denom = max(1e-8, abs(g_a) + abs(g_num))
            rel_e = abs_e / denom
            if abs_e < 1e-9:
                rel_e = 0.0
            t_max_rel = max(t_max_rel, rel_e)
            max_rel = max(max_rel, rel_e)
            max_abs = max(max_abs, abs_e)
            checked_entries += 1
        per_tensor[name] = round(t_max_rel, 10)

    assert max_rel < 1e-5, f"Gradient check failed: max_rel={max_rel}, worst={sorted(per_tensor.items(), key=lambda x: -x[1])[:5]}"
    return {
        "n_tensors_checked": len(per_tensor),
        "n_scalar_entries_checked": checked_entries,
        "max_rel_error": max_rel,
        "max_abs_error": max_abs,
        "passed_1e_6": max_rel < 1e-6,
        "worst_5": sorted(per_tensor.items(), key=lambda kv: -kv[1])[:5],
    }


def verify_gradients_conv_lm(conv: ConventionalLM, vocab: UnifiedVocab) -> dict:
    curr = build_curriculum()
    batch = make_batch(curr["train"][:4], vocab)
    _, grads = compute_conv_lm_loss_and_grads(conv, batch)
    eps = 1e-6
    rng = np.random.default_rng(778)
    max_rel = 0.0
    for name in sorted(conv.params.keys()):
        arr = conv.params[name]
        g_ana = grads[name]
        idxs = list(range(arr.size)) if arr.size <= 2 else list(rng.choice(arr.size, size=2, replace=False))
        for fi in idxs:
            mi = np.unravel_index(int(fi), arr.shape)
            orig = float(arr[mi])
            arr[mi] = orig + eps
            lp, _ = compute_conv_lm_loss_and_grads(conv, batch)
            arr[mi] = orig - eps
            lm, _ = compute_conv_lm_loss_and_grads(conv, batch)
            arr[mi] = orig
            g_num = (lp["total_loss"] - lm["total_loss"]) / (2.0 * eps)
            g_a = float(g_ana[mi])
            abs_e = abs(g_a - g_num)
            rel_e = 0.0 if abs_e < 1e-9 else abs_e / max(1e-8, abs(g_a) + abs(g_num))
            max_rel = max(max_rel, rel_e)
    assert max_rel < 1e-6, f"ConventionalLM gradient check failed: {max_rel}"
    return {"max_rel_error": max_rel, "passed_1e_6": max_rel < 1e-6}


def verify_asymmetric_reclamation_and_vocab_expansion(vocab: UnifiedVocab) -> dict:
    """Verify CIE-FV02 asymmetric zero-output slot reactivation & function-preserving vocab expansion."""
    m = NEONUNI01Model(UNI01Config(seed=999))
    curr = build_curriculum()
    batch = make_batch(curr["train"][:4], vocab)
    # First zero out pathway 3 to establish clean baseline, then asymmetrically reactivate it
    m.params["W_out"][3] = 0.0
    out0 = m.forward(batch["x"], meter_kind="verification")["logits"].copy()
    m.reclaim_pathway_asymmetric(3, np.random.default_rng(123))
    out1 = m.forward(batch["x"], meter_kind="verification")["logits"].copy()
    step0_pert = float(np.max(np.abs(out1 - out0)))
    _, grads = compute_unified_loss_and_grads(m, batch)
    grad_wout_3 = float(np.linalg.norm(grads["W_out"][3]))
    assert step0_pert == 0.0, f"Asymmetric reclamation caused step-0 pert {step0_pert}"
    assert grad_wout_3 > 1e-6, f"Asymmetric reclamation deadlocked grad {grad_wout_3}"

    # Function-preserving vocab expansion
    v2 = UnifiedVocab()
    m2 = NEONUNI01Model(UNI01Config(seed=999))
    logits_before = m2.forward(batch["x"], meter_kind="verification")["logits"].copy()
    new_id = m2.expand_vocab_preserving(v2, "glim")
    logits_after = m2.forward(batch["x"], meter_kind="verification")["logits"].copy()
    existing_logit_diff = float(np.max(np.abs(logits_after[:, :, :256] - logits_before)))
    assert existing_logit_diff == 0.0, f"Vocab expansion perturbed existing logits: {existing_logit_diff}"
    return {
        "asymmetric_step0_pert": step0_pert,
        "asymmetric_new_grad_norm": round(grad_wout_3, 6),
        "vocab_expansion_new_id": new_id,
        "vocab_expansion_existing_logit_diff": existing_logit_diff,
    }


def verify_split_transaction_and_checkpoint(model: NEONUNI01Model, vocab: UnifiedVocab, ckpt_path: Path) -> dict:
    """Verify exact 9-component Split-Transaction rollback vs weight-only rollback & disk checkpoint."""
    curr = build_curriculum()
    batch_inc = make_batch(curr["train"][:6], vocab)
    batch_probe = make_batch(curr["stage_g_train"][:6], vocab)

    # Save verified step-0 checkpoint BEFORE touching weights
    opt0 = PreservingAdamW(model.params, lr=4e-3, weight_decay=0.05)
    rng0 = np.random.default_rng(20261203)
    sha0 = save_checkpoint(ckpt_path, model, opt0, rng0, vocab, curriculum_cursor=0, k_dev=[], metadata={"milestone": "M0_step0"})

    # Reload into a fresh model and verify bit-identity
    m_re = NEONUNI01Model(UNI01Config(seed=1))  # deliberately different seed!
    opt_re = PreservingAdamW(m_re.params)
    rng_re = np.random.default_rng(1)
    load_checkpoint(ckpt_path, m_re, opt_re, rng_re)
    reload_diff = max(float(np.max(np.abs(model.params[k] - m_re.params[k]))) for k in model.params)
    assert reload_diff == 0.0, f"Checkpoint reload diff {reload_diff}"

    # Split-Transaction Rollback audit (TXN_FULL vs TXN_WEIGHT_ONLY) on cloned models
    m_ref = NEONUNI01Model(UNI01Config(seed=20261203))
    opt_ref = PreservingAdamW(m_ref.params, lr=4e-3, weight_decay=0.05)
    rng_ref = np.random.default_rng(20261203)

    m_full = NEONUNI01Model(UNI01Config(seed=20261203))
    opt_full = PreservingAdamW(m_full.params, lr=4e-3, weight_decay=0.05)
    rng_full = np.random.default_rng(20261203)
    txn = SplitTransactionManager()

    m_wonly = NEONUNI01Model(UNI01Config(seed=20261203))
    opt_wonly = PreservingAdamW(m_wonly.params, lr=4e-3, weight_decay=0.05)

    # Warm up 2 identical steps so m, v are nonzero
    for _ in range(2):
        _, g = compute_unified_loss_and_grads(m_ref, batch_inc)
        opt_ref.step(m_ref.params, g)
        _, g = compute_unified_loss_and_grads(m_full, batch_inc)
        opt_full.step(m_full.params, g)
        _, g = compute_unified_loss_and_grads(m_wonly, batch_inc)
        opt_wonly.step(m_wonly.params, g)

    # Begin transaction on m_full and snapshot weights-only on m_wonly
    txn.begin(m_full, opt_full, rng_full, curriculum_cursor=2)
    wonly_snap = m_wonly.copy_params()

    # Run aggressive aborted 3-step probe (lr=0.05) on m_full and m_wonly
    opt_full.lr = 0.05
    opt_wonly.lr = 0.05
    for _ in range(3):
        _, gf = compute_unified_loss_and_grads(m_full, batch_probe)
        opt_full.step(m_full.params, gf)
        _, gw = compute_unified_loss_and_grads(m_wonly, batch_probe)
        opt_wonly.step(m_wonly.params, gw)

    # Roll back TXN_FULL (all 8 execution components, keeping K_dev) vs TXN_WEIGHT_ONLY (theta only)
    cur_restored, _ = txn.rollback(m_full, opt_full, rng_full, reason="step0_rollback_audit")
    m_wonly.load_params(wonly_snap)
    opt_wonly.lr = 4e-3

    # Run 3 clean continuation steps on all three
    for _ in range(3):
        _, gr = compute_unified_loss_and_grads(m_ref, batch_inc)
        opt_ref.step(m_ref.params, gr)
        _, gf = compute_unified_loss_and_grads(m_full, batch_inc)
        opt_full.step(m_full.params, gf)
        _, gw = compute_unified_loss_and_grads(m_wonly, batch_inc)
        opt_wonly.step(m_wonly.params, gw)

    diff_full = max(float(np.max(np.abs(m_ref.params[k] - m_full.params[k]))) for k in m_ref.params)
    diff_wonly = max(float(np.max(np.abs(m_ref.params[k] - m_wonly.params[k]))) for k in m_ref.params)
    assert diff_full == 0.0, f"TXN_FULL rollback not exact: {diff_full}"
    assert diff_wonly > 1e-4, f"Expected weight-only rollback pollution, got {diff_wonly}"
    assert len(txn.k_dev) == 1 and txn.k_dev[0]["status"] == "ROLLED_BACK"

    return {
        "chk00_sha256": sha0,
        "disk_reload_max_diff": reload_diff,
        "txn_full_continuation_max_diff": diff_full,
        "txn_weight_only_pollution_diff": round(diff_wonly, 6),
        "k_dev_retained_certs": len(txn.k_dev),
        "cursor_restored": cur_restored,
    }


def main() -> None:
    vocab = UnifiedVocab()
    model = NEONUNI01Model(UNI01Config(seed=20261203))
    conv = ConventionalLM(seed=20261203)

    p_uni = model.count_parameters()
    p_conv = conv.count_parameters()
    print(f"[M0] NEON-UNI01 v0 trainable params: {p_uni['total_trainable']:,} ({p_uni['n_tensors']} tensors)")
    print(f"[M0] ConventionalLM control params:  {p_conv['total_trainable']:,}")

    alu_res = verify_native_alu()
    print(f"[M0] NativeNeuralALU 10-op exactness: PASSED (max_err={alu_res['max_abs_error']})")

    caus_res = verify_causality(model)
    print(f"[M0] Causal masking invariance:       PASSED (past_diff={caus_res['past_max_diff']})")

    grad_uni = verify_gradients_uni01(model, vocab)
    print(f"[M0] UNI01 analytical gradients:      PASSED ({grad_uni['n_tensors_checked']} tensors, max_rel={grad_uni['max_rel_error']:.3e})")

    grad_conv = verify_gradients_conv_lm(conv, vocab)
    print(f"[M0] ConvLM analytical gradients:     PASSED (max_rel={grad_conv['max_rel_error']:.3e})")

    dev_res = verify_asymmetric_reclamation_and_vocab_expansion(vocab)
    print(f"[M0] Asymmetric reclaim & vocab exp:  PASSED (pert={dev_res['asymmetric_step0_pert']}, grad={dev_res['asymmetric_new_grad_norm']})")

    ckpt_path = ROOT / "checkpoints" / "chk00_step0"
    txn_res = verify_split_transaction_and_checkpoint(model, vocab, ckpt_path)
    print(f"[M0] Checkpoint & TXN_FULL rollback:  PASSED (full_diff={txn_res['txn_full_continuation_max_diff']}, wonly_drift={txn_res['txn_weight_only_pollution_diff']})")

    # Step-0 free-running generation sample & geometry baseline
    curr = build_curriculum()
    gen0 = evaluate_free_running(model, curr["G0"][:4] + curr["G1"][:4], vocab)
    geom0 = inspect_geometry_and_routing(model, curr["train"], vocab)
    print(f"[M0] Step-0 free-running sample: '{gen0['samples'][0]['prompt']}' -> '{gen0['samples'][0]['generated']}' (eos={gen0['samples'][0]['eos']})")

    report = {
        "milestone": "M0",
        "params_uni01": p_uni,
        "params_conv_lm": p_conv,
        "native_alu_verification": alu_res,
        "causality_verification": caus_res,
        "gradient_verification_uni01": grad_uni,
        "gradient_verification_conv_lm": grad_conv,
        "developmental_transforms": dev_res,
        "checkpoint_and_rollback": txn_res,
        "step0_free_running": gen0,
        "step0_geometry": geom0,
        "step0_flops": model.meter.to_dict(),
    }
    out_path = ROOT / "results" / "m0_step0_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[M0] Saved verification report to {out_path}")


if __name__ == "__main__":
    main()
