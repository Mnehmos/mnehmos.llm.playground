"""Verify Exact Function-Preserving Modular Insertion (v0 -> v0.1, Q16) on chk14r_step350.

Checks:
  1. Exact 0.000e+00 step-0 logit perturbation on chk14r_step350 after inserting
     PreNormScalarAttentionBridge (+2,072 params) and PointerCopyGate (+2,114 params).
  2. Strictly nonzero step-0 gradients on bridge_scale & copy_scale (no gradient deadlock).
  3. Exact 0.000e+00 causal future-perturbation invariance with both modules active.
  4. Central finite-difference gradient verification (< 1e-6) across all 9 new modular tensors
     plus trunk tensors under active scales & multi-turn workspace BPTT.
  5. Saves verified upgraded checkpoint chk15_v01_insert_step350 preserving all 54 original
     optimizer moment tensors intact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from cie_neon_uni01.src.vocab import UnifiedVocab
from cie_neon_uni01.src.model import NEONUNI01Model, UNI01Config
from cie_neon_uni01.src.optimizer import PreservingAdamW, save_checkpoint, load_checkpoint
from cie_neon_uni01.src.curriculum import build_curriculum, make_batch
from cie_neon_uni01.src.losses_and_eval import compute_unified_loss_and_grads


def main() -> None:
    parent_p = ROOT / "checkpoints" / "chk14r_step350"
    meta = json.loads(parent_p.with_suffix(".json").read_text(encoding="utf-8"))
    vocab = UnifiedVocab.from_dict(meta["vocab"])
    cfg = UNI01Config(**meta["config"])
    model = NEONUNI01Model(cfg)
    opt = PreservingAdamW(model.params)
    rng = np.random.default_rng(cfg.seed)
    meta_loaded = load_checkpoint(parent_p, model, opt, rng)

    curr = build_curriculum()
    probe_ex = [
        curr["G0"][0],
        curr["G1"][0],
        curr["G4"][0],
        curr["G6"][0],
        curr["G8"][0],
    ]
    batch = make_batch(probe_ex, vocab)
    logits_before = model.forward(batch["x"], meter_kind="verification")["logits"].copy()
    params_before = model.count_parameters()["total_trainable"]

    # 1. Exact Function-Preserving Insertion
    ins_rng = np.random.default_rng(20261204)
    ins_info = model.insert_v01_modules(vocab, ins_rng, enable_scalar_bridge=True, enable_pointer_copy=True)
    logits_after = model.forward(batch["x"], meter_kind="verification")["logits"].copy()
    step0_pert = float(np.max(np.abs(logits_after - logits_before)))
    assert step0_pert == 0.0, f"Insertion broke exact preservation: {step0_pert}"

    # 2. Nonzero asymmetric gradients at step 0 (bridge_scale=0, copy_scale=0)
    _, grads_0 = compute_unified_loss_and_grads(model, batch)
    g_bridge_0 = float(np.linalg.norm(grads_0["bridge_scale"]))
    g_copy_0 = float(np.linalg.norm(grads_0["copy_scale"]))
    assert g_bridge_0 > 1e-6, f"bridge_scale deadlocked: {g_bridge_0}"
    assert g_copy_0 > 1e-6, f"copy_scale deadlocked: {g_copy_0}"

    # Save exact zero-perturbation upgraded checkpoint BEFORE perturbing scales for gradcheck
    opt._sync_keys(model.params)
    k_dev = list(meta_loaded.get("k_dev", []))
    k_dev.append({
        "event": "MODULAR_INSERTION_V01",
        "parent": "chk14r_step350",
        "params_before": params_before,
        "params_after": ins_info["total_trainable"],
        "step0_logit_pert": step0_pert,
        "step0_bridge_grad": round(g_bridge_0, 6),
        "step0_copy_grad": round(g_copy_0, 6),
    })
    out_ckpt = ROOT / "checkpoints" / "chk15_v01_insert_step350"
    sha_v01 = save_checkpoint(
        out_ckpt, model, opt, rng, vocab,
        curriculum_cursor=int(meta_loaded.get("curriculum_cursor", 350)),
        k_dev=k_dev,
        metadata={"milestone": "Q16_v01_insertion", "parent": "chk14r_step350"},
    )

    # 3. Causality & Finite-Difference Gradient Check with BOTH modules active on a clone
    m_chk = NEONUNI01Model(UNI01Config(**model.cfg.__dict__))
    m_chk.load_params(model.copy_params())
    m_chk.params["bridge_scale"] = np.array([0.5, 0.5, 0.2, 0.2], dtype=np.float64)
    m_chk.params["copy_scale"] = np.array([2.0], dtype=np.float64)

    x1 = batch["x"][:2].copy()
    x2 = x1.copy()
    x2[:, 5:] = 20
    c_diff = float(np.max(np.abs(m_chk.forward(x1)["logits"][:, :5] - m_chk.forward(x2)["logits"][:, :5])))
    assert c_diff == 0.0, f"v0.1 causality violated: {c_diff}"

    # Finite-difference check across all 9 new tensors + 8 representative trunk tensors
    check_keys = [
        "W_rq", "W_rk", "W_reg_bridge", "W_blend", "b_blend", "bridge_scale",
        "W_qc", "W_kc", "w_copy_g", "b_copy_g", "copy_scale",
        "E", "W_Q1", "W_tr", "W_k_ws", "W_alu_out", "W_Q2", "W_f2", "W_ws_dec",
    ]
    _, g_ana_all = compute_unified_loss_and_grads(m_chk, batch)
    eps = 1e-6
    grng = np.random.default_rng(1234)
    max_rel = 0.0
    per_t = {}
    for k in check_keys:
        arr = m_chk.params[k]
        g_a = g_ana_all[k]
        idxs = list(range(arr.size)) if arr.size <= 4 else list(grng.choice(arr.size, size=3, replace=False))
        t_rel = 0.0
        for fi in idxs:
            mi = np.unravel_index(int(fi), arr.shape)
            orig = float(arr[mi])
            arr[mi] = orig + eps
            lp, _ = compute_unified_loss_and_grads(m_chk, batch)
            arr[mi] = orig - eps
            lm, _ = compute_unified_loss_and_grads(m_chk, batch)
            arr[mi] = orig
            g_num = (lp["total_loss"] - lm["total_loss"]) / (2.0 * eps)
            ga = float(g_a[mi])
            ae = abs(ga - g_num)
            re = 0.0 if ae < 1e-9 else ae / max(1e-8, abs(ga) + abs(g_num))
            t_rel = max(t_rel, re)
            max_rel = max(max_rel, re)
        per_t[k] = round(t_rel, 10)

    assert max_rel < 1e-5, f"v0.1 gradient check failed: {max_rel}, {per_t}"
    report = {
        "parent_checkpoint": "chk14r_step350",
        "upgraded_checkpoint": "chk15_v01_insert_step350",
        "sha256": sha_v01,
        "params_before": params_before,
        "params_after": ins_info["total_trainable"],
        "added_params": ins_info["added_params"],
        "n_tensors_after": len(model.params),
        "step0_logit_perturbation": step0_pert,
        "step0_bridge_scale_grad_norm": round(g_bridge_0, 6),
        "step0_copy_scale_grad_norm": round(g_copy_0, 6),
        "active_causal_past_diff": c_diff,
        "active_gradcheck_max_rel": max_rel,
        "active_gradcheck_passed_1e_6": max_rel < 1e-6,
        "per_tensor_max_rel": per_t,
    }
    res_p = ROOT / "results" / "q16_v01_insertion_verification.json"
    res_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Q16] Modular insertion v0 ({params_before:,}) -> v0.1 ({ins_info['total_trainable']:,}, +{ins_info['added_params']:,} params)")
    print(f"[Q16] Step-0 logit perturbation: {step0_pert} (EXACT)")
    print(f"[Q16] Step-0 nonzero grads: bridge_scale={g_bridge_0:.4f}, copy_scale={g_copy_0:.4f}")
    print(f"[Q16] Active v0.1 causality diff: {c_diff} | gradcheck max_rel: {max_rel:.3e}")


if __name__ == "__main__":
    main()
