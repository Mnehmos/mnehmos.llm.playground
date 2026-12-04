"""Experiment 3b: Exact Leave-One-Out Channel Sensitivity Audit + Protected Asymmetric Reactivation.

Tests whether genuinely low-impact / redundant channels exist in dense chk02b (when ranked by
ACTUAL empirical leave-one-out incumbent loss increase rather than loose L1 norm bounds), and
tests asymmetric zero-perturbation reactivation + total-displacement protection on those exact
channels while charging the full 72-channel LOO audit cost!
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import ResourceLedger, count_parameters, save_checkpoint, seed_everything
from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, sample_minibatch
from src.vocab import Vocabulary

from glm02_core.neon_mechanics import (
    apply_flat_displacement,
    commit_adamw_state,
    compute_task_grad,
    evaluate_incumbent_loss_and_logits,
    extract_adamw_diag_preconditioner_and_momentum,
    flatten_tensors,
    metric_pcgrad_project,
    propose_adamw_displacement,
    reclaim_channels,
    total_displacement_safe_project,
    trainable_params,
)


def main() -> None:
    seed_everything(303)
    vocab = Vocabulary.build_default()
    device = torch.device("cpu")
    parent_path = GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"
    parent_ckpt = torch.load(parent_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**parent_ckpt["config"])
    model = CCCRNet(cfg, vocab).to(device)
    model.load_state_dict(parent_ckpt["model_state_dict"])

    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    inc_sealed_std = [
        ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False)
        if ex.task_family != "math_conv"
    ]
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    new_train = [Example(**r) for r in f_raw["F3_three_entity_pref_train"]]
    new_val = [Example(**r) for r in f_raw["F3_three_entity_pref_val"]]
    new_sealed = [Example(**r) for r in f_raw["F3_three_entity_pref_sealed"]]

    inc_batch = collate_examples(inc_val, vocab, device)
    L0, logits0 = evaluate_incumbent_loss_and_logits(model, inc_batch)
    pre_val = evaluate_free_running(model, inc_val, vocab)
    pre_val_ok = set(pre_val["correct_uids"])
    pre_std = evaluate_free_running(model, inc_sealed_std, vocab)
    pre_std_ok = set(pre_std["correct_uids"])

    # Exact Leave-One-Out audit across all 72 rank-1 channels (72 forward passes on inc_batch — charged!)
    loo_rows = []
    for r in range(model.R):
        for k in range(model.cfg.mode_rank):
            su = model.mode_U.data[r, :, k].clone()
            sv = model.mode_V.data[r, k, :].clone()
            sb = model.mode_bV.data[r, k].clone()
            model.mode_U.data[r, :, k].zero_()
            model.mode_V.data[r, k, :].zero_()
            model.mode_bV.data[r, k].zero_()
            L_p, _ = evaluate_incumbent_loss_and_logits(model, inc_batch)
            loo_rows.append({"mode": r, "rank_idx": k, "loo_dL": round(L_p - L0, 6)})
            model.mode_U.data[r, :, k].copy_(su)
            model.mode_V.data[r, k, :].copy_(sv)
            model.mode_bV.data[r, k].copy_(sb)

    loo_rows.sort(key=lambda d: d["loo_dL"])
    n_neg_or_tiny = sum(1 for r in loo_rows if r["loo_dL"] <= 0.01)
    print(f"LOO Audit (72 channels, L0={L0:.4f}): channels with dL <= 0.01: {n_neg_or_tiny}/72", flush=True)
    print("  Lowest 10 LOO dL:", [(r["mode"], r["rank_idx"], r["loo_dL"]) for r in loo_rows[:10]], flush=True)
    print("  Highest 5 LOO dL:", [(r["mode"], r["rank_idx"], r["loo_dL"]) for r in loo_rows[-5:]], flush=True)

    # Greedily select the largest subset of lowest-LOO channels whose JOINT pruning keeps inc_val paired retention >= 0.98!
    selected: List[Tuple[int, int]] = []
    joint_audit_passes = 0
    for row in loo_rows[:16]:
        cand = selected + [(row["mode"], row["rank_idx"])]
        m_try = copy.deepcopy(model)
        reclaim_channels(m_try, cand, "doubly_zeroed", seed=303)
        ev_try = evaluate_free_running(m_try, inc_val, vocab)
        joint_audit_passes += 1
        ret_try = len(pre_val_ok & set(ev_try["correct_uids"])) / max(1, len(pre_val_ok))
        L_try, _ = evaluate_incumbent_loss_and_logits(m_try, inc_batch)
        if ret_try >= 0.98 and (L_try - L0) <= 0.06:
            selected = cand
        else:
            break
    if not selected:
        selected = [(loo_rows[0]["mode"], loo_rows[0]["rank_idx"])]

    print(f"  Jointly safe reclaimed subset: {len(selected)} channels = {selected}", flush=True)

    # Compare Doubly-Zeroed vs Asymmetric Reactivation + Protected Total-Displacement on selected channels!
    sub_results: Dict[str, Any] = {
        "L0_parent": round(L0, 5),
        "loo_channels_dL_le_001": n_neg_or_tiny,
        "loo_top10_lowest": loo_rows[:10],
        "jointly_safe_reclaimed_channels": selected,
        "audit_forward_passes_charged": 72 + joint_audit_passes,
        "arms": {},
    }

    for strat in ("doubly_zeroed", "asymmetric"):
        m = copy.deepcopy(model)
        reclaim_channels(m, selected, "doubly_zeroed", seed=303)
        L_pr, log_pr = evaluate_incumbent_loss_and_logits(m, inc_batch)
        reclaim_channels(m, selected, strat, seed=303)
        L_re, log_re = evaluate_incumbent_loss_and_logits(m, inc_batch)
        pert_vs_pruned = float((log_re - log_pr).abs().max().item())
        step0_std = evaluate_free_running(m, inc_sealed_std, vocab)
        step0_ret = len(pre_std_ok & set(step0_std["correct_uids"])) / max(1, len(pre_std_ok))

        # Train ONLY the reclaimed channels WITH total-displacement projection against inc_batch!
        u_mask = torch.zeros_like(m.mode_U)
        v_mask = torch.zeros_like(m.mode_V)
        bv_mask = torch.zeros_like(m.mode_bV)
        for r, k in selected:
            u_mask[r, :, k] = 1.0
            v_mask[r, k, :] = 1.0
            bv_mask[r, k] = 1.0
        reclaimed_params_n = int(u_mask.sum().item() + v_mask.sum().item() + bv_mask.sum().item())

        slot_params = [m.mode_U, m.mode_V, m.mode_bV]
        opt = torch.optim.AdamW(slot_params, lr=6e-3, weight_decay=0.0)
        rng = random.Random(303)

        def masked_grad(batch, equiv=False):
            saved = None
            if equiv:
                saved = m.embed.char_proj.weight.data.clone()
                Q, _ = torch.linalg.qr(torch.randn(m.d_e, m.d_e))
                m.embed.char_proj.weight.data = Q @ saved
            try:
                m.train()
                m.zero_grad(set_to_none=True)
                logits, _ = m.forward_sequence(batch.inp_ids)
                from src.train_utils import compute_phased_losses
                loss, _, _ = compute_phased_losses(logits, batch, value_weight=2.0)
                loss.backward()
                gu = (m.mode_U.grad * u_mask).detach().reshape(-1)
                gv = (m.mode_V.grad * v_mask).detach().reshape(-1)
                gb = (m.mode_bV.grad * bv_mask).detach().reshape(-1)
                m.zero_grad(set_to_none=True)
                return float(loss.item()), torch.cat([gu, gv, gb])
            finally:
                if saved is not None:
                    m.embed.char_proj.weight.data.copy_(saved)

        _, g_new0 = masked_grad(collate_examples(new_train[:32], vocab, device))
        _, g_old0 = masked_grad(inc_batch)

        for step in range(1, 101):
            b_new = collate_examples(sample_minibatch(new_train, 32, rng), vocab, device)
            _, gn = masked_grad(b_new, equiv=True)
            _, go = masked_grad(inc_batch, equiv=False)
            m_inv, _, _ = extract_adamw_diag_preconditioner_and_momentum(opt, slot_params)
            gp = metric_pcgrad_project(gn, go, m_inv)
            u_cand, st_info = propose_adamw_displacement(opt, slot_params, gp, anchor_params=None)
            delta = total_displacement_safe_project(u_cand, go, slack=0.0)
            commit_adamw_state(opt, st_info["next_states"], project_momentum_against=go)
            apply_flat_displacement(slot_params, delta)

        L_fin, _ = evaluate_incumbent_loss_and_logits(m, inc_batch)
        post_std = evaluate_free_running(m, inc_sealed_std, vocab)
        post_ret = len(pre_std_ok & set(post_std["correct_uids"])) / max(1, len(pre_std_ok))
        post_new = evaluate_free_running(m, new_sealed, vocab)
        sub_results["arms"][f"E3b_loo_{strat}_protected"] = {
            "reclaimed_parameters": reclaimed_params_n,
            "step0_pert_vs_pruned": round(pert_vs_pruned, 8),
            "step0_std_paired_retention": round(step0_ret, 4),
            "step0_new_grad_norm": round(float(g_new0.norm().item()), 6),
            "step0_old_grad_norm": round(float(g_old0.norm().item()), 6),
            "L_inc_final": round(L_fin, 5),
            "post_inc_sealed_std": round(post_std["free_running_exact"], 4),
            "post_inc_std_paired_retention": round(post_ret, 4),
            "post_new_sealed": round(post_new["free_running_exact"], 4),
        }
        print(
            f"  [E3b_loo_{strat:13s}] step0_pert={pert_vs_pruned:.1e} step0_ret={step0_ret:.3f} "
            f"g_new0={g_new0.norm().item():.4f} | post_new={post_new['free_running_exact']:.3f} post_ret={post_ret:.3f} L_inc={L_fin:.3f}",
            flush=True,
        )
        if strat == "asymmetric":
            led = ResourceLedger(experiment_id="glm02_exp3b_loo_asymmetric_protected")
            led.model_stats = count_parameters(m)
            led.diagnostic_passes = 72 + joint_audit_passes
            led.gradient_updates = 100
            sha = save_checkpoint(
                ROOT / "checkpoints" / "glm02_chk02_exp3_asymmetric_reclaimed.pt",
                m, opt, parent_ckpt["config"],
                {
                    "lineage": "CIE-GLM02",
                    "step": 3,
                    "stage": "exp3b_loo_asymmetric_protected",
                    "parent_checkpoint": "research/cie_glm01/checkpoints/chk02b_canonical_ccsr.pt",
                    "reclaimed_channels": selected,
                },
                sub_results["arms"][f"E3b_loo_{strat}_protected"],
                led,
            )
            sub_results["chk02_sha256"] = sha

    # Merge into exp3_renewable_capacity_results.json
    p3 = ROOT / "results" / "exp3_renewable_capacity_results.json"
    full = json.loads(p3.read_text(encoding="utf-8"))
    full["exp3b_exact_loo_reclaim"] = sub_results
    p3.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print("Updated exp3_renewable_capacity_results.json with Experiment 3b LOO results!")


if __name__ == "__main__":
    main()
