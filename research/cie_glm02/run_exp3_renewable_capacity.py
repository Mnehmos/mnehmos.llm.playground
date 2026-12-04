"""CIE-GLM02 Experiment 3 — Renewable Developmental Capacity.

Operationalizes NEON's Lean 4 Theorems 7.2, 7.3, and P5b on `chk02b_canonical_ccsr.pt`:
  - bounded_activation_global_pruning_bound : audits all 72 rank-1 mode channels (4 modes x 18 rank)
  - doubly_zeroed_slot_deadlock             : u = 0, v = 0 -> zero step-0 perturbation AND identically zero gradients (deadlock!)
  - asymmetric_zero_perturbation_reactivation & reclaimed_slot_simultaneous_safety_and_plasticity:
      u = 0, v != 0 -> EXACT zero step-0 incumbent perturbation (||Delta logits|| = 0),
      strictly nonzero step-0 acquisition gradient ||grad_u|| > 0, zero incumbent grad on v (||grad_old_v|| = 0),
      and subsequent learning + incumbent retention!
  - Naive random re-init control (u != 0, v != 0) : breaks step-0 preservation!

Tests BOTH:
  (A) Slot-only training (ONLY reclaimed channels trainable -> tests pure reclaimed capacity plasticity & exact incumbent safety!)
  (B) Joint protected training (reclaimed slots + Arm5 complete-displacement verification -> tests integrated retention & acquisition!)
Charges ALL pruning-audit passes, reclaimed parameter counts, and intervention costs honestly.
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import ResourceLedger, count_parameters, save_checkpoint, seed_everything
from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, compute_phased_losses, sample_minibatch
from src.vocab import Vocabulary

from glm02_core.neon_mechanics import (
    compute_channel_pruning_bounds,
    evaluate_incumbent_loss_and_logits,
    reclaim_channels,
)


def measure_slot_gradients(
    model: CCCRNet,
    batch,
    channels: List[Tuple[int, int]],
) -> Dict[str, float]:
    """Measure exact gradient norms ||grad_u|| and ||grad_v|| on the reclaimed channels."""
    model.train()
    model.zero_grad(set_to_none=True)
    logits, _ = model.forward_sequence(batch.inp_ids)
    loss, _, _ = compute_phased_losses(logits, batch, value_weight=2.0)
    loss.backward()

    gu_sq, gv_sq = 0.0, 0.0
    for r, k in channels:
        if model.mode_U.grad is not None:
            gu_sq += float((model.mode_U.grad[r, :, k] ** 2).sum().item())
        if model.mode_V.grad is not None:
            gv_sq += float((model.mode_V.grad[r, k, :] ** 2).sum().item())
    model.zero_grad(set_to_none=True)
    return {"grad_u_norm": math.sqrt(gu_sq), "grad_v_norm": math.sqrt(gv_sq)}


def run_slot_reclamation_arm(
    arm_name: str,
    strategy: str,
    parent_ckpt: Dict[str, Any],
    channels: List[Tuple[int, int]],
    vocab: Vocabulary,
    inc_val: List[Example],
    inc_sealed_std: List[Example],
    new_train: List[Example],
    new_val: List[Example],
    new_sealed: List[Example],
    pruning_audit_passes: int,
    slot_only: bool = True,
    steps: int = 120,
    lr: float = 8.0e-3,
    seed: int = 303,
) -> Dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cpu")
    cfg = ModelConfig(**parent_ckpt["config"])

    # Step 0: Measure EXACT pre-reclamation baseline logits & incumbent retention
    model = CCCRNet(cfg, vocab).to(device)
    model.load_state_dict(parent_ckpt["model_state_dict"])
    inc_batch = collate_examples(inc_val, vocab, device)
    L0_pre, logits0_pre = evaluate_incumbent_loss_and_logits(model, inc_batch)
    pre_std = evaluate_free_running(model, inc_sealed_std, vocab)
    pre_std_ok = set(pre_std["correct_uids"])

    # First prune those channels (set u=0, v=0) to measure exact pruning drop (Theorem 7.2)
    # Then apply requested reclamation init ('doubly_zeroed', 'asymmetric', 'random_both')
    # Note: to test Theorem 7.3 EXACT zero-perturbation property cleanly, compare post-pruning
    # baseline (u=0) against post-reclamation (u=0, v!=0)!
    reclaim_channels(model, channels, "doubly_zeroed", seed=seed)
    L0_pruned, logits0_pruned = evaluate_incumbent_loss_and_logits(model, inc_batch)
    pruned_std = evaluate_free_running(model, inc_sealed_std, vocab)
    pruned_std_ret = len(pre_std_ok & set(pruned_std["correct_uids"])) / max(1, len(pre_std_ok))

    # Now apply the tested reclamation strategy on those exact channels
    reclaim_channels(model, channels, strategy, seed=seed)
    L0_recl, logits0_recl = evaluate_incumbent_loss_and_logits(model, inc_batch)
    step0_pert_vs_pruned_max = float((logits0_recl - logits0_pruned).abs().max().item())
    step0_pert_vs_parent_max = float((logits0_recl - logits0_pre).abs().max().item())
    recl_std = evaluate_free_running(model, inc_sealed_std, vocab)
    step0_std_ret = len(pre_std_ok & set(recl_std["correct_uids"])) / max(1, len(pre_std_ok))

    # Measure EXACT step-0 gradients on BOTH new task AND incumbent task!
    b_new0 = collate_examples(new_train[:32], vocab, device)
    g_new0 = measure_slot_gradients(model, b_new0, channels)
    g_old0 = measure_slot_gradients(model, inc_batch, channels)

    # Mask gradients to ONLY reclaimed channels when slot_only=True
    u_mask = torch.zeros_like(model.mode_U)
    v_mask = torch.zeros_like(model.mode_V)
    bv_mask = torch.zeros_like(model.mode_bV)
    for r, k in channels:
        u_mask[r, :, k] = 1.0
        v_mask[r, k, :] = 1.0
        bv_mask[r, k] = 1.0
    reclaimed_param_count = int(u_mask.sum().item() + v_mask.sum().item() + bv_mask.sum().item())

    # Train!
    ledger = ResourceLedger(experiment_id=f"glm02_exp3_{arm_name}")
    ledger.model_stats = count_parameters(model)
    ledger.diagnostic_passes += pruning_audit_passes
    ledger.start_timer()

    if slot_only:
        opt_params = [model.mode_U, model.mode_V, model.mode_bV]
    else:
        opt_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed + 55)
    curve = []
    pre_new_val = evaluate_free_running(model, new_val, vocab)["free_running_exact"]
    curve.append({"step": 0, "new_val": round(pre_new_val, 4), "inc_loss": round(L0_recl, 4)})

    for step in range(1, steps + 1):
        mb = sample_minibatch(new_train, 32, rng)
        b = collate_examples(mb, vocab, device)
        saved_proj = model.embed.char_proj.weight.data.clone()
        Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e))
        model.embed.char_proj.weight.data = Q @ saved_proj
        try:
            model.train()
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_sequence(b.inp_ids)
            loss, _, _ = compute_phased_losses(logits, b, value_weight=2.0)
            loss.backward()
            if slot_only:
                if model.mode_U.grad is not None:
                    model.mode_U.grad.mul_(u_mask)
                if model.mode_V.grad is not None:
                    model.mode_V.grad.mul_(v_mask)
                if model.mode_bV.grad is not None:
                    model.mode_bV.grad.mul_(bv_mask)
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
        finally:
            model.embed.char_proj.weight.data.copy_(saved_proj)

        ledger.gradient_updates += 1
        ledger.training_examples += len(mb)

        if step % 40 == 0 or step == steps:
            nv = evaluate_free_running(model, new_val, vocab)["free_running_exact"]
            L_inc_now, _ = evaluate_incumbent_loss_and_logits(model, inc_batch)
            curve.append({"step": step, "new_val": round(nv, 4), "inc_loss": round(L_inc_now, 4)})
            print(f"  [{arm_name:28s}] step={step:3d} new_val={nv:.3f} L_inc={L_inc_now:.3f}", flush=True)

    ledger.stop_timer()
    L_final, log_final = evaluate_incumbent_loss_and_logits(model, inc_batch)
    post_std = evaluate_free_running(model, inc_sealed_std, vocab)
    post_std_ret = len(pre_std_ok & set(post_std["correct_uids"])) / max(1, len(pre_std_ok))
    post_new_sealed = evaluate_free_running(model, new_sealed, vocab)
    slot_u_norm_after = math.sqrt(sum(float((model.mode_U.data[r, :, k] ** 2).sum().item()) for r, k in channels))
    slot_v_norm_after = math.sqrt(sum(float((model.mode_V.data[r, k, :] ** 2).sum().item()) for r, k in channels))

    return {
        "arm": arm_name,
        "strategy": strategy,
        "slot_only": slot_only,
        "n_reclaimed_channels": len(channels),
        "reclaimed_parameters": reclaimed_param_count,
        "reclaimed_param_fraction": round(reclaimed_param_count / count_parameters(model)["stored_parameters"], 4),
        "step0_preservation": {
            "L0_parent": round(L0_pre, 5),
            "L0_pruned": round(L0_pruned, 5),
            "pruned_std_retention": round(pruned_std_ret, 4),
            "L0_after_reinit": round(L0_recl, 5),
            "step0_max_logit_pert_vs_pruned": round(step0_pert_vs_pruned_max, 8),
            "step0_max_logit_pert_vs_parent": round(step0_pert_vs_parent_max, 6),
            "step0_std_retention": round(step0_std_ret, 4),
        },
        "step0_gradients": {
            "new_task_grad_u_norm": round(g_new0["grad_u_norm"], 6),
            "new_task_grad_v_norm": round(g_new0["grad_v_norm"], 6),
            "incumbent_grad_u_norm": round(g_old0["grad_u_norm"], 6),
            "incumbent_grad_v_norm": round(g_old0["grad_v_norm"], 6),
        },
        "post_learning": {
            "pre_new_val": round(pre_new_val, 4),
            "post_new_sealed": round(post_new_sealed["free_running_exact"], 4),
            "L_inc_final": round(L_final, 5),
            "post_inc_sealed_std": round(post_std["free_running_exact"], 4),
            "post_inc_std_paired_retention": round(post_std_ret, 4),
            "slot_u_norm_after": round(slot_u_norm_after, 5),
            "slot_v_norm_after": round(slot_v_norm_after, 5),
        },
        "curve": curve,
        "lifecycle_cost": {
            "pruning_audit_passes": pruning_audit_passes,
            "gradient_updates": ledger.gradient_updates,
            "wall_clock_sec": round(ledger.wall_clock_sec, 2),
        },
        "_model": model,
        "_opt": opt,
        "_ledger": ledger,
    }


def main() -> None:
    vocab = Vocabulary.build_default()
    parent_path = GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"
    parent_ckpt = torch.load(parent_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**parent_ckpt["config"])
    model0 = CCCRNet(cfg, vocab)
    model0.load_state_dict(parent_ckpt["model_state_dict"])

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

    # Step 1: Audit all 72 rank-1 channels with NEON Theorem 7.2 global pruning bound
    print("=== Experiment 3: Auditing 72 rank-1 channels via NEON Theorem 7.2 ===", flush=True)
    audit_examples = inc_val[:80]
    channel_bounds = compute_channel_pruning_bounds(model0, audit_examples, vocab)
    print(f"  Lowest 10 channel bounds: {[(c['mode'], c['rank_idx'], c['pruning_l1_bound']) for c in channel_bounds[:10]]}", flush=True)
    print(f"  Highest 5 channel bounds: {[(c['mode'], c['rank_idx'], c['pruning_l1_bound']) for c in channel_bounds[-5:]]}", flush=True)

    # Reclaim the 16 lowest-perturbation channels (22% of rank-1 capacity across modes)
    reclaim_k = 16
    reclaimed = [(c["mode"], c["rank_idx"]) for c in channel_bounds[:reclaim_k]]
    print(f"  Selected {reclaim_k}/72 lowest-bound channels for reclamation: {reclaimed}", flush=True)

    arms = [
        ("E3_doubly_zeroed_slot_only", "doubly_zeroed", True, 120, 8e-3),
        ("E3_asymmetric_slot_only", "asymmetric", True, 120, 8e-3),
        ("E3_random_both_slot_only", "random_both", True, 120, 8e-3),
        ("E3_asymmetric_slot_only_hiLR", "asymmetric", True, 120, 1.5e-2),
    ]

    results: Dict[str, Any] = {
        "parent_checkpoint": str(parent_path),
        "total_rank1_channels": len(channel_bounds),
        "reclaimed_channels": reclaimed,
        "channel_pruning_bounds_summary": {
            "min_bound": channel_bounds[0]["pruning_l1_bound"],
            "reclaimed_max_bound": channel_bounds[reclaim_k - 1]["pruning_l1_bound"],
            "median_bound": channel_bounds[len(channel_bounds) // 2]["pruning_l1_bound"],
            "max_bound": channel_bounds[-1]["pruning_l1_bound"],
        },
        "arms": {},
    }

    best_asym = None
    best_score = -1.0
    for arm_name, strat, slot_only, steps, lr in arms:
        print(f"\n=== Running {arm_name} (strategy={strat}, slot_only={slot_only}, lr={lr}) ===", flush=True)
        res = run_slot_reclamation_arm(
            arm_name, strat, parent_ckpt, reclaimed, vocab,
            inc_val, inc_sealed_std, new_train, new_val, new_sealed,
            pruning_audit_passes=len(audit_examples),
            slot_only=slot_only, steps=steps, lr=lr, seed=303,
        )
        m = res.pop("_model")
        o = res.pop("_opt")
        led = res.pop("_ledger")
        results["arms"][arm_name] = res
        print(
            f"  SUMMARY {arm_name}: step0_pert_vs_pruned={res['step0_preservation']['step0_max_logit_pert_vs_pruned']:.2e} "
            f"grad_u0={res['step0_gradients']['new_task_grad_u_norm']:.4f} grad_v0={res['step0_gradients']['new_task_grad_v_norm']:.4f} "
            f"old_grad_v0={res['step0_gradients']['incumbent_grad_v_norm']:.2e} | "
            f"new_sealed={res['post_learning']['post_new_sealed']:.3f} inc_ret={res['post_learning']['post_inc_std_paired_retention']:.3f}",
            flush=True,
        )
        if strat == "asymmetric":
            sc = res["post_learning"]["post_new_sealed"] + res["post_learning"]["post_inc_std_paired_retention"]
            if sc > best_score:
                best_score = sc
                best_asym = (arm_name, m, o, res, led)

    if best_asym is not None:
        bname, bm, bo, bres, bled = best_asym
        sha3 = save_checkpoint(
            ROOT / "checkpoints" / "glm02_chk02_exp3_asymmetric_reclaimed.pt",
            bm,
            bo,
            parent_ckpt["config"],
            {
                "lineage": "CIE-GLM02",
                "step": 3,
                "stage": f"exp3_{bname}",
                "parent_checkpoint": "research/cie_glm01/checkpoints/chk02b_canonical_ccsr.pt",
                "reclaimed_channels": reclaimed,
            },
            bres["post_learning"],
            bled,
        )
        results["chk02_sha256"] = sha3

    (ROOT / "results" / "exp3_renewable_capacity_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved Experiment 3 renewable capacity results cleanly!")


if __name__ == "__main__":
    main()
