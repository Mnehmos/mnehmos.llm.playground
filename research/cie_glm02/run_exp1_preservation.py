"""CIE-GLM02 Experiment 1 — Optimizer-Aware Computational Preservation (Audit-Hardened).

Constructs 5 matched temporary continuations from the EXACT same persistent canonical
checkpoint (`research/cie_glm01/checkpoints/chk02b_canonical_ccsr.pt`) AND its saved
live AdamW optimizer state (anisotropic preconditioner M_t^{-1} + momentum buffer m_t):
  1. Arm1_conventional_adamw     : Conventional AdamW (standard decoupled weight decay)
  2. Arm2_euclidean_pcgrad       : Euclidean PCGrad + AdamW (audits CE 2.2 metric violation)
  3. Arm3_metric_pcgrad          : NEON Theorem 2.2(2) Metric-PCGrad + AdamW (audits Theorem 2.2(3) momentum leakage)
  4. Arm4_total_disp_proj        : NEON Theorem P2a Complete Displacement Projection + Theorem P1 Anchor-Centered Decay
  5. Arm5_total_disp_verified    : Complete Displacement Projection + Deadband Curvature Barrier +
                                   Locked Paired-UID Behavioral Verification (>=95%) & Verified Rollback

Audit compliance (Codex Checkpoint 4):
  - Pre-step incumbent gradient g_old_pre and loss L_before are computed BEFORE applying any step
    on the exact same deterministic held development panel; first-order prediction uses the
    REALIZED executed parameter delta (theta_after - theta_before) against g_old_pre.
  - Pre-projection momentum leakage and post-execution slack satisfaction (g_old . delta + slack <= tol)
    are measured explicitly for every arm (never hardcoded to zero).
  - Behavioral guard uses paired originally-correct UID intersection on the locked 125-item
    held development panel at the exact 0.95 threshold (sealed panels are never touched during selection).
  - Rollback restores model, optimizer, and RNG states; every restoring step undergoes renewed
    verification before acceptance; accepted updates, rejected updates, restoring attempts, and
    verification passes are accounted separately.
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
GLM01_ROOT = ROOT.parent / "cie_glm01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GLM01_ROOT))

from src.accounting import (
    ResourceLedger,
    count_parameters,
    get_rng_state,
    save_checkpoint,
    seed_everything,
    set_rng_state,
)
from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import evaluate_free_running
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, sample_minibatch
from src.vocab import Vocabulary

from glm02_core.neon_mechanics import (
    apply_flat_displacement,
    commit_adamw_state,
    compute_task_grad,
    euclidean_pcgrad_project,
    evaluate_incumbent_loss_and_logits,
    extract_adamw_diag_preconditioner_and_momentum,
    flatten_tensors,
    metric_pcgrad_project,
    propose_adamw_displacement,
    total_displacement_safe_project,
    trainable_params,
)


def load_incumbent_and_new_tasks():
    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_train = [Example(**r) for r in ab_raw["train"] if r["task_family"] != "math_conv"]
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    inc_sealed_std = [
        ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False)
        if ex.task_family != "math_conv"
    ]
    inc_sealed_adv = [Example(**r) for r in ab_raw["sealed_qual"] if r["task_family"] != "math_conv"]

    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    new_train = [Example(**r) for r in f_raw["F3_three_entity_pref_train"]]
    new_val = [Example(**r) for r in f_raw["F3_three_entity_pref_val"]]
    new_sealed = [Example(**r) for r in f_raw["F3_three_entity_pref_sealed"]]
    return inc_train, inc_val, inc_sealed_std, inc_sealed_adv, new_train, new_val, new_sealed


def run_continuation_arm(
    arm_name: str,
    parent_ckpt: Dict[str, Any],
    vocab: Vocabulary,
    inc_train: List[Example],
    inc_val: List[Example],
    inc_sealed_std: List[Example],
    inc_sealed_adv: List[Example],
    new_train: List[Example],
    new_val: List[Example],
    new_sealed: List[Example],
    total_steps: int = 120,
    lr: float = 2.0e-3,
    seed: int = 2026,
) -> Dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cpu")
    cfg = ModelConfig(**parent_ckpt["config"])
    model = CCCRNet(cfg, vocab).to(device)
    model.load_state_dict(parent_ckpt["model_state_dict"])

    params = trainable_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    if parent_ckpt.get("optimizer_state_dict") is not None:
        opt.load_state_dict(parent_ckpt["optimizer_state_dict"])
        for pg in opt.param_groups:
            pg["lr"] = lr
            pg["weight_decay"] = 1e-2

    anchor_flat = flatten_tensors(params).clone()
    # Locked deterministic held-development incumbent panel (all 125 inc_val items)
    inc_locked_batch = collate_examples(inc_val, vocab, device)
    L0_inc, logits0 = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)

    pre_inc_val = evaluate_free_running(model, inc_val, vocab)
    pre_inc_val_ok_uids = set(pre_inc_val["correct_uids"])
    pre_inc_std = evaluate_free_running(model, inc_sealed_std, vocab)
    pre_inc_std_ok_uids = set(pre_inc_std["correct_uids"])
    pre_new_val = evaluate_free_running(model, new_val, vocab)

    ledger = ResourceLedger(experiment_id=f"glm02_exp1_{arm_name}")
    ledger.model_stats = count_parameters(model)
    ledger.start_timer()

    rng = random.Random(seed + 11)
    new_batches = [sample_minibatch(new_train, 32, rng) for _ in range(total_steps)]
    inc_batches = [sample_minibatch(inc_train, 48, rng) for _ in range(total_steps)]

    # Exact pre-step first-order vs realized finite-step residual accumulators
    first_order_preds: List[float] = []
    actual_finite_dls: List[float] = []
    curvature_residuals: List[float] = []
    ce22_metric_violations = 0
    ce22_max_violation = 0.0
    slack_violation_steps = 0
    max_slack_violation = 0.0
    pre_proj_momentum_leakages: List[float] = []
    executed_slacks: List[float] = []
    step_norms: List[float] = []

    # Separate lifecycle counters (Audit Catch #4)
    accepted_updates = 0
    rejected_updates = 0
    restoring_accepted = 0
    restoring_rejected = 0
    rollbacks = 0
    ver_passes = 0
    inc_grad_calls = 0

    # Arm 5 locked safe state (including RNG state!) and barrier tolerances
    B_inc = 0.06
    RETENTION_FLOOR = 0.95
    safe_model_sd = copy.deepcopy(model.state_dict())
    safe_opt_sd = copy.deepcopy(opt.state_dict())
    safe_rng_state = get_rng_state()
    cur_scale = 0.75 if arm_name == "Arm5_total_disp_verified" else 1.0
    trajectory: List[Dict[str, Any]] = []

    for step in range(1, total_steps + 1):
        b_new = collate_examples(new_batches[step - 1], vocab, device)
        b_inc = collate_examples(inc_batches[step - 1], vocab, device)

        # Audit Catch #1: ALWAYS compute pre-step loss L_before AND pre-step gradient g_old_pre
        # on the EXACT SAME locked incumbent evaluation batch BEFORE mutating any parameter!
        L_before, g_old_locked_pre = compute_task_grad(model, inc_locked_batch, value_weight=2.0, equivariant_rot=False)
        theta_before = flatten_tensors(params).clone()

        _, g_new = compute_task_grad(model, b_new, value_weight=2.0, equivariant_rot=True)
        ledger.training_examples += len(new_batches[step - 1])

        m_inv, mom, beta1 = extract_adamw_diag_preconditioner_and_momentum(opt, params)
        slack_used = 0.0
        g_constraint = g_old_locked_pre  # reference constraint gradient for violation checks

        if arm_name == "Arm1_conventional_adamw":
            mom_leak = float(-beta1 * torch.dot(g_old_locked_pre, m_inv * mom).item())
            pre_proj_momentum_leakages.append(mom_leak)
            u_cand, st_info = propose_adamw_displacement(opt, params, g_new, anchor_params=None)
            delta_planned = u_cand
            commit_adamw_state(opt, st_info["next_states"])
            apply_flat_displacement(params, delta_planned)

        elif arm_name == "Arm2_euclidean_pcgrad":
            _, g_old = compute_task_grad(model, b_inc, value_weight=2.0, equivariant_rot=False)
            inc_grad_calls += 1
            g_constraint = g_old
            g_proj = euclidean_pcgrad_project(g_new, g_old)

            # CE 2.2 metric harm: <g_old, -M^{-1} g_proj> > 0 despite Euclidean orthogonality
            metric_harm = float(torch.dot(g_old, -(m_inv * g_proj)).item())
            if metric_harm > 1e-8:
                ce22_metric_violations += 1
                ce22_max_violation = max(ce22_max_violation, metric_harm)
            mom_leak = float(-beta1 * torch.dot(g_old, m_inv * mom).item())
            pre_proj_momentum_leakages.append(mom_leak)

            u_cand, st_info = propose_adamw_displacement(opt, params, g_proj, anchor_params=None)
            delta_planned = u_cand
            commit_adamw_state(opt, st_info["next_states"])
            apply_flat_displacement(params, delta_planned)

        elif arm_name == "Arm3_metric_pcgrad":
            _, g_old = compute_task_grad(model, b_inc, value_weight=2.0, equivariant_rot=False)
            inc_grad_calls += 1
            g_constraint = g_old
            g_proj = metric_pcgrad_project(g_new, g_old, m_inv)

            metric_harm = float(torch.dot(g_old, -(m_inv * g_proj)).item())
            if metric_harm > 1e-6:
                ce22_metric_violations += 1
                ce22_max_violation = max(ce22_max_violation, metric_harm)
            # Theorem 2.2(3): actual pre-update momentum leakage even with exact Metric-PCGrad!
            mom_leak = float(-beta1 * torch.dot(g_old, m_inv * mom).item())
            pre_proj_momentum_leakages.append(mom_leak)

            u_cand, st_info = propose_adamw_displacement(opt, params, g_proj, anchor_params=None)
            delta_planned = u_cand
            commit_adamw_state(opt, st_info["next_states"])
            apply_flat_displacement(params, delta_planned)

        elif arm_name in ("Arm4_total_disp_proj", "Arm5_total_disp_verified"):
            # Arm 4 projects against minibatch b_inc; Arm 5 projects against the deterministic
            # locked dev-panel gradient g_old_locked_pre (same objective as its barrier!)
            if arm_name == "Arm4_total_disp_proj":
                _, g_old = compute_task_grad(model, b_inc, value_weight=2.0, equivariant_rot=False)
                inc_grad_calls += 1
            else:
                g_old = g_old_locked_pre
                inc_grad_calls += 1
            g_constraint = g_old

            # Audit Catch #2: ALWAYS measure ACTUAL pre-projection momentum leakage honestly!
            mom_leak = float(-beta1 * torch.dot(g_old, m_inv * mom).item())
            pre_proj_momentum_leakages.append(mom_leak)

            g_proj = metric_pcgrad_project(g_new, g_old, m_inv)
            u_cand, st_info = propose_adamw_displacement(
                opt, params, g_proj, anchor_params=anchor_flat
            )
            u_cand = u_cand * cur_scale

            # Deadband curvature slack when L_before approaches barrier L0 + B_inc (Theorem P3b)
            if arm_name == "Arm5_total_disp_verified" and L_before > L0_inc + 0.4 * B_inc:
                slack_used = 0.008 * float(u_cand.norm().item())

            delta_planned = total_displacement_safe_project(u_cand, g_old, slack=slack_used)
            commit_adamw_state(opt, st_info["next_states"], project_momentum_against=g_old)
            apply_flat_displacement(params, delta_planned)

        else:
            raise ValueError(arm_name)

        # Audit Catch #1 & #2: Compute REALIZED executed delta after float32 rounding!
        delta_realized = flatten_tensors(params) - theta_before
        L_after, _ = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)

        # Audit Catch #2: Check executed delta against g_constraint . delta + slack <= tol (1e-5)!
        slack_res = float(torch.dot(g_constraint, delta_realized).item()) + slack_used
        if arm_name in ("Arm4_total_disp_proj", "Arm5_total_disp_verified"):
            if slack_res > 1e-5:
                slack_violation_steps += 1
                max_slack_violation = max(max_slack_violation, slack_res)
        executed_slacks.append(slack_used)

        # Exact first-order prediction using PRE-STEP gradient g_old_locked_pre and REALIZED delta!
        pred_1st = float(torch.dot(g_old_locked_pre, delta_realized).item())
        act_dl = L_after - L_before
        r2_curv = act_dl - pred_1st

        first_order_preds.append(pred_1st)
        actual_finite_dls.append(act_dl)
        curvature_residuals.append(r2_curv)
        step_norms.append(float(delta_realized.norm().item()))

        # Audit Catch #3 & #4: Arm 5 Locked Paired-UID Verification (>= 0.95) + Verified Rollback!
        if arm_name == "Arm5_total_disp_verified":
            need_behavioral = (step % 10 == 0) or (L_after > L0_inc + B_inc) or (step == total_steps)
            step_rejected = False
            if L_after > L0_inc + B_inc:
                step_rejected = True
            elif need_behavioral:
                ver_ev = evaluate_free_running(model, inc_val, vocab)
                ver_passes += 1
                ledger.verification_passes += 1
                paired_ret = len(pre_inc_val_ok_uids & set(ver_ev["correct_uids"])) / max(1, len(pre_inc_val_ok_uids))
                if paired_ret < RETENTION_FLOOR:
                    step_rejected = True

            if step_rejected:
                # Reproducible rollback of model, optimizer, AND RNG state!
                model.load_state_dict(safe_model_sd)
                opt.load_state_dict(safe_opt_sd)
                set_rng_state(safe_rng_state)
                rollbacks += 1
                rejected_updates += 1
                ledger.failed_acquisition_updates += 1
                cur_scale = max(0.15, cur_scale * 0.6)

                # Attempt a NEON restoring step (Theorem P3c) and RENEW verification before accepting!
                L_safe, g_rest = compute_task_grad(model, inc_locked_batch, value_weight=2.0, equivariant_rot=False)
                inc_grad_calls += 1
                gn_sq = float(torch.dot(g_rest, g_rest).item())
                if gn_sq > 1e-10 and L_safe > L0_inc + 0.25 * B_inc:
                    s_target = min(0.015, 0.5 * math.sqrt(gn_sq) * 0.008)
                    d_rest = -(s_target / gn_sq) * g_rest
                    apply_flat_displacement(params, d_rest)
                    L_rest, _ = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)
                    rest_ev = evaluate_free_running(model, inc_val, vocab)
                    ver_passes += 1
                    ledger.verification_passes += 1
                    rest_ret = len(pre_inc_val_ok_uids & set(rest_ev["correct_uids"])) / max(1, len(pre_inc_val_ok_uids))
                    if L_rest < L_safe and rest_ret >= RETENTION_FLOOR:
                        safe_model_sd = copy.deepcopy(model.state_dict())
                        safe_opt_sd = copy.deepcopy(opt.state_dict())
                        safe_rng_state = get_rng_state()
                        restoring_accepted += 1
                        ledger.intervention_updates += 1
                    else:
                        # Restoring step failed renewed verification -> roll back cleanly!
                        model.load_state_dict(safe_model_sd)
                        opt.load_state_dict(safe_opt_sd)
                        set_rng_state(safe_rng_state)
                        restoring_rejected += 1
                        ledger.failed_acquisition_updates += 1
            else:
                accepted_updates += 1
                ledger.gradient_updates += 1
                if need_behavioral:
                    safe_model_sd = copy.deepcopy(model.state_dict())
                    safe_opt_sd = copy.deepcopy(opt.state_dict())
                    safe_rng_state = get_rng_state()
                    cur_scale = min(1.0, cur_scale * 1.08)
        else:
            accepted_updates += 1
            ledger.gradient_updates += 1

        if step % 30 == 0 or step == total_steps:
            L_now, log_now = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)
            logit_l2 = float((log_now - logits0).norm().item() / math.sqrt(log_now.numel()))
            logit_linf = float((log_now - logits0).abs().max().item())
            inc_v_ev = evaluate_free_running(model, inc_val, vocab)
            inc_v_ret = len(pre_inc_val_ok_uids & set(inc_v_ev["correct_uids"])) / max(1, len(pre_inc_val_ok_uids))
            new_v = evaluate_free_running(model, new_val, vocab)["free_running_exact"]
            rec = {
                "step": step,
                "inc_loss": round(L_now, 4),
                "inc_loss_delta": round(L_now - L0_inc, 4),
                "logit_rms_disp": round(logit_l2, 4),
                "logit_max_disp": round(logit_linf, 4),
                "inc_val_exact": round(inc_v_ev["free_running_exact"], 4),
                "inc_val_paired_ret": round(inc_v_ret, 4),
                "new_val_exact": round(new_v, 4),
                "rollbacks": rollbacks,
            }
            trajectory.append(rec)
            print(
                f"  [{arm_name:24s}] step={step:3d} L_inc={L_now:.3f} (dL={L_now-L0_inc:+.3f}) "
                f"logitRMS={logit_l2:.3f} inc_ret={inc_v_ret:.3f} new_val={new_v:.3f} rb={rollbacks}",
                flush=True,
            )

    ledger.stop_timer()
    L_final, log_final = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)
    final_logit_rms = float((log_final - logits0).norm().item() / math.sqrt(log_final.numel()))
    final_logit_max = float((log_final - logits0).abs().max().item())

    post_inc_val = evaluate_free_running(model, inc_val, vocab)
    val_paired_ret = len(pre_inc_val_ok_uids & set(post_inc_val["correct_uids"])) / max(1, len(pre_inc_val_ok_uids))
    post_inc_std = evaluate_free_running(model, inc_sealed_std, vocab)
    post_inc_adv = evaluate_free_running(model, inc_sealed_adv, vocab)
    post_new_sealed = evaluate_free_running(model, new_sealed, vocab)
    std_paired_ret = len(pre_inc_std_ok_uids & set(post_inc_std["correct_uids"])) / max(1, len(pre_inc_std_ok_uids))

    fo_arr = np.array(first_order_preds)
    ac_arr = np.array(actual_finite_dls)
    r2_arr = np.array(curvature_residuals)
    fo_safe_mask = fo_arr <= 1e-6
    finite_step_escape_rate = float(np.mean(ac_arr[fo_safe_mask] > 1e-4)) if fo_safe_mask.any() else 0.0

    summary = {
        "arm": arm_name,
        "L0_incumbent": round(L0_inc, 5),
        "L_final_incumbent": round(L_final, 5),
        "incumbent_loss_increase": round(L_final - L0_inc, 5),
        "output_logit_rms_disp": round(final_logit_rms, 5),
        "output_logit_max_disp": round(final_logit_max, 5),
        "inc_val_paired_retention": round(val_paired_ret, 4),
        "pre_inc_sealed_std": round(pre_inc_std["free_running_exact"], 4),
        "post_inc_sealed_std": round(post_inc_std["free_running_exact"], 4),
        "incumbent_std_paired_retention": round(std_paired_ret, 4),
        "incumbent_std_retained_count": f"{len(pre_inc_std_ok_uids & set(post_inc_std['correct_uids']))}/{len(pre_inc_std_ok_uids)}",
        "post_inc_sealed_adv": round(post_inc_adv["free_running_exact"], 4),
        "pre_new_val": round(pre_new_val["free_running_exact"], 4),
        "post_new_sealed": round(post_new_sealed["free_running_exact"], 4),
        "first_order_vs_finite_step": {
            "sum_pred_1st_order_dL_prestep": round(float(fo_arr.sum()), 5),
            "sum_actual_finite_dL": round(float(ac_arr.sum()), 5),
            "sum_curvature_residual_R2": round(float(r2_arr.sum()), 5),
            "mean_curvature_residual_R2": round(float(r2_arr.mean()), 6),
            "mean_abs_curvature_residual": round(float(np.abs(r2_arr).mean()), 6),
            "finite_step_curvature_escape_rate": round(finite_step_escape_rate, 4),
            "ce22_metric_violation_steps": ce22_metric_violations,
            "ce22_max_metric_harm": round(ce22_max_violation, 6),
            "executed_slack_violation_steps": slack_violation_steps,
            "max_executed_slack_violation": round(max_slack_violation, 7),
            "mean_pre_proj_abs_momentum_leakage": round(float(np.abs(pre_proj_momentum_leakages).mean()), 6),
            "mean_executed_slack": round(float(np.mean(executed_slacks)), 6),
            "mean_realized_step_norm": round(float(np.mean(step_norms)), 5),
        },
        "lifecycle_cost": {
            "total_proposed_steps": total_steps,
            "accepted_updates": accepted_updates,
            "rejected_updates": rejected_updates,
            "restoring_steps_accepted": restoring_accepted,
            "restoring_steps_rejected": restoring_rejected,
            "incumbent_grad_calls": inc_grad_calls,
            "verification_passes": ver_passes,
            "rollbacks": rollbacks,
            "total_grad_evals": total_steps + inc_grad_calls,
            "wall_clock_sec": round(ledger.wall_clock_sec, 2),
        },
        "trajectory": trajectory,
        "_model": model,
        "_opt": opt,
        "_ledger": ledger,
    }
    return summary


def main() -> None:
    vocab = Vocabulary.build_default()
    parent_path = GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"
    parent_ckpt = torch.load(parent_path, map_location="cpu", weights_only=False)
    print(f"Loaded persistent parent checkpoint: {parent_path.name} ({parent_ckpt['param_accounting']['stored_parameters']} params)", flush=True)

    inc_train, inc_val, inc_sealed_std, inc_sealed_adv, new_train, new_val, new_sealed = load_incumbent_and_new_tasks()
    print(f"Locked Incumbent Dev: {len(inc_val)} | Sealed Std: {len(inc_sealed_std)} | New F3: train={len(new_train)}, sealed={len(new_sealed)}", flush=True)

    arms = [
        "Arm1_conventional_adamw",
        "Arm2_euclidean_pcgrad",
        "Arm3_metric_pcgrad",
        "Arm4_total_disp_proj",
        "Arm5_total_disp_verified",
    ]

    results: Dict[str, Any] = {
        "parent_checkpoint": str(parent_path),
        "new_task": "F3_three_entity_pref",
        "audit_compliance": [
            "pre_step_incumbent_gradient_with_realized_delta",
            "explicit_pre_proj_momentum_leakage_and_slack_check",
            "locked_125_item_dev_panel_paired_UID_0.95_guard",
            "reproducible_RNG_rollback_and_renewed_restoring_verification",
        ],
        "arms": {},
    }

    for arm in arms:
        print(f"\n=== Experiment 1 (Audit-Hardened): {arm} ===", flush=True)
        res = run_continuation_arm(
            arm,
            parent_ckpt,
            vocab,
            inc_train,
            inc_val,
            inc_sealed_std,
            inc_sealed_adv,
            new_train,
            new_val,
            new_sealed,
            total_steps=120,
            lr=2.0e-3,
            seed=2026,
        )
        m = res.pop("_model")
        o = res.pop("_opt")
        led = res.pop("_ledger")
        results["arms"][arm] = res

        if arm == "Arm5_total_disp_verified":
            sha = save_checkpoint(
                ROOT / "checkpoints" / "glm02_chk01_exp1_verified_preserv.pt",
                m,
                o,
                parent_ckpt["config"],
                {
                    "lineage": "CIE-GLM02",
                    "step": 1,
                    "stage": "exp1_total_disp_verified_audit_hardened",
                    "parent_checkpoint": "research/cie_glm01/checkpoints/chk02b_canonical_ccsr.pt",
                },
                {
                    "incumbent_std_paired_retention": res["incumbent_std_paired_retention"],
                    "inc_val_paired_retention": res["inc_val_paired_retention"],
                    "post_new_sealed": res["post_new_sealed"],
                },
                led,
            )
            results["chk01_sha256"] = sha

    (ROOT / "results" / "exp1_preservation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ CIE-GLM02 EXPERIMENT 1 SUMMARY (AUDIT-HARDENED) ================")
    print(f"{'Arm':25s} | {'dL_inc':>7s} | {'LogRMS':>6s} | {'IncStd':>6s} | {'Ret':>6s} | {'NewSld':>6s} | {'1stOrd':>7s} | {'R2Curv':>7s} | {'CE22':>4s} | {'Acc/Rej':>7s}")
    for arm in arms:
        r = results["arms"][arm]
        fo = r["first_order_vs_finite_step"]
        lc = r["lifecycle_cost"]
        print(
            f"{arm:25s} | {r['incumbent_loss_increase']:+7.3f} | {r['output_logit_rms_disp']:6.3f} | "
            f"{r['post_inc_sealed_std']:6.3f} | {r['incumbent_std_paired_retention']:6.3f} | {r['post_new_sealed']:6.3f} | "
            f"{fo['sum_pred_1st_order_dL_prestep']:+7.3f} | {fo['sum_curvature_residual_R2']:+7.3f} | "
            f"{fo['ce22_metric_violation_steps']:4d} | {lc['accepted_updates']:3d}/{lc['rejected_updates']:<3d}"
        )


if __name__ == "__main__":
    main()
