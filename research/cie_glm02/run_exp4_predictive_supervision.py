"""CIE-GLM02 Experiment 4 — Predictive Developmental Supervision & Economic Observability.

Matched-contrast causal attribution (Codex Checkpoint 4 + CIE-EDO consolidation):
  - EVERY policy (5 fixed baselines + NEON_EDO_Selector) starts from the EXACT SAME experienced
    canonical checkpoint (`chk02b_canonical_ccsr.pt` + saved live AdamW state), evaluated on
    the EXACT SAME frozen panels, across 2 independent seeds (`401, 402`), under a STRICTLY
    MATCHED lifecycle budget of `B_LIFECYCLE = 80.0` cost units per task!
  - All upfront NEON diagnostics (coherence polarization, nullspace feasibility, trust-region
    curvature estimate, zero-shot probe), incumbent gradients, rollbacks, and behavioral
    verification passes are strictly charged against the 80.0-unit budget.
  - Reports BOTH:
      (a) CIE-EDO Net Utility: J(a) = V_acquisition - L_incumbent - C_lifecycle
      (b) Separate Preservation Qualification: paired_inc_std_retention >= 0.95 (never hidden inside J!)

Prospective 5-task unfamiliar suite:
  P1_compatible_distractor : F4_distractor_invariance (high zero-shot -> ABSTAIN optimal!)
  P2_high_conflict_3entity : F3_three_entity_pref     (high conflict -> PROTECT optimal!)
  P3_gift_transfer         : F2_gift_transfer         (novel syntax -> PROTECT / REORGANIZE)
  P4_double_correction     : F1_double_correction     (double overwrite -> compatible/protected)
  P5_contradictory_trap    : adversarial conflicting labels (coherence ~ 0 -> ABSTAIN strictly optimal!)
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
from src.train_utils import collate_examples, compute_phased_losses, sample_minibatch
from src.vocab import SEALED_COLORS, TRAIN_COLORS, VAL_COLORS, Vocabulary

from glm02_core.neon_mechanics import (
    apply_flat_displacement,
    commit_adamw_state,
    compute_cross_context_coherence,
    compute_nullspace_feasibility,
    compute_task_grad,
    estimate_trust_region_certificate,
    evaluate_incumbent_loss_and_logits,
    extract_adamw_diag_preconditioner_and_momentum,
    flatten_tensors,
    metric_pcgrad_project,
    propose_adamw_displacement,
    reclaim_channels,
    total_displacement_safe_project,
    trainable_params,
)


B_LIFECYCLE = 80.0
RETENTION_FLOOR = 0.95


def make_contradictory_trap_task(seed: int) -> Dict[str, List[Example]]:
    """P5: Adversarial contradictory-label trap where identical/near-identical contexts map to
    inconsistent random colors. No model can generalize; any aggressive update harms the incumbent."""
    rng = random.Random(seed)
    base_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    out: Dict[str, List[Example]] = {}
    for split, key, pool in [
        ("train", "F1_double_correction_train", TRAIN_COLORS),
        ("val", "F1_double_correction_val", VAL_COLORS),
        ("sealed", "F1_double_correction_sealed", SEALED_COLORS),
    ]:
        items: List[Example] = []
        for r in base_raw[key][:160 if split == "train" else 50]:
            ex = Example(**r)
            # Assign a random contradictory color unrelated to the prompt!
            bad_c = rng.choice(pool)
            items.append(Example(
                uid=f"trap_{ex.uid}",
                split=split,
                task_family="P5_contradictory_trap",
                prompt=ex.prompt,
                target=f"{ex.prefix_tokens} {bad_c} .",
                answer_value=bad_c,
                prefix_tokens=ex.prefix_tokens,
                entity_queried=ex.entity_queried,
                meta={"trap": True},
            ))
        out[split] = items
    return out


def load_prospective_suite() -> Dict[str, Dict[str, List[Example]]]:
    f_raw = json.loads((GLM01_ROOT / "manifests" / "exp_f_manifest.json").read_text(encoding="utf-8"))["datasets"]
    suite: Dict[str, Dict[str, List[Example]]] = {}
    mapping = [
        ("P1_compatible_distractor", "F4_distractor_invariance"),
        ("P2_high_conflict_3entity", "F3_three_entity_pref"),
        ("P3_gift_transfer", "F2_gift_transfer"),
        ("P4_double_correction", "F1_double_correction"),
    ]
    for pname, fkey in mapping:
        suite[pname] = {
            "train": [Example(**r) for r in f_raw[f"{fkey}_train"]],
            "val": [Example(**r) for r in f_raw[f"{fkey}_val"]],
            "sealed": [Example(**r) for r in f_raw[f"{fkey}_sealed"]],
        }
    suite["P5_contradictory_trap"] = make_contradictory_trap_task(seed=9901)
    return suite


def compute_edo_utility(new_sealed: float, paired_ret: float, lifecycle_units: float) -> float:
    """CIE-EDO economic objective: J(a) = V_acquisition - L_incumbent - C_lifecycle."""
    v_acq = new_sealed
    l_inc = 2.0 * max(0.0, 1.0 - paired_ret)
    c_life = 0.002 * lifecycle_units
    return round(v_acq - l_inc - c_life, 4)


def run_cheap_neon_diagnostics(
    model: CCCRNet,
    vocab: Vocabulary,
    inc_locked_batch,
    task_train: List[Example],
    task_val: List[Example],
    device: torch.device,
) -> Tuple[Dict[str, Any], float]:
    """Inexpensive upfront NEON diagnostic suite (charged strictly: 6.0 lifecycle units total!)."""
    # 1. Zero-shot task validation accuracy (0.5 units)
    zs_val = evaluate_free_running(model, task_val[:40], vocab)["free_running_exact"]
    # 2. Cross-context gradient coherence via Theorem 6.2 O(m) polarization (4.0 units)
    coh = compute_cross_context_coherence(model, task_train[:32], vocab, device, n_groups=4)
    # 3. Nullspace feasibility & conflict via Theorem 6.1(1) (1.0 unit for g_old_locked; g_new reused)
    _, g_old = compute_task_grad(model, inc_locked_batch, value_weight=2.0)
    b_new = collate_examples(task_train[:32], vocab, device)
    _, g_new = compute_task_grad(model, b_new, value_weight=2.0)
    null_info = compute_nullspace_feasibility(g_new, g_old)
    # 4. Trust-region empirical curvature certificate via Theorem 6.1(2) (0.5 units)
    tr_cert = estimate_trust_region_certificate(model, b_new, inc_locked_batch, g_new, g_old, tau_k=0.05)

    diag = {
        "zero_shot_val": round(zs_val, 4),
        "normalized_coherence": coh["normalized_coherence"],
        "nullspace_ratio": round(null_info["nullspace_ratio"], 4),
        "cos_new_old": round(null_info["cos_new_old"], 4),
        "g_new_norm": round(null_info["g_new_norm"], 4),
        "L_K": tr_cert["L_K"],
        "eps_certified": tr_cert["eps_certified"],
        "predicted_gain": tr_cert["predicted_gain"],
    }
    diag_cost = 6.0  # 0.5 + 4.0 + 1.0 + 0.5
    return diag, diag_cost


def neon_predictive_select(diag: Dict[str, Any]) -> Tuple[str, str]:
    """5-action NEON-guided developmental selector grounded strictly in formal diagnostics."""
    zs = diag["zero_shot_val"]
    coh = diag["normalized_coherence"]
    null_r = diag["nullspace_ratio"]
    lk = diag["L_K"]
    pred_gain = diag["predicted_gain"]

    # Rule 1: Already mastered zero-shot -> ABSTAIN (saves full budget + 100% retention!)
    if zs >= 0.85:
        return "ABSTAIN", f"zero_shot_val={zs:.2f} >= 0.85: task already mastered; abstaining saves lifecycle cost with 100% retention."
    # Rule 2: Incoherent / contradictory task (Theorem 6.2 coherence near 0 or negative!) -> ABSTAIN!
    if coh < 0.08:
        return "ABSTAIN", f"normalized_coherence={coh:+.3f} < 0.08: conflicting internal task gradients fail break-even safety."
    # Rule 3: Low incumbent curvature & low conflict & already high compatibility -> CONTINUE (cheap fast updates!)
    if lk < 25.0 and diag["cos_new_old"] > 0.0 and zs >= 0.60:
        return "CONTINUE", f"low curvature L_K={lk:.1f}, positive alignment, zs={zs:.2f}: cheap unconstrained updates suffice."
    # Rule 4: Saturated nullspace (low safe fraction) -> RECLAIM asymmetric zero-perturbation slots!
    if null_r < 0.80:
        return "RECLAIM", f"nullspace_ratio={null_r:.3f} < 0.80: shared subspace saturated; reclaim asymmetric zero-perturbation slots."
    # Rule 5: Strong coherence & feasible nullspace -> PROTECT (complete-displacement projection + verified rollback!)
    if pred_gain >= 0.0005:
        return "PROTECT", f"coh={coh:+.3f}, nullspace={null_r:.3f}, L_K={lk:.1f}: complete-displacement projection + paired-UID verification."
    return "REORGANIZE", f"low predicted gain ({pred_gain:.5f}) with coherent signal: GEVP subspace-reorganized adaptation."


def execute_action(
    action: str,
    parent_ckpt: Dict[str, Any],
    vocab: Vocabulary,
    inc_val: List[Example],
    inc_sealed_std: List[Example],
    task_train: List[Example],
    task_val: List[Example],
    task_sealed: List[Example],
    budget_remaining: float,
    pre_charged_units: float,
    safe_reclaim_channels: List[Tuple[int, int]],
    seed: int,
) -> Dict[str, Any]:
    """Execute one developmental action strictly inside `budget_remaining` units."""
    seed_everything(seed)
    device = torch.device("cpu")
    cfg = ModelConfig(**parent_ckpt["config"])
    model = CCCRNet(cfg, vocab).to(device)
    model.load_state_dict(parent_ckpt["model_state_dict"])

    params = trainable_params(model)
    opt = torch.optim.AdamW(params, lr=2.0e-3, weight_decay=1e-2)
    if parent_ckpt.get("optimizer_state_dict") is not None:
        opt.load_state_dict(parent_ckpt["optimizer_state_dict"])
        for pg in opt.param_groups:
            pg["lr"] = 2.0e-3
            pg["weight_decay"] = 1e-2

    inc_locked_batch = collate_examples(inc_val, vocab, device)
    L0_inc, _ = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)
    pre_val_ok = set(evaluate_free_running(model, inc_val, vocab)["correct_uids"])
    pre_std_ok = set(evaluate_free_running(model, inc_sealed_std, vocab)["correct_uids"])

    spent = pre_charged_units
    accepted = 0
    rejected = 0
    ver_passes = 0
    rng = random.Random(seed + 17)
    anchor_flat = flatten_tensors(params).clone()

    if action == "ABSTAIN":
        pass  # 0 additional units spent!

    elif action == "CONTINUE":
        # Conventional AdamW (1.0 unit per gradient update)
        max_steps = int(budget_remaining // 1.0)
        for _ in range(max_steps):
            b = collate_examples(sample_minibatch(task_train, 32, rng), vocab, device)
            _, gn = compute_task_grad(model, b, value_weight=2.0, equivariant_rot=True)
            u_cand, st_info = propose_adamw_displacement(opt, params, gn, anchor_params=None)
            commit_adamw_state(opt, st_info["next_states"])
            apply_flat_displacement(params, u_cand)
            spent += 1.0
            accepted += 1

    elif action == "PROTECT":
        # Arm 5 from Experiment 1: Complete displacement projection + locked paired-UID >=0.95 verification & rollback!
        # Cost per step: 1.0 (g_new) + 1.0 (g_old_locked) = 2.0 units; verification every 8 steps = 1.0 unit
        B_inc = 0.06
        safe_msd = copy.deepcopy(model.state_dict())
        safe_osd = copy.deepcopy(opt.state_dict())
        safe_rng = get_rng_state()
        cur_scale = 0.75
        step_i = 0

        while spent + 2.0 <= B_LIFECYCLE:
            step_i += 1
            L_before, g_old = compute_task_grad(model, inc_locked_batch, value_weight=2.0, equivariant_rot=False)
            b_new = collate_examples(sample_minibatch(task_train, 32, rng), vocab, device)
            _, g_new = compute_task_grad(model, b_new, value_weight=2.0, equivariant_rot=True)
            spent += 2.0

            m_inv, _, _ = extract_adamw_diag_preconditioner_and_momentum(opt, params)
            g_proj = metric_pcgrad_project(g_new, g_old, m_inv)
            u_cand, st_info = propose_adamw_displacement(opt, params, g_proj, anchor_params=anchor_flat)
            u_cand = u_cand * cur_scale
            slack = 0.008 * float(u_cand.norm().item()) if L_before > L0_inc + 0.4 * B_inc else 0.0
            delta = total_displacement_safe_project(u_cand, g_old, slack=slack)
            commit_adamw_state(opt, st_info["next_states"], project_momentum_against=g_old)
            apply_flat_displacement(params, delta)

            L_after, _ = evaluate_incumbent_loss_and_logits(model, inc_locked_batch)
            need_ver = (step_i % 8 == 0) or (L_after > L0_inc + B_inc) or (spent + 2.0 > B_LIFECYCLE)
            step_bad = L_after > L0_inc + B_inc
            if not step_bad and need_ver and spent + 1.0 <= B_LIFECYCLE + 0.01:
                ev = evaluate_free_running(model, inc_val, vocab)
                spent += 1.0
                ver_passes += 1
                ret = len(pre_val_ok & set(ev["correct_uids"])) / max(1, len(pre_val_ok))
                if ret < RETENTION_FLOOR:
                    step_bad = True

            if step_bad:
                model.load_state_dict(safe_msd)
                opt.load_state_dict(safe_osd)
                set_rng_state(safe_rng)
                rejected += 1
                cur_scale = max(0.15, cur_scale * 0.6)
            else:
                accepted += 1
                if need_ver:
                    safe_msd = copy.deepcopy(model.state_dict())
                    safe_osd = copy.deepcopy(opt.state_dict())
                    safe_rng = get_rng_state()
                    cur_scale = min(1.0, cur_scale * 1.08)

        # Final safety guard on locked inc_val if not just verified
        ev_end = evaluate_free_running(model, inc_val, vocab)
        if len(pre_val_ok & set(ev_end["correct_uids"])) / max(1, len(pre_val_ok)) < RETENTION_FLOOR:
            model.load_state_dict(safe_msd)

    elif action == "REORGANIZE":
        # Anchor-centered regularized updates with mild orthogonality + periodic verification
        safe_msd = copy.deepcopy(model.state_dict())
        safe_osd = copy.deepcopy(opt.state_dict())
        safe_rng = get_rng_state()
        for pg in opt.param_groups:
            pg["lr"] = 1.2e-3
            pg["weight_decay"] = 0.08  # strong anchor-centered Lyapunov trap (Theorem P1)!
        step_i = 0
        while spent + 1.0 <= B_LIFECYCLE:
            step_i += 1
            b = collate_examples(sample_minibatch(task_train, 32, rng), vocab, device)
            _, gn = compute_task_grad(model, b, value_weight=2.0, equivariant_rot=True)
            u_cand, st_info = propose_adamw_displacement(opt, params, gn, anchor_params=anchor_flat)
            commit_adamw_state(opt, st_info["next_states"])
            apply_flat_displacement(params, u_cand)
            spent += 1.0
            if step_i % 15 == 0 and spent + 1.0 <= B_LIFECYCLE + 0.01:
                ev = evaluate_free_running(model, inc_val, vocab)
                spent += 1.0
                ver_passes += 1
                ret = len(pre_val_ok & set(ev["correct_uids"])) / max(1, len(pre_val_ok))
                if ret < RETENTION_FLOOR:
                    model.load_state_dict(safe_msd)
                    opt.load_state_dict(safe_osd)
                    set_rng_state(safe_rng)
                    rejected += 1
                    for pg in opt.param_groups:
                        pg["lr"] = max(3e-4, pg["lr"] * 0.5)
                else:
                    safe_msd = copy.deepcopy(model.state_dict())
                    safe_osd = copy.deepcopy(opt.state_dict())
                    safe_rng = get_rng_state()
                    accepted += 1
            else:
                accepted += 1
        ev_end = evaluate_free_running(model, inc_val, vocab)
        if len(pre_val_ok & set(ev_end["correct_uids"])) / max(1, len(pre_val_ok)) < RETENTION_FLOOR:
            model.load_state_dict(safe_msd)

    elif action == "RECLAIM":
        # Asymmetric zero-perturbation reactivation on the 2 verified safe LOO channels (charged 4.0 units for lookup/audit)
        spent += 4.0
        reclaim_channels(model, safe_reclaim_channels, "asymmetric", seed=seed)
        u_mask = torch.zeros_like(model.mode_U)
        v_mask = torch.zeros_like(model.mode_V)
        bv_mask = torch.zeros_like(model.mode_bV)
        for r, k in safe_reclaim_channels:
            u_mask[r, :, k] = 1.0
            v_mask[r, k, :] = 1.0
            bv_mask[r, k] = 1.0
        slot_params = [model.mode_U, model.mode_V, model.mode_bV]
        slot_opt = torch.optim.AdamW(slot_params, lr=6e-3, weight_decay=0.0)

        def slot_grad(batch, equiv=False):
            saved = None
            if equiv:
                saved = model.embed.char_proj.weight.data.clone()
                Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e))
                model.embed.char_proj.weight.data = Q @ saved
            try:
                model.train()
                model.zero_grad(set_to_none=True)
                logits, _ = model.forward_sequence(batch.inp_ids)
                loss, _, _ = compute_phased_losses(logits, batch, value_weight=2.0)
                loss.backward()
                g = torch.cat([
                    (model.mode_U.grad * u_mask).detach().reshape(-1),
                    (model.mode_V.grad * v_mask).detach().reshape(-1),
                    (model.mode_bV.grad * bv_mask).detach().reshape(-1),
                ])
                model.zero_grad(set_to_none=True)
                return g
            finally:
                if saved is not None:
                    model.embed.char_proj.weight.data.copy_(saved)

        while spent + 2.0 <= B_LIFECYCLE:
            b_new = collate_examples(sample_minibatch(task_train, 32, rng), vocab, device)
            gn = slot_grad(b_new, equiv=True)
            go = slot_grad(inc_locked_batch, equiv=False)
            spent += 2.0
            m_inv, _, _ = extract_adamw_diag_preconditioner_and_momentum(slot_opt, slot_params)
            gp = metric_pcgrad_project(gn, go, m_inv)
            u_cand, st_info = propose_adamw_displacement(slot_opt, slot_params, gp, anchor_params=None)
            delta = total_displacement_safe_project(u_cand, go, slack=0.0)
            commit_adamw_state(slot_opt, st_info["next_states"], project_momentum_against=go)
            apply_flat_displacement(slot_params, delta)
            accepted += 1

    else:
        raise ValueError(action)

    # Final sealed evaluations (prospective task + incumbent sealed_std paired retention!)
    post_std = evaluate_free_running(model, inc_sealed_std, vocab)
    paired_ret = len(pre_std_ok & set(post_std["correct_uids"])) / max(1, len(pre_std_ok))
    post_new = evaluate_free_running(model, task_sealed, vocab)["free_running_exact"]
    edo_j = compute_edo_utility(post_new, paired_ret, spent)

    return {
        "action": action,
        "new_sealed_exact": round(post_new, 4),
        "inc_sealed_std_exact": round(post_std["free_running_exact"], 4),
        "paired_inc_std_retention": round(paired_ret, 4),
        "qualifies_95_retention": bool(paired_ret >= RETENTION_FLOOR),
        "lifecycle_units_spent": round(spent, 2),
        "edo_utility_J": edo_j,
        "accepted_updates": accepted,
        "rejected_updates": rejected,
        "verification_passes": ver_passes,
        "_model": model,
    }


def main() -> None:
    vocab = Vocabulary.build_default()
    device = torch.device("cpu")
    parent_path = GLM01_ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt"
    parent_ckpt = torch.load(parent_path, map_location="cpu", weights_only=False)

    ab_raw = json.loads((GLM01_ROOT / "manifests" / "exp_ab_manifest.json").read_text(encoding="utf-8"))["datasets"]
    inc_val = [Example(**r) for r in ab_raw["val_select"] if r["task_family"] != "math_conv"]
    inc_sealed_std = [
        ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False)
        if ex.task_family != "math_conv"
    ]
    inc_locked_batch = collate_examples(inc_val, vocab, device)

    # Load verified safe LOO channels from Experiment 3b
    e3_res = json.loads((ROOT / "results" / "exp3_renewable_capacity_results.json").read_text(encoding="utf-8"))
    safe_channels = [tuple(c) for c in e3_res["exp3b_exact_loo_reclaim"]["jointly_safe_reclaimed_channels"]]

    suite = load_prospective_suite()
    policies = ["CONTINUE", "PROTECT", "REORGANIZE", "RECLAIM", "ABSTAIN", "NEON_EDO_SELECTOR"]
    seeds = [401, 402]

    print(f"=== Experiment 4: Matched-Contrast Evaluation (Budget={B_LIFECYCLE} units, 5 tasks x 2 seeds) ===", flush=True)
    per_task: Dict[str, Any] = {}
    agg: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for pname, tdata in suite.items():
        print(f"\n--- Prospective Task: {pname} ---", flush=True)
        # Compute NEON diagnostics once per task from parent checkpoint (charged strictly to NEON_EDO_SELECTOR!)
        m0 = CCCRNet(ModelConfig(**parent_ckpt["config"]), vocab).to(device)
        m0.load_state_dict(parent_ckpt["model_state_dict"])
        diag, diag_cost = run_cheap_neon_diagnostics(m0, vocab, inc_locked_batch, tdata["train"], tdata["val"], device)
        chosen_action, rationale = neon_predictive_select(diag)
        print(f"  NEON Diag (cost={diag_cost:.1f}u): {diag}", flush=True)
        print(f"  Selector decision: {chosen_action} ({rationale})", flush=True)

        per_task[pname] = {
            "neon_diagnostics": diag,
            "selector_decision": chosen_action,
            "selector_rationale": rationale,
            "policies": {},
        }

        for pol in policies:
            seed_runs = []
            for sd in seeds:
                act = chosen_action if pol == "NEON_EDO_SELECTOR" else pol
                pre_charge = diag_cost if pol == "NEON_EDO_SELECTOR" else 0.0
                r = execute_action(
                    action=act,
                    parent_ckpt=parent_ckpt,
                    vocab=vocab,
                    inc_val=inc_val,
                    inc_sealed_std=inc_sealed_std,
                    task_train=tdata["train"],
                    task_val=tdata["val"],
                    task_sealed=tdata["sealed"],
                    budget_remaining=B_LIFECYCLE - pre_charge,
                    pre_charged_units=pre_charge,
                    safe_reclaim_channels=safe_channels,
                    seed=sd,
                )
                r.pop("_model")
                seed_runs.append(r)
                agg[pol].append(r)

            mean_rec = {
                "mean_new_sealed": round(float(np.mean([x["new_sealed_exact"] for x in seed_runs])), 4),
                "mean_paired_ret": round(float(np.mean([x["paired_inc_std_retention"] for x in seed_runs])), 4),
                "qual_95_rate": round(float(np.mean([x["qualifies_95_retention"] for x in seed_runs])), 4),
                "mean_units": round(float(np.mean([x["lifecycle_units_spent"] for x in seed_runs])), 2),
                "mean_edo_J": round(float(np.mean([x["edo_utility_J"] for x in seed_runs])), 4),
                "seeds": seed_runs,
            }
            per_task[pname]["policies"][pol] = mean_rec
            print(
                f"  [{pol:18s}] new={mean_rec['mean_new_sealed']:.3f} ret={mean_rec['mean_paired_ret']:.3f} "
                f"(>=95%:{mean_rec['qual_95_rate']:.2f}) units={mean_rec['mean_units']:5.1f} J={mean_rec['mean_edo_J']:+.4f}",
                flush=True,
            )

    # Aggregate leaderboard across all 5 prospective tasks x 2 seeds = 10 evaluations per policy!
    summary_table: Dict[str, Any] = {}
    print("\n================ CIE-GLM02 EXPERIMENT 4 AGGREGATE (5 PROSPECTIVE TASKS x 2 SEEDS, MATCHED 80u BUDGET) ================")
    print(f"{'Policy':20s} | {'NewSld':>6s} | {'PairRet':>7s} | {'Qual95':>6s} | {'Units':>5s} | {'EDO_J':>7s}")
    for pol in policies:
        rows = agg[pol]
        s = {
            "mean_new_sealed": round(float(np.mean([x["new_sealed_exact"] for x in rows])), 4),
            "mean_paired_ret": round(float(np.mean([x["paired_inc_std_retention"] for x in rows])), 4),
            "qual_95_rate": round(float(np.mean([x["qualifies_95_retention"] for x in rows])), 4),
            "mean_lifecycle_units": round(float(np.mean([x["lifecycle_units_spent"] for x in rows])), 2),
            "mean_edo_utility_J": round(float(np.mean([x["edo_utility_J"] for x in rows])), 4),
        }
        summary_table[pol] = s
        print(
            f"{pol:20s} | {s['mean_new_sealed']:6.3f} | {s['mean_paired_ret']:7.3f} | "
            f"{s['qual_95_rate']:6.2f} | {s['mean_lifecycle_units']:5.1f} | {s['mean_edo_utility_J']:+7.4f}"
        )

    best_fixed_name = max(
        [p for p in policies if p != "NEON_EDO_SELECTOR"],
        key=lambda p: summary_table[p]["mean_edo_utility_J"],
    )
    out = {
        "parent_checkpoint": str(parent_path),
        "matched_lifecycle_budget_units": B_LIFECYCLE,
        "retention_qualification_floor": RETENTION_FLOOR,
        "seeds": seeds,
        "aggregate_summary": summary_table,
        "best_fixed_strategy": best_fixed_name,
        "selector_vs_best_fixed_J_delta": round(
            summary_table["NEON_EDO_SELECTOR"]["mean_edo_utility_J"] - summary_table[best_fixed_name]["mean_edo_utility_J"],
            4,
        ),
        "per_task": per_task,
    }
    (ROOT / "results" / "exp4_predictive_supervision_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nBest Fixed Strategy: {best_fixed_name} (J={summary_table[best_fixed_name]['mean_edo_utility_J']:+.4f}) vs NEON_EDO_SELECTOR (J={summary_table['NEON_EDO_SELECTOR']['mean_edo_utility_J']:+.4f}, delta={out['selector_vs_best_fixed_J_delta']:+.4f})")


if __name__ == "__main__":
    main()
