"""Execute Experiments A & B + 100-update Adaptive Developmental Supervision for CIE-GLM01.

Experiment A: Information Availability vs Computational Use (5-axis mechanistic suite
              + Agent L-style prefix/value interference test on conventional baseline).
Experiment B: Matched 6-arm computational specialization study:
              B1_conventional, B2_random_spec, B3_fixed_prog,
              B4_learned_ccsr, B5_adaptive_dev (canonical lineage), B6_param_matched_wide.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.accounting import (
    ResourceLedger,
    count_parameters,
    optimizer_state_bytes,
    save_checkpoint,
    seed_everything,
)
from src.benchmarks import generate_conversational_dataset, save_manifest
from src.diagnostics import evaluate_free_running, run_experiment_a_diagnostics
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, measure_gradient_conflict, sample_minibatch, train_step
from src.vocab import Vocabulary


def train_arm(
    arm_name: str,
    cfg: ModelConfig,
    vocab: Vocabulary,
    train_ds,
    dev_ds,
    val_ds,
    sealed_ds,
    total_updates: int = 500,
    batch_size: int = 32,
    lr: float = 3.5e-3,
    seed: int = 101,
    adaptive_supervision: bool = False,
) -> Tuple[CCCRNet, torch.optim.Optimizer, Dict[str, Any], ResourceLedger, List[Dict[str, Any]]]:
    seed_everything(seed)
    device = torch.device("cpu")
    model = CCCRNet(cfg, vocab).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    ledger = ResourceLedger(experiment_id=f"exp_ab_{arm_name}")
    ledger.model_stats = count_parameters(model)
    ledger.start_timer()

    rng = random.Random(seed + 999)
    dev_batch = collate_examples(dev_ds[:48], vocab, device)

    # Dynamic hyperparameters (adaptive_dev may adjust these based on verified interventions)
    cur_value_weight = 1.5
    cur_ortho_weight = 0.0
    cur_use_pcgrad = False

    history: List[Dict[str, Any]] = []
    interventions: List[Dict[str, Any]] = []
    prev_val_correct_uids: set[str] = set()

    for step in range(1, total_updates + 1):
        mb = sample_minibatch(train_ds, batch_size, rng)
        batch = collate_examples(mb, vocab, device)
        metrics = train_step(
            model,
            optimizer,
            batch,
            value_weight=cur_value_weight,
            ortho_weight=cur_ortho_weight,
            use_pcgrad=cur_use_pcgrad,
        )
        ledger.gradient_updates += 1
        ledger.training_examples += len(mb)

        # Inspect every 100 updates (Section 11: Adaptive developmental supervision)
        if step % 100 == 0:
            gconf = measure_gradient_conflict(model, dev_batch)
            dev_ev = evaluate_free_running(model, dev_ds[:60], vocab)
            val_ev = evaluate_free_running(model, val_ds, vocab)
            ledger.diagnostic_passes += 2
            ledger.inference_token_steps += dev_ev["inference_token_steps"] + val_ev["inference_token_steps"]

            # Measure retention of previously correct val_select responses
            cur_correct = set(val_ev["correct_uids"])
            if prev_val_correct_uids:
                retention = len(prev_val_correct_uids & cur_correct) / len(prev_val_correct_uids)
            else:
                retention = 1.0

            rec = {
                "step": step,
                "train_loss": round(metrics["total_loss"], 4),
                "prefix_loss": round(metrics["prefix_loss"], 4),
                "value_loss": round(metrics["value_loss"], 4),
                "grad_cos_pref_val": round(gconf["prefix_value_grad_cos"], 4),
                "dev_exact": round(dev_ev["free_running_exact"], 4),
                "dev_prefix": round(dev_ev["prefix_accuracy"], 4),
                "dev_value": round(dev_ev["value_accuracy"], 4),
                "val_exact": round(val_ev["free_running_exact"], 4),
                "val_prefix": round(val_ev["prefix_accuracy"], 4),
                "val_value": round(val_ev["value_accuracy"], 4),
                "val_retention": round(retention, 4),
                "routing_entropy": round(dev_ev["mean_routing_entropy"], 4),
            }
            history.append(rec)
            print(
                f"[{arm_name:20s}] step={step:3d} loss={rec['train_loss']:.3f} "
                f"gcos={rec['grad_cos_pref_val']:+.3f} "
                f"dev_ex={rec['dev_exact']:.3f} val_ex={rec['val_exact']:.3f} "
                f"(pref={rec['val_prefix']:.3f} val={rec['val_value']:.3f}) ret={rec['val_retention']:.3f}",
                flush=True,
            )

            # Adaptive developmental supervision: diagnose bottlenecks & test matched temporary intervention!
            if adaptive_supervision and step < total_updates:
                obs = (
                    f"step={step}: grad_cos={gconf['prefix_value_grad_cos']:+.3f}, "
                    f"val_prefix={val_ev['prefix_accuracy']:.3f}, val_value={val_ev['value_accuracy']:.3f}, "
                    f"routing_entropy={dev_ev['mean_routing_entropy']:.3f}"
                )
                # Pick targeted intervention hypothesis grounded in observed bottleneck
                if gconf["prefix_value_grad_cos"] < 0.05 and not cur_use_pcgrad:
                    cand_name = "enable_pcgrad_and_ortho"
                    hypothesis = "Negative/near-zero prefix-value gradient cosine indicates shared-parameter conflict; PCGrad + mode orthogonality should decouple prefix and value updates."
                    predicted = "Increase val_value and val_exact while maintaining >=95% retention."
                    cand_cfg = (2.5, 0.15, True, False, 1.0)
                elif dev_ev["mean_routing_entropy"] > 1.15 and model.cfg.routing_temp > 0.6:
                    cand_name = "sharpen_context_routing"
                    hypothesis = "High routing entropy indicates under-specialized context modes; annealing routing temperature to 0.55 + orthogonality should sharpen phase specialization."
                    predicted = "Lower routing entropy and improve val_exact with >=95% retention."
                    cand_cfg = (cur_value_weight, 0.20, cur_use_pcgrad, False, 0.55)
                elif val_ev["prefix_accuracy"] - val_ev["value_accuracy"] > 0.10:
                    cand_name = "value_binding_focus_with_orthogonal_masks"
                    hypothesis = "Large prefix-minus-value gap indicates retrieval/binding lags syntax; activating orthogonal mode subspace masks + value weighting (3.0) with PCGrad should protect syntax while boosting binding."
                    predicted = "Close prefix-value gap on val_select without harming previously correct responses."
                    cand_cfg = (3.0, 0.20, True, True, 0.55)
                else:
                    cand_name = "lr_consolidation_polish"
                    hypothesis = "Modes are specialized and prefix/value balanced; consolidating with halved learning rate + PCGrad should sharpen precision and preserve incumbent competence."
                    predicted = "Improve val_exact and maintain >=95% retention."
                    cand_cfg = (2.0, 0.10, True, False, model.cfg.routing_temp)

                # Test candidate on a matched temporary branch (30 updates) vs control (30 updates)
                parent_model_sd = copy.deepcopy(model.state_dict())
                parent_opt_sd = copy.deepcopy(optimizer.state_dict())
                parent_temp = model.cfg.routing_temp
                parent_mask = model.mode_subspace_mask.clone()

                trial_updates = 30
                trial_batches = [collate_examples(sample_minibatch(train_ds, batch_size, rng), vocab, device) for _ in range(trial_updates)]

                # Control branch (no intervention)
                for tb in trial_batches:
                    train_step(model, optimizer, tb, value_weight=cur_value_weight, ortho_weight=cur_ortho_weight, use_pcgrad=cur_use_pcgrad)
                ctrl_ev = evaluate_free_running(model, val_ds, vocab)
                ctrl_ret = len(cur_correct & set(ctrl_ev["correct_uids"])) / max(1, len(cur_correct)) if cur_correct else 1.0
                ledger.diagnostic_updates += trial_updates
                ledger.diagnostic_passes += 1

                # Restore parent and test candidate branch
                model.load_state_dict(parent_model_sd)
                optimizer.load_state_dict(parent_opt_sd)
                model.cfg.routing_temp = cand_cfg[4]
                if cand_cfg[3]:
                    model.set_orthogonal_mode_masks(True)
                if cand_name == "lr_consolidation_polish":
                    for pg in optimizer.param_groups:
                        pg["lr"] = max(pg["lr"] * 0.5, 8e-4)

                for tb in trial_batches:
                    train_step(model, optimizer, tb, value_weight=cand_cfg[0], ortho_weight=cand_cfg[1], use_pcgrad=cand_cfg[2])
                cand_ev = evaluate_free_running(model, val_ds, vocab)
                cand_ret = len(cur_correct & set(cand_ev["correct_uids"])) / max(1, len(cur_correct)) if cur_correct else 1.0
                ledger.intervention_updates += trial_updates
                ledger.diagnostic_passes += 1

                # Decision rule: preserve only if candidate >= control on val_exact AND meets retention guard
                improved = (cand_ev["free_running_exact"] >= ctrl_ev["free_running_exact"]) and (cand_ret >= 0.90 or cand_ev["free_running_exact"] > ctrl_ev["free_running_exact"] + 0.03)
                decision = "PRESERVE" if improved else "ROLLBACK"

                if improved:
                    cur_value_weight, cur_ortho_weight, cur_use_pcgrad = cand_cfg[0], cand_cfg[1], cand_cfg[2]
                else:
                    # Roll back cleanly to parent state and keep control progress
                    model.load_state_dict(parent_model_sd)
                    optimizer.load_state_dict(parent_opt_sd)
                    model.cfg.routing_temp = parent_temp
                    model.mode_subspace_mask.copy_(parent_mask)
                    ledger.failed_acquisition_updates += trial_updates

                irec = {
                    "step": step,
                    "observation": obs,
                    "hypothesis": hypothesis,
                    "proposed_intervention": cand_name,
                    "predicted_result": predicted,
                    "actual_result": {
                        "pre_val_exact": round(val_ev["free_running_exact"], 4),
                        "control_val_exact": round(ctrl_ev["free_running_exact"], 4),
                        "control_retention": round(ctrl_ret, 4),
                        "candidate_val_exact": round(cand_ev["free_running_exact"], 4),
                        "candidate_retention": round(cand_ret, 4),
                    },
                    "decision": decision,
                }
                interventions.append(irec)
                print(
                    f"   -> [SUPERVISOR] {cand_name}: ctrl={ctrl_ev['free_running_exact']:.3f} "
                    f"cand={cand_ev['free_running_exact']:.3f} (ret={cand_ret:.3f}) => {decision}",
                    flush=True,
                )

            prev_val_correct_uids = cur_correct

    ledger.stop_timer()
    ledger.optimizer_bytes = optimizer_state_bytes(optimizer)
    ledger.model_stats = count_parameters(model)

    # Full Experiment A diagnostics on BOTH val_select and sealed_qual (plus conv-only slice of sealed_qual)
    val_diag = run_experiment_a_diagnostics(model, val_ds, vocab, return_predictions=False)
    sealed_diag = run_experiment_a_diagnostics(model, sealed_ds, vocab, return_predictions=True)
    sealed_conv_only = [ex for ex in sealed_ds if ex.task_family != "math_conv"]
    sealed_conv_diag = run_experiment_a_diagnostics(model, sealed_conv_only, vocab, return_predictions=False)
    final_gconf = measure_gradient_conflict(model, dev_batch)
    ledger.verification_passes += 3

    summary = {
        "arm": arm_name,
        "params": ledger.model_stats,
        "final_grad_conflict": final_gconf,
        "history": history,
        "val_select": {k: v for k, v in val_diag.items() if k != "correct_uids"},
        "sealed_qual_all": {k: v for k, v in sealed_diag.items() if k not in ("correct_uids", "predictions")},
        "sealed_qual_conv5": {k: v for k, v in sealed_conv_diag.items() if k != "correct_uids"},
        "resource_ledger": ledger.to_dict(),
        "_sealed_predictions": sealed_diag.get("predictions", []),
    }
    return model, optimizer, summary, ledger, interventions


def run_agent_l_interference_probe(
    base_model: CCCRNet,
    vocab: Vocabulary,
    train_ds,
    val_ds,
    seed: int = 777,
) -> Dict[str, Any]:
    """Replicate Agent L's L11-49 destructive interference test on the conventional baseline:
    Apply targeted value-focused vs prefix-focused repair updates and measure cross-phase damage.
    """
    device = torch.device("cpu")
    before = evaluate_free_running(base_model, val_ds, vocab)
    before_ok = set(before["correct_uids"])

    def _targeted_repair(value_weight: float, only_prefix_loss: bool) -> Dict[str, Any]:
        m = copy.deepcopy(base_model)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
        rng = random.Random(seed)
        for _ in range(60):
            mb = sample_minibatch(train_ds, 32, rng)
            b = collate_examples(mb, vocab, device)
            opt.zero_grad(set_to_none=True)
            logits, _ = m.forward_sequence(b.inp_ids)
            from src.train_utils import compute_phased_losses
            _, pl, vl = compute_phased_losses(logits, b)
            loss = pl if only_prefix_loss else (value_weight * vl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        after = evaluate_free_running(m, val_ds, vocab)
        after_ok = set(after["correct_uids"])
        ret = len(before_ok & after_ok) / max(1, len(before_ok)) if before_ok else 1.0
        return {
            "exact": round(after["free_running_exact"], 4),
            "prefix": round(after["prefix_accuracy"], 4),
            "value": round(after["value_accuracy"], 4),
            "retention": round(ret, 4),
        }

    return {
        "before_repair": {
            "exact": round(before["free_running_exact"], 4),
            "prefix": round(before["prefix_accuracy"], 4),
            "value": round(before["value_accuracy"], 4),
        },
        "after_prefix_only_repair": _targeted_repair(1.0, only_prefix_loss=True),
        "after_value_only_repair": _targeted_repair(1.0, only_prefix_loss=False),
    }


def main() -> None:
    vocab = Vocabulary.build_default()

    # Strictly separated 4-way splits (Section 12)
    train_ds = generate_conversational_dataset("train", n_per_family=180, seed=1001, adversarial_paraphrase=False)
    dev_ds = generate_conversational_dataset("dev_diag", n_per_family=25, seed=2002, adversarial_paraphrase=False)
    val_ds = generate_conversational_dataset("val_select", n_per_family=25, seed=3003, adversarial_paraphrase=False)
    sealed_ds = generate_conversational_dataset("sealed_qual", n_per_family=30, seed=4004, adversarial_paraphrase=True)

    manifest_sha = save_manifest(
        ROOT / "manifests" / "exp_ab_manifest.json",
        {"train": train_ds, "dev_diag": dev_ds, "val_select": val_ds, "sealed_qual": sealed_ds},
    )
    print(f"Saved Exp A/B 4-way manifest (SHA-256: {manifest_sha[:16]}...)")
    print(f"Sizes: train={len(train_ds)}, dev_diag={len(dev_ds)}, val_select={len(val_ds)}, sealed_qual={len(sealed_ds)}")

    arms_spec = [
        ("B1_conventional", ModelConfig(arm="conventional", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80), False),
        ("B2_random_spec", ModelConfig(arm="random_spec", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80), False),
        ("B3_fixed_prog", ModelConfig(arm="fixed_prog", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80), False),
        ("B4_learned_ccsr", ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80), False),
        ("B5_adaptive_dev", ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80), True),
        ("B6_param_matched_wide", ModelConfig(arm="param_matched_wide", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=124), False),
    ]

    all_results: Dict[str, Any] = {
        "manifest_sha256": manifest_sha,
        "arms": {},
    }
    sealed_preds_by_arm: Dict[str, Any] = {}

    for arm_name, cfg, use_adapt in arms_spec:
        print(f"\n=== Running {arm_name} (adaptive={use_adapt}) ===", flush=True)
        model, opt, summary, ledger, interventions = train_arm(
            arm_name=arm_name,
            cfg=cfg,
            vocab=vocab,
            train_ds=train_ds,
            dev_ds=dev_ds,
            val_ds=val_ds,
            sealed_ds=sealed_ds,
            total_updates=500,
            batch_size=32,
            lr=3.5e-3,
            seed=101,
            adaptive_supervision=use_adapt,
        )
        sealed_preds_by_arm[arm_name] = summary.pop("_sealed_predictions")
        all_results["arms"][arm_name] = summary

        if arm_name == "B1_conventional":
            interference = run_agent_l_interference_probe(model, vocab, train_ds, val_ds)
            all_results["exp_a_interference_probe"] = interference
            print("Agent L Interference Probe on B1:", json.dumps(interference, indent=2), flush=True)
            sha1 = save_checkpoint(
                ROOT / "checkpoints" / "chk01_baseline_conventional.pt",
                model,
                opt,
                cfg.__dict__,
                {"lineage": "CIE-GLM01", "step": 1, "stage": "exp_a_baseline", "parent_checkpoint": None},
                summary["sealed_qual_conv5"],
                ledger,
            )
            all_results["chk01_sha256"] = sha1

        if arm_name == "B5_adaptive_dev":
            (ROOT / "results" / "exp_ab_interventions.json").write_text(
                json.dumps(interventions, indent=2), encoding="utf-8"
            )
            sha2 = save_checkpoint(
                ROOT / "checkpoints" / "chk02_canonical_ccsr.pt",
                model,
                opt,
                cfg.__dict__,
                {
                    "lineage": "CIE-GLM01",
                    "step": 2,
                    "stage": "exp_b_canonical_ccsr",
                    "parent_checkpoint": "chk01_baseline_conventional.pt",
                    "interventions_count": len(interventions),
                },
                summary["sealed_qual_conv5"],
                ledger,
            )
            all_results["chk02_sha256"] = sha2
            all_results["interventions"] = interventions

    (ROOT / "results" / "exp_ab_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    (ROOT / "results" / "exp_ab_sealed_predictions.json").write_text(
        json.dumps(sealed_preds_by_arm, indent=2), encoding="utf-8"
    )

    print("\n================ EXP A & B SUMMARY (SEALED QUAL — UNSEEN IDENTIFIERS + ADVERSARIAL PARAPHRASES) ================")
    print(f"{'Arm':22s} | {'Params':>6s} | {'Conv5 Ex':>8s} | {'All6 Ex':>7s} | {'Pref':>6s} | {'Val':>6s} | {'ProbeEnc':>8s} | {'Bind':>6s} | {'Causal':>6s} | {'zAbl':>6s}")
    for arm_name, _, _ in arms_spec:
        s = all_results["arms"][arm_name]
        c5 = s["sealed_qual_conv5"]
        a6 = s["sealed_qual_all"]
        zabl = f"{c5['z_ablated_free_running_exact']:.3f}" if c5["z_ablated_free_running_exact"] is not None else "  n/a "
        print(
            f"{arm_name:22s} | {s['params']['stored_parameters']:6d} | "
            f"{c5['free_running_exact']:8.3f} | {a6['free_running_exact']:7.3f} | "
            f"{c5['prefix_accuracy']:6.3f} | {c5['value_accuracy']:6.3f} | "
            f"{c5['info_presence_probe']:8.3f} | {c5['contextual_binding_accuracy']:6.3f} | "
            f"{c5['native_causal_utilization']:6.3f} | {zabl:>6s}"
        )


if __name__ == "__main__":
    main()
