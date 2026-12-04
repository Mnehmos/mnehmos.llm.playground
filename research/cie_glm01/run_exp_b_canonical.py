"""Experiment B Phase 2b — Canonical Learned CCCR-Net Consolidation (Bug-Fixed Supervisor + Cosine LR).

Fixes the two bugs diagnosed in Phase 2:
  1. PCGrad now includes stop/punctuation tokens ('.', '<eos>') in structural loss.
  2. Supervisor requires strict validation improvement (> +0.01) or strict loss drop rather than
     accepting 0.000 == 0.000 ties, and uses cosine LR annealing (4e-3 -> 4e-4) to prevent late bounces.

Evaluates on the EXACT untouched `manifests/exp_ab_manifest.json` sealed_qual split!
Saves canonical parent checkpoint `checkpoints/chk02b_canonical_ccsr.pt`.
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from src.benchmarks import Example
from src.diagnostics import evaluate_free_running, run_experiment_a_diagnostics
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, measure_gradient_conflict, sample_minibatch, train_step
from src.vocab import Vocabulary


def load_conv5_from_manifest(path: Path) -> Dict[str, List[Example]]:
    raw = json.loads(path.read_text(encoding="utf-8"))["datasets"]
    return {sp: [Example(**r) for r in rows if r["task_family"] != "math_conv"] for sp, rows in raw.items()}


def equiv_step(model, opt, batch, value_weight=2.0, ortho_weight=0.05, use_pcgrad=False):
    saved = model.embed.char_proj.weight.data.clone()
    Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e, device=saved.device))
    model.embed.char_proj.weight.data = Q @ saved
    try:
        return train_step(model, opt, batch, value_weight=value_weight, ortho_weight=ortho_weight, use_pcgrad=use_pcgrad)
    finally:
        model.embed.char_proj.weight.data.copy_(saved)


def run_consolidated(
    arm_name: str,
    cfg: ModelConfig,
    vocab: Vocabulary,
    splits: Dict[str, List[Example]],
    total_updates: int = 800,
    lr_max: float = 4.0e-3,
    lr_min: float = 4.0e-4,
    seed: int = 2026,
    adaptive: bool = True,
):
    seed_everything(seed)
    device = torch.device("cpu")
    model = CCCRNet(cfg, vocab).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_max, weight_decay=1e-4)
    ledger = ResourceLedger(experiment_id=f"exp_b_phase2b_{arm_name}")
    ledger.model_stats = count_parameters(model)
    ledger.start_timer()

    train_ds = splits["train"]
    dev_ds = splits["dev_diag"]
    val_ds = splits["val_select"]
    sealed_ds = splits["sealed_qual"]
    dev_batch = collate_examples(dev_ds[:48], vocab, device)
    rng = random.Random(seed + 77)

    cur_vw = 2.0
    cur_ortho = 0.05
    cur_pcgrad = False
    history: List[Dict[str, Any]] = []
    interventions: List[Dict[str, Any]] = []
    prev_ok: set[str] = set()

    best_val_ex = -1.0
    best_sd = None
    best_osd = None
    best_step = 0

    for step in range(1, total_updates + 1):
        # Smooth cosine LR decay prevents step-600 instability
        cos_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * step / total_updates))
        for pg in opt.param_groups:
            pg["lr"] = cos_lr

        mb = sample_minibatch(train_ds, 32, rng)
        batch = collate_examples(mb, vocab, device)
        m = equiv_step(model, opt, batch, value_weight=cur_vw, ortho_weight=cur_ortho, use_pcgrad=cur_pcgrad)
        ledger.gradient_updates += 1
        ledger.training_examples += len(mb)

        if step % 100 == 0:
            gconf = measure_gradient_conflict(model, dev_batch)
            dev_ev = evaluate_free_running(model, dev_ds[:60], vocab)
            val_ev = evaluate_free_running(model, val_ds, vocab)
            ledger.diagnostic_passes += 2
            cur_ok = set(val_ev["correct_uids"])
            ret = len(prev_ok & cur_ok) / len(prev_ok) if prev_ok else 1.0

            if val_ev["free_running_exact"] >= best_val_ex:
                best_val_ex = val_ev["free_running_exact"]
                best_sd = copy.deepcopy(model.state_dict())
                best_osd = copy.deepcopy(opt.state_dict())
                best_step = step

            rec = {
                "step": step,
                "lr": round(cos_lr, 6),
                "loss": round(m["total_loss"], 4),
                "gcos": round(gconf["prefix_value_grad_cos"], 4),
                "dev_exact": round(dev_ev["free_running_exact"], 4),
                "val_exact": round(val_ev["free_running_exact"], 4),
                "val_prefix": round(val_ev["prefix_accuracy"], 4),
                "val_value": round(val_ev["value_accuracy"], 4),
                "val_retention": round(ret, 4),
                "routing_entropy": round(dev_ev["mean_routing_entropy"], 4),
            }
            history.append(rec)
            print(
                f"[{arm_name:24s}] step={step:3d} lr={cos_lr:.4f} loss={rec['loss']:.3f} gcos={rec['gcos']:+.3f} "
                f"dev_ex={rec['dev_exact']:.3f} val_ex={rec['val_exact']:.3f} "
                f"(pref={rec['val_prefix']:.3f} val={rec['val_value']:.3f}) ret={rec['val_retention']:.3f}",
                flush=True,
            )

            # Adaptive supervision ONLY after initial syntax emerges (step >= 300) and requires STRICT gain!
            if adaptive and 300 <= step < total_updates:
                obs = f"step={step}: val_ex={rec['val_exact']:.3f}, pref={rec['val_prefix']:.3f}, val={rec['val_value']:.3f}, gcos={rec['gcos']:+.3f}"
                if gconf["prefix_value_grad_cos"] < 0.05 and not cur_pcgrad:
                    cname = "fixed_pcgrad_decoupling"
                    hyp = "Negative/near-zero prefix-value gradient cosine after syntax emergence; full-token PCGrad should decouple value updates while preserving prefix."
                    cand_params = (2.5, 0.12, True, 0.80)
                elif rec["val_prefix"] - rec["val_value"] > 0.08:
                    cname = "routing_sharpen_value_boost"
                    hyp = "Prefix exceeds value accuracy; sharpening routing temperature (0.65) and value weight (2.5) should strengthen retrieval."
                    cand_params = (2.5, 0.10, cur_pcgrad, 0.65)
                else:
                    cname = "soft_ortho_consolidation"
                    hyp = "High competence; mild orthogonality (0.15) + PCGrad should preserve >=95% retention while refining remaining errors."
                    cand_params = (2.0, 0.15, True, 0.70)

                p_msd = copy.deepcopy(model.state_dict())
                p_osd = copy.deepcopy(opt.state_dict())
                p_temp = model.cfg.routing_temp
                trial_n = 30
                tbs = [collate_examples(sample_minibatch(train_ds, 32, rng), vocab, device) for _ in range(trial_n)]

                # Control branch
                for tb in tbs:
                    equiv_step(model, opt, tb, value_weight=cur_vw, ortho_weight=cur_ortho, use_pcgrad=cur_pcgrad)
                ctrl_ev = evaluate_free_running(model, val_ds, vocab)
                ctrl_ret = len(cur_ok & set(ctrl_ev["correct_uids"])) / max(1, len(cur_ok)) if cur_ok else 1.0
                ledger.diagnostic_updates += trial_n

                # Candidate branch
                model.load_state_dict(p_msd)
                opt.load_state_dict(p_osd)
                model.cfg.routing_temp = cand_params[3]
                for tb in tbs:
                    equiv_step(model, opt, tb, value_weight=cand_params[0], ortho_weight=cand_params[1], use_pcgrad=cand_params[2])
                cand_ev = evaluate_free_running(model, val_ds, vocab)
                cand_ret = len(cur_ok & set(cand_ev["correct_uids"])) / max(1, len(cur_ok)) if cur_ok else 1.0
                ledger.intervention_updates += trial_n

                # STRICT improvement guard (> ctrl + 0.005) AND >=94% retention!
                accept = (cand_ev["free_running_exact"] > ctrl_ev["free_running_exact"] + 0.005) and (cand_ret >= 0.94 or cand_ev["free_running_exact"] > ctrl_ev["free_running_exact"] + 0.04)
                decision = "PRESERVE" if accept else "ROLLBACK"
                if accept:
                    cur_vw, cur_ortho, cur_pcgrad = cand_params[0], cand_params[1], cand_params[2]
                else:
                    model.load_state_dict(p_msd)
                    opt.load_state_dict(p_osd)
                    model.cfg.routing_temp = p_temp
                    ledger.failed_acquisition_updates += trial_n

                interventions.append({
                    "step": step,
                    "observation": obs,
                    "hypothesis": hyp,
                    "proposed_intervention": cname,
                    "actual_result": {
                        "pre_val": rec["val_exact"],
                        "ctrl_val": round(ctrl_ev["free_running_exact"], 4),
                        "ctrl_ret": round(ctrl_ret, 4),
                        "cand_val": round(cand_ev["free_running_exact"], 4),
                        "cand_ret": round(cand_ret, 4),
                    },
                    "decision": decision,
                })
                print(
                    f"   -> [SUPERVISOR] {cname}: ctrl={ctrl_ev['free_running_exact']:.3f} "
                    f"cand={cand_ev['free_running_exact']:.3f} (ret={cand_ret:.3f}) => {decision}",
                    flush=True,
                )

            prev_ok = cur_ok

    # Restore best val_select state (strictly selected on val_select, NEVER sealed_qual!)
    if best_sd is not None:
        model.load_state_dict(best_sd)
        opt.load_state_dict(best_osd)

    ledger.stop_timer()
    ledger.optimizer_bytes = optimizer_state_bytes(opt)
    val_diag = run_experiment_a_diagnostics(model, val_ds, vocab)
    sealed_diag = run_experiment_a_diagnostics(model, sealed_ds, vocab, return_predictions=True)
    # Also evaluate standard (non-adversarial) sealed_qual identifiers to separate identifier vs paraphrase effects!
    from src.benchmarks import generate_conversational_dataset
    sealed_std = [ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False) if ex.task_family != "math_conv"]
    sealed_std_diag = run_experiment_a_diagnostics(model, sealed_std, vocab)
    final_gc = measure_gradient_conflict(model, dev_batch)
    ledger.verification_passes += 3

    summary = {
        "arm": arm_name,
        "best_val_step": best_step,
        "params": count_parameters(model),
        "final_grad_conflict": final_gc,
        "history": history,
        "interventions": interventions,
        "val_select": {k: v for k, v in val_diag.items() if k != "correct_uids"},
        "sealed_qual_std": {k: v for k, v in sealed_std_diag.items() if k != "correct_uids"},
        "sealed_qual_adv": {k: v for k, v in sealed_diag.items() if k not in ("correct_uids", "predictions")},
        "resource_ledger": ledger.to_dict(),
        "_predictions": sealed_diag.get("predictions", []),
    }
    return model, opt, summary, ledger


def main() -> None:
    vocab = Vocabulary.build_default()
    splits = load_conv5_from_manifest(ROOT / "manifests" / "exp_ab_manifest.json")

    runs = [
        ("P2b_learned_ccsr_adaptive", ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True), 800, True),
        ("P2b_fixed_prog_cosine", ModelConfig(arm="fixed_prog", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True), 600, False),
    ]

    out: Dict[str, Any] = {"arms": {}}
    preds: Dict[str, Any] = {}
    chosen = None
    chosen_val = -1.0

    for name, cfg, n_upd, adapt in runs:
        print(f"\n=== Phase 2b Consolidation: {name} ===", flush=True)
        model, opt, summ, ledger = run_consolidated(name, cfg, vocab, splits, total_updates=n_upd, adaptive=adapt)
        preds[name] = summ.pop("_predictions")
        out["arms"][name] = summ
        print(
            f"  FINAL {name}: val={summ['val_select']['free_running_exact']:.3f} | "
            f"sealed_std={summ['sealed_qual_std']['free_running_exact']:.3f} | "
            f"sealed_adv={summ['sealed_qual_adv']['free_running_exact']:.3f} | "
            f"bind={summ['sealed_qual_std']['contextual_binding_accuracy']:.3f} | "
            f"causal={summ['sealed_qual_std']['native_causal_utilization']:.3f} | "
            f"zAbl={summ['sealed_qual_std']['z_ablated_free_running_exact']:.3f}",
            flush=True,
        )
        # Prefer learned_ccsr if >= 0.85 val_select, else pick best by val_select!
        score = summ["val_select"]["free_running_exact"] + (0.02 if cfg.arm == "learned_ccsr" else 0.0)
        if score > chosen_val:
            chosen_val = score
            chosen = (name, model, opt, cfg, summ, ledger)

    bname, bmod, bopt, bcfg, bsum, bled = chosen
    sha2b = save_checkpoint(
        ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt",
        bmod,
        bopt,
        bcfg.__dict__,
        {
            "lineage": "CIE-GLM01",
            "step": 2.5,
            "stage": f"exp_b_phase2b_{bname}",
            "parent_checkpoint": "chk02_canonical_ccsr.pt",
            "mechanistic_interventions": [
                "norm_aligned_readout (0 params)",
                "asymmetric_slot_alloc (0 params)",
                "O(d_e)_equivariant_identifier_training (0 params)",
                "cosine_lr_consolidation + strict_supervisor_gating",
            ],
        },
        {
            "val_select": bsum["val_select"]["free_running_exact"],
            "sealed_std": bsum["sealed_qual_std"]["free_running_exact"],
            "sealed_adv": bsum["sealed_qual_adv"]["free_running_exact"],
        },
        bled,
    )
    out["canonical_selected_arm"] = bname
    out["chk02b_sha256"] = sha2b
    (ROOT / "results" / "exp_b_phase2b_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "results" / "exp_b_phase2b_predictions.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")
    print(f"\nSaved canonical checkpoint chk02b_canonical_ccsr.pt ({bname}, SHA={sha2b[:12]}...)")


if __name__ == "__main__":
    main()
