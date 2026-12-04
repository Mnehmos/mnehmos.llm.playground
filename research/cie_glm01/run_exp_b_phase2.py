"""Experiment B Phase 2 — Mechanistic Developmental Intervention on CIE-GLM01.

Triggered directly by the 3 bottlenecks uncovered in Phase 1 (chk01 / chk02):
  1. 50x readout norm imbalance (||syntax_out|| ~ 10.8 vs ||Vmax|| ~ 0.21) -> norm_aligned_readout (0 params)
  2. Permutation-symmetric empty-slot collapse -> asymmetric_slot_alloc (0 params)
  3. Training-identifier memorization shortcut -> O(d_e) orthogonal-equivariant training (0 params)

Tests all matched specialization arms (including monolithic controls B1 & B6 under the exact
same O(d_e)-equivariant training!) on the exact same 4-way split manifest from Phase 1.
Saves upgraded canonical parent checkpoint `chk02b_canonical_ccsr.pt` while preserving
`chk01_baseline_conventional.pt` and `chk02_canonical_ccsr.pt` intact.
"""

from __future__ import annotations

import copy
import json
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
    out: Dict[str, List[Example]] = {}
    for split, rows in raw.items():
        out[split] = [Example(**r) for r in rows if r["task_family"] != "math_conv"]
    return out


def equiv_train_step(
    model: CCCRNet,
    optimizer: torch.optim.Optimizer,
    batch,
    value_weight: float = 2.0,
    ortho_weight: float = 0.0,
    use_pcgrad: bool = False,
) -> Dict[str, float]:
    """Zero-parameter O(d_e) orthogonal-equivariant identifier rotation during training step."""
    saved_proj = model.embed.char_proj.weight.data.clone()
    Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e, device=saved_proj.device))
    model.embed.char_proj.weight.data = Q @ saved_proj
    try:
        return train_step(
            model,
            optimizer,
            batch,
            value_weight=value_weight,
            ortho_weight=ortho_weight,
            use_pcgrad=use_pcgrad,
        )
    finally:
        model.embed.char_proj.weight.data.copy_(saved_proj)


def run_phase2_arm(
    arm_name: str,
    cfg: ModelConfig,
    vocab: Vocabulary,
    splits: Dict[str, List[Example]],
    total_updates: int = 600,
    batch_size: int = 32,
    lr: float = 4.0e-3,
    seed: int = 2026,
    adaptive: bool = False,
):
    seed_everything(seed)
    device = torch.device("cpu")
    model = CCCRNet(cfg, vocab).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    ledger = ResourceLedger(experiment_id=f"exp_b_phase2_{arm_name}")
    ledger.model_stats = count_parameters(model)
    ledger.start_timer()

    train_ds = splits["train"]
    dev_ds = splits["dev_diag"]
    val_ds = splits["val_select"]
    sealed_ds = splits["sealed_qual"]
    dev_batch = collate_examples(dev_ds[:48], vocab, device)
    rng = random.Random(seed + 77)

    cur_vw = 2.0
    cur_ortho = 0.05 if not model.is_monolithic else 0.0
    cur_pcgrad = False
    history: List[Dict[str, Any]] = []
    interventions: List[Dict[str, Any]] = []
    prev_val_ok: set[str] = set()

    for step in range(1, total_updates + 1):
        mb = sample_minibatch(train_ds, batch_size, rng)
        batch = collate_examples(mb, vocab, device)
        m = equiv_train_step(model, opt, batch, value_weight=cur_vw, ortho_weight=cur_ortho, use_pcgrad=cur_pcgrad)
        ledger.gradient_updates += 1
        ledger.training_examples += len(mb)

        if step % 100 == 0:
            gconf = measure_gradient_conflict(model, dev_batch)
            dev_ev = evaluate_free_running(model, dev_ds[:60], vocab)
            val_ev = evaluate_free_running(model, val_ds, vocab)
            ledger.diagnostic_passes += 2
            cur_ok = set(val_ev["correct_uids"])
            ret = len(prev_val_ok & cur_ok) / len(prev_val_ok) if prev_val_ok else 1.0

            rec = {
                "step": step,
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
                f"[{arm_name:24s}] step={step:3d} loss={rec['loss']:.3f} gcos={rec['gcos']:+.3f} "
                f"dev_ex={rec['dev_exact']:.3f} val_ex={rec['val_exact']:.3f} "
                f"(pref={rec['val_prefix']:.3f} val={rec['val_value']:.3f}) ret={rec['val_retention']:.3f}",
                flush=True,
            )

            # Adaptive developmental supervision every 100 updates
            if adaptive and step < total_updates:
                obs = f"step={step}: val_ex={rec['val_exact']:.3f}, pref={rec['val_prefix']:.3f}, val={rec['val_value']:.3f}, gcos={rec['gcos']:+.3f}"
                if gconf["prefix_value_grad_cos"] < 0.05 and not cur_pcgrad:
                    cname = "pcgrad_plus_ortho_decoupling"
                    hyp = "Negative/weak prefix-value gradient alignment; PCGrad + soft orthogonality should eliminate interference."
                    cand_params = (2.5, 0.15, True, 0.75, False)
                elif rec["val_exact"] >= 0.70:
                    cname = "lr_anneal_precision_polish"
                    hyp = "Strong competence emerged (>=70%); halving learning rate with PCGrad should sharpen boundary precision and preserve >=95% retention."
                    cand_params = (2.0, 0.10, True, 0.60, True)
                else:
                    cname = "value_focus_routing_sharpen"
                    hyp = "Moderate competence still climbing; sharpening routing temperature (0.65) and value weight (2.5) should accelerate binding."
                    cand_params = (2.5, 0.12, cur_pcgrad, 0.65, False)

                p_msd = copy.deepcopy(model.state_dict())
                p_osd = copy.deepcopy(opt.state_dict())
                p_temp = model.cfg.routing_temp
                trial_n = 30
                tbs = [collate_examples(sample_minibatch(train_ds, batch_size, rng), vocab, device) for _ in range(trial_n)]

                # Control branch
                for tb in tbs:
                    equiv_train_step(model, opt, tb, value_weight=cur_vw, ortho_weight=cur_ortho, use_pcgrad=cur_pcgrad)
                ctrl_ev = evaluate_free_running(model, val_ds, vocab)
                ctrl_ret = len(cur_ok & set(ctrl_ev["correct_uids"])) / max(1, len(cur_ok)) if cur_ok else 1.0
                ledger.diagnostic_updates += trial_n

                # Candidate branch
                model.load_state_dict(p_msd)
                opt.load_state_dict(p_osd)
                model.cfg.routing_temp = cand_params[3]
                if cand_params[4]:
                    for pg in opt.param_groups:
                        pg["lr"] = max(pg["lr"] * 0.5, 8e-4)
                for tb in tbs:
                    equiv_train_step(model, opt, tb, value_weight=cand_params[0], ortho_weight=cand_params[1], use_pcgrad=cand_params[2])
                cand_ev = evaluate_free_running(model, val_ds, vocab)
                cand_ret = len(cur_ok & set(cand_ev["correct_uids"])) / max(1, len(cur_ok)) if cur_ok else 1.0
                ledger.intervention_updates += trial_n

                accept = (cand_ev["free_running_exact"] >= ctrl_ev["free_running_exact"]) and (cand_ret >= 0.92 or cand_ev["free_running_exact"] > ctrl_ev["free_running_exact"] + 0.04)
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

            prev_val_ok = cur_ok

    ledger.stop_timer()
    ledger.optimizer_bytes = optimizer_state_bytes(opt)
    val_diag = run_experiment_a_diagnostics(model, val_ds, vocab)
    sealed_diag = run_experiment_a_diagnostics(model, sealed_ds, vocab, return_predictions=True)
    final_gc = measure_gradient_conflict(model, dev_batch)
    ledger.verification_passes += 2

    summary = {
        "arm": arm_name,
        "params": count_parameters(model),
        "final_grad_conflict": final_gc,
        "history": history,
        "val_select": {k: v for k, v in val_diag.items() if k != "correct_uids"},
        "sealed_qual_conv5": {k: v for k, v in sealed_diag.items() if k not in ("correct_uids", "predictions")},
        "resource_ledger": ledger.to_dict(),
        "_sealed_predictions": sealed_diag.get("predictions", []),
    }
    return model, opt, summary, ledger, interventions


def main() -> None:
    vocab = Vocabulary.build_default()
    splits = load_conv5_from_manifest(ROOT / "manifests" / "exp_ab_manifest.json")
    print(
        f"Loaded exact Phase 1 conv5 manifest splits: "
        f"train={len(splits['train'])}, dev={len(splits['dev_diag'])}, "
        f"val={len(splits['val_select'])}, sealed={len(splits['sealed_qual'])}",
        flush=True,
    )

    arms = [
        ("P2_B1_conventional", ModelConfig(arm="conventional", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80), 500, False),
        ("P2_B6_wide_monolith", ModelConfig(arm="param_matched_wide", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=124), 500, False),
        ("P2_B2_random_spec", ModelConfig(arm="random_spec", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True), 600, False),
        ("P2_B3_fixed_prog", ModelConfig(arm="fixed_prog", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True), 600, False),
        ("P2_B4_learned_ccsr", ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True), 600, False),
        ("P2_B5_adaptive_dev", ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True), 600, True),
    ]

    results: Dict[str, Any] = {"arms": {}}
    preds_all: Dict[str, Any] = {}
    best_ccsr = None
    best_val = -1.0

    for name, cfg, n_upd, adapt in arms:
        print(f"\n=== Phase 2: {name} (updates={n_upd}, adaptive={adapt}) ===", flush=True)
        model, opt, summary, ledger, interv = run_phase2_arm(
            name, cfg, vocab, splits, total_updates=n_upd, batch_size=32, lr=4.0e-3, seed=2026, adaptive=adapt
        )
        preds_all[name] = summary.pop("_sealed_predictions")
        results["arms"][name] = summary
        if adapt:
            results["interventions"] = interv
            (ROOT / "results" / "exp_b_phase2_interventions.json").write_text(json.dumps(interv, indent=2), encoding="utf-8")
        if name in ("P2_B4_learned_ccsr", "P2_B5_adaptive_dev") and summary["val_select"]["free_running_exact"] > best_val:
            best_val = summary["val_select"]["free_running_exact"]
            best_ccsr = (name, model, opt, cfg, summary, ledger)

    # Save best learned/adaptive canonical checkpoint as chk02b_canonical_ccsr.pt
    if best_ccsr is not None:
        bname, bmod, bopt, bcfg, bsum, bled = best_ccsr
        sha2b = save_checkpoint(
            ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt",
            bmod,
            bopt,
            bcfg.__dict__,
            {
                "lineage": "CIE-GLM01",
                "step": 2.5,
                "stage": f"exp_b_phase2_{bname}",
                "parent_checkpoint": "chk02_canonical_ccsr.pt",
                "mechanistic_interventions": [
                    "norm_aligned_readout (0 params)",
                    "asymmetric_slot_alloc (0 params)",
                    "O(d_e)_equivariant_identifier_training (0 params)",
                ],
            },
            bsum["sealed_qual_conv5"],
            bled,
        )
        results["canonical_selected_arm"] = bname
        results["chk02b_sha256"] = sha2b

    (ROOT / "results" / "exp_b_phase2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (ROOT / "results" / "exp_b_phase2_sealed_predictions.json").write_text(json.dumps(preds_all, indent=2), encoding="utf-8")

    print("\n================ EXP B PHASE 2 SUMMARY (SEALED QUAL — UNSEEN IDs + ADVERSARIAL PARAPHRASES) ================")
    print(f"{'Arm':22s} | {'Params':>6s} | {'Conv5 Ex':>8s} | {'Pref':>6s} | {'Val':>6s} | {'ProbeEnc':>8s} | {'Bind':>6s} | {'Causal':>6s} | {'zAbl':>6s}")
    for name, _, _, _ in arms:
        s = results["arms"][name]
        c5 = s["sealed_qual_conv5"]
        zabl = f"{c5['z_ablated_free_running_exact']:.3f}" if c5["z_ablated_free_running_exact"] is not None else "  n/a "
        print(
            f"{name:22s} | {s['params']['stored_parameters']:6d} | "
            f"{c5['free_running_exact']:8.3f} | "
            f"{c5['prefix_accuracy']:6.3f} | {c5['value_accuracy']:6.3f} | "
            f"{c5['info_presence_probe']:8.3f} | {c5['contextual_binding_accuracy']:6.3f} | "
            f"{c5['native_causal_utilization']:6.3f} | {zabl:>6s}"
        )


if __name__ == "__main__":
    main()
