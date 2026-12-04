"""Experiment B Phase 2c — Two-Stage Plateau-Then-Polish Schedule for Canonical CCCR-Net.

Empirical finding from Phase 2 vs 2b:
  - Immediate cosine decay starved the slot-alignment phase transition (fixed_prog fell 0.936 -> 0.608).
  - Constant lr=4e-3 hit 0.936 val on fixed_prog (step 400) and 0.744 val on learned_ccsr (step 500).
This run holds lr=4e-3 flat across the phase transition (500 updates) and polishes at lr=1e-3
(150 updates) while keeping best val_select state. Evaluates on the untouched Phase 1 manifest.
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

from src.accounting import ResourceLedger, count_parameters, optimizer_state_bytes, save_checkpoint, seed_everything
from src.benchmarks import Example, generate_conversational_dataset
from src.diagnostics import evaluate_free_running, run_experiment_a_diagnostics
from src.model import CCCRNet, ModelConfig
from src.train_utils import collate_examples, measure_gradient_conflict, sample_minibatch, train_step
from src.vocab import Vocabulary


def load_conv5(path: Path) -> Dict[str, List[Example]]:
    raw = json.loads(path.read_text(encoding="utf-8"))["datasets"]
    return {sp: [Example(**r) for r in rows if r["task_family"] != "math_conv"] for sp, rows in raw.items()}


def equiv_step(model, opt, batch, value_weight=2.0, ortho_weight=0.05):
    saved = model.embed.char_proj.weight.data.clone()
    Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e, device=saved.device))
    model.embed.char_proj.weight.data = Q @ saved
    try:
        return train_step(model, opt, batch, value_weight=value_weight, ortho_weight=ortho_weight)
    finally:
        model.embed.char_proj.weight.data.copy_(saved)


def run_two_stage(arm_name: str, cfg: ModelConfig, vocab: Vocabulary, splits: Dict[str, List[Example]], seed: int = 2026):
    seed_everything(seed)
    device = torch.device("cpu")
    model = CCCRNet(cfg, vocab).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4.0e-3, weight_decay=1e-4)
    ledger = ResourceLedger(experiment_id=f"exp_b_2c_{arm_name}")
    ledger.model_stats = count_parameters(model)
    ledger.start_timer()

    train_ds, dev_ds, val_ds, sealed_adv = splits["train"], splits["dev_diag"], splits["val_select"], splits["sealed_qual"]
    sealed_std = [ex for ex in generate_conversational_dataset("sealed_qual", 30, seed=4004, adversarial_paraphrase=False) if ex.task_family != "math_conv"]
    dev_batch = collate_examples(dev_ds[:48], vocab, device)
    rng = random.Random(seed + 77)

    best_val = -1.0
    best_sd = None
    best_osd = None
    best_step = 0
    prev_ok: set[str] = set()
    history = []

    for step in range(1, 651):
        if step == 501:
            for pg in opt.param_groups:
                pg["lr"] = 1.0e-3
        mb = sample_minibatch(train_ds, 32, rng)
        m = equiv_step(model, opt, collate_examples(mb, vocab, device), value_weight=2.0, ortho_weight=0.05)
        ledger.gradient_updates += 1
        ledger.training_examples += len(mb)

        if step % 100 == 0 or step == 650:
            val_ev = evaluate_free_running(model, val_ds, vocab)
            cur_ok = set(val_ev["correct_uids"])
            ret = len(prev_ok & cur_ok) / len(prev_ok) if prev_ok else 1.0
            if val_ev["free_running_exact"] >= best_val:
                best_val = val_ev["free_running_exact"]
                best_sd = copy.deepcopy(model.state_dict())
                best_osd = copy.deepcopy(opt.state_dict())
                best_step = step
            rec = {
                "step": step,
                "lr": opt.param_groups[0]["lr"],
                "loss": round(m["total_loss"], 4),
                "val_exact": round(val_ev["free_running_exact"], 4),
                "val_prefix": round(val_ev["prefix_accuracy"], 4),
                "val_value": round(val_ev["value_accuracy"], 4),
                "val_retention": round(ret, 4),
            }
            history.append(rec)
            print(
                f"[{arm_name:22s}] step={step:3d} lr={rec['lr']:.4f} loss={rec['loss']:.3f} "
                f"val_ex={rec['val_exact']:.3f} (pref={rec['val_prefix']:.3f} val={rec['val_value']:.3f}) ret={rec['val_retention']:.3f}",
                flush=True,
            )
            prev_ok = cur_ok

    model.load_state_dict(best_sd)
    opt.load_state_dict(best_osd)
    ledger.stop_timer()
    ledger.optimizer_bytes = optimizer_state_bytes(opt)

    val_diag = run_experiment_a_diagnostics(model, val_ds, vocab)
    std_diag = run_experiment_a_diagnostics(model, sealed_std, vocab, return_predictions=True)
    adv_diag = run_experiment_a_diagnostics(model, sealed_adv, vocab, return_predictions=True)
    gc = measure_gradient_conflict(model, dev_batch)

    summary = {
        "arm": arm_name,
        "best_val_step": best_step,
        "params": count_parameters(model),
        "final_grad_conflict": gc,
        "history": history,
        "val_select": {k: v for k, v in val_diag.items() if k != "correct_uids"},
        "sealed_qual_std": {k: v for k, v in std_diag.items() if k not in ("correct_uids", "predictions")},
        "sealed_qual_adv": {k: v for k, v in adv_diag.items() if k not in ("correct_uids", "predictions")},
        "resource_ledger": ledger.to_dict(),
    }
    return model, opt, summary, ledger, std_diag["predictions"], adv_diag["predictions"]


def main() -> None:
    vocab = Vocabulary.build_default()
    splits = load_conv5(ROOT / "manifests" / "exp_ab_manifest.json")

    specs = [
        ("P2c_fixed_prog_polish", ModelConfig(arm="fixed_prog", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True)),
        ("P2c_learned_ccsr_polish", ModelConfig(arm="learned_ccsr", vocab_size=vocab.size, structural_end=vocab.structural_end, d_h=80, norm_aligned_readout=True, asymmetric_slot_alloc=True)),
    ]

    out: Dict[str, Any] = {"arms": {}}
    preds: Dict[str, Any] = {}
    best_tuple = None
    best_val = -1.0

    for name, cfg in specs:
        print(f"\n=== Phase 2c Two-Stage Polish: {name} ===", flush=True)
        model, opt, summ, ledger, p_std, p_adv = run_two_stage(name, cfg, vocab, splits, seed=2026)
        out["arms"][name] = summ
        preds[name] = {"sealed_std": p_std, "sealed_adv": p_adv}
        print(
            f"  FINAL {name}: val={summ['val_select']['free_running_exact']:.3f} | "
            f"sealed_std={summ['sealed_qual_std']['free_running_exact']:.3f} | "
            f"sealed_adv={summ['sealed_qual_adv']['free_running_exact']:.3f} | "
            f"bind={summ['sealed_qual_std']['contextual_binding_accuracy']:.3f} | "
            f"causal={summ['sealed_qual_std']['native_causal_utilization']:.3f} | "
            f"zAbl={summ['sealed_qual_std']['z_ablated_free_running_exact']:.3f}",
            flush=True,
        )
        if summ["val_select"]["free_running_exact"] > best_val:
            best_val = summ["val_select"]["free_running_exact"]
            best_tuple = (name, model, opt, cfg, summ, ledger)

    bname, bmod, bopt, bcfg, bsum, bled = best_tuple
    sha2b = save_checkpoint(
        ROOT / "checkpoints" / "chk02b_canonical_ccsr.pt",
        bmod,
        bopt,
        bcfg.__dict__,
        {
            "lineage": "CIE-GLM01",
            "step": 2.5,
            "stage": f"exp_b_phase2c_{bname}",
            "parent_checkpoint": "chk02_canonical_ccsr.pt",
            "mechanistic_interventions": [
                "norm_aligned_readout (0 params)",
                "asymmetric_slot_alloc (0 params)",
                "O(d_e)_equivariant_identifier_training (0 params)",
                "plateau_then_polish_lr_schedule",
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
    (ROOT / "results" / "exp_b_phase2c_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "results" / "exp_b_phase2c_predictions.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")
    print(f"\nPromoted {bname} as canonical chk02b_canonical_ccsr.pt (SHA={sha2b[:12]}...)")


if __name__ == "__main__":
    main()
