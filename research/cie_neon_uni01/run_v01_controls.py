"""Checkpoint 2 (v0.1) Matched Modular Controls & Causal Ablation Suite (`run_v01_controls.py`).

Tests Directive 06 §11, §16, §20 from the EXACT same parent checkpoint `chk14r_step350`:
  1. Live causal ablations on canonical `chk21_v01_step500`:
     - Full v0.1 (bridge_open=True, copy_open=True)
     - Ablate PreNormScalarAttentionBridge (bridge_open=False) -> measures G4 r_out MAE & G1/G5 ALU drop
     - Ablate PointerCopyGate (copy_open=False) -> measures CI_GENUS & G0/G1 drop
  2. Matched 100-update training controls from `chk14r_step350`:
     - CTRL-V0-CONTINUED: original v0 (99,429 params, no modular insertion, +100 updates)
     - CTRL-V0.1-NO-BRIDGE: only PointerCopyGate inserted (+100 updates)
     - CTRL-V0.1-NO-COPY: only PreNormScalarAttentionBridge inserted (+100 updates)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from cie_neon_uni01.src.vocab import UnifiedVocab
from cie_neon_uni01.src.model import NEONUNI01Model, UNI01Config
from cie_neon_uni01.src.optimizer import PreservingAdamW, load_checkpoint
from cie_neon_uni01.src.curriculum import build_curriculum, make_batch, Example
from cie_neon_uni01.src.losses_and_eval import (
    compute_unified_loss_and_grads,
    evaluate_free_running,
    run_causal_interventions,
)
from cie_neon_uni01.supervise_boundary import sample_stratified_batch


def eval_g4_mae(model: NEONUNI01Model, g4_items: List[Example], vocab: UnifiedVocab) -> dict:
    """Measure exact continuous Native ALU r_out MAE on unseen G4 range extrapolation (16..24 + 5..11)."""
    errs = []
    exact_05 = 0
    for ex in g4_items:
        p_ids, _ = vocab.encode(ex.prompt)
        out = model.forward(np.array([p_ids], dtype=np.int64), meter_kind="verification")
        r_pred = float(out["r_out"][0, len(p_ids) - 1])
        err = abs(r_pred - float(ex.alu_r_out))
        errs.append(err)
        if err < 0.5:
            exact_05 += 1
    return {
        "n": len(g4_items),
        "g4_r_out_mae": round(float(np.mean(errs)), 3),
        "g4_r_out_median_err": round(float(np.median(errs)), 3),
        "g4_alu_exact_acc": round(exact_05 / max(1, len(g4_items)), 4),
    }


def eval_snapshot(model: NEONUNI01Model, curr: dict, vocab: UnifiedVocab) -> dict:
    ev_g0 = evaluate_free_running(model, curr["G0"], vocab, max_samples=20)
    ev_b = evaluate_free_running(model, curr["polysemy"], vocab)
    ev_g1 = evaluate_free_running(model, curr["G1"], vocab, max_samples=32)
    ev_g3 = evaluate_free_running(model, curr["G3"], vocab, max_samples=24)
    ev_g4 = evaluate_free_running(model, curr["G4"], vocab, max_samples=16)
    ev_g5 = evaluate_free_running(model, curr["G5"], vocab)
    ev_g6 = evaluate_free_running(model, curr["G6"], vocab, max_samples=16)
    ev_g7 = evaluate_free_running(model, curr["G7"], vocab, max_samples=16)
    ev_g8 = evaluate_free_running(model, curr["G8"], vocab, max_samples=12)
    ev_genus = evaluate_free_running(model, curr["genus_cf"], vocab)
    g4_mae = eval_g4_mae(model, curr["G4"], vocab)
    return {
        "G0": round(ev_g0["exact_acc"], 4),
        "B": round(ev_b["exact_acc"], 4),
        "G1": round(ev_g1["exact_acc"], 4),
        "G1_alu": round(ev_g1["alu_native_acc"], 4),
        "G3": round(ev_g3["exact_acc"], 4),
        "G4": round(ev_g4["exact_acc"], 4),
        "G4_mae": g4_mae["g4_r_out_mae"],
        "G4_alu": g4_mae["g4_alu_exact_acc"],
        "G5_alu": round(ev_g5["alu_native_acc"], 4),
        "G6_alu": round(ev_g6["alu_native_acc"], 4),
        "G7": round(ev_g7["exact_acc"], 4),
        "G7_distinct": ev_g7["distinct_preds"],
        "G8_alu": round(ev_g8["alu_native_acc"], 4),
        "CI_GENUS": round(ev_genus["exact_acc"], 4),
    }


def run_matched_from_350(name: str, steps: int = 100) -> dict:
    t0 = time.time()
    parent_p = ROOT / "checkpoints" / "chk14r_step350"
    meta = json.loads(parent_p.with_suffix(".json").read_text(encoding="utf-8"))
    vocab = UnifiedVocab.from_dict(meta["vocab"])
    cfg = UNI01Config(**meta["config"])
    model = NEONUNI01Model(cfg)
    opt = PreservingAdamW(model.params, lr=0.0025, weight_decay=0.03)
    rng = np.random.default_rng(cfg.seed)
    load_checkpoint(parent_p, model, opt, rng)

    ins_rng = np.random.default_rng(20261204)
    if name == "CTRL-V0.1-NO-BRIDGE":
        model.insert_v01_modules(vocab, ins_rng, enable_scalar_bridge=False, enable_pointer_copy=True)
        model.params["copy_scale"][0] = 0.55
        model.params["b_copy_g"][0] = 0.6
    elif name == "CTRL-V0.1-NO-COPY":
        model.insert_v01_modules(vocab, ins_rng, enable_scalar_bridge=True, enable_pointer_copy=False)
        model.params["bridge_scale"][:2] = 1.0
        model.params["b_blend"][:2] = 1.8
    # CTRL-V0-CONTINUED keeps original v0 (99,429 params) untouched

    curr = build_curriculum()
    by_stage: Dict[str, List[Example]] = {}
    for ex in curr["train"]:
        by_stage.setdefault(ex.stage, []).append(ex)
    by_stage["G"] = curr["stage_g_train"]

    sw = {"A": 2, "B": 6, "C": 7, "D": 7, "E": 3, "F": 5, "G": 4}
    opt.lr = 0.0025
    opt.weight_decay = 0.03
    for step in range(steps):
        if step == 75:
            opt.lr = 0.0018
        b_ex = sample_stratified_batch(by_stage, sw, 40, rng)
        batch = make_batch(b_ex, vocab)
        _, grads = compute_unified_loss_and_grads(model, batch, w_type=0.15, w_concept=0.45, w_alu=1.4)
        opt.step(model.params, grads)

    snap = eval_snapshot(model, curr, vocab)
    elapsed = round(time.time() - t0, 2)
    print(f"[{name:20s}] ({elapsed:5.1f}s) params={model.count_parameters()['total_trainable']:,} | {snap}")
    return {
        "control": name,
        "params": model.count_parameters()["total_trainable"],
        "steps_from_350": steps,
        "elapsed_sec": elapsed,
        "metrics": snap,
        "flop_meter": model.meter.to_dict(),
    }


def main() -> None:
    vocab = UnifiedVocab()
    curr = build_curriculum()

    # 1. Live Causal Ablations on Canonical chk21_v01_step500 (if present, else chk20_v01_step475)
    canon_p = ROOT / "checkpoints" / "chk21_v01_step500"
    if not canon_p.with_suffix(".json").exists():
        canon_p = ROOT / "checkpoints" / "chk20_v01_step475"
    meta = json.loads(canon_p.with_suffix(".json").read_text(encoding="utf-8"))
    model = NEONUNI01Model(UNI01Config(**meta["config"]))
    opt = PreservingAdamW(model.params)
    rng = np.random.default_rng(0)
    load_checkpoint(canon_p, model, opt, rng)

    live_ablations = {}
    for label, b_open, c_open in [
        ("FULL_V01", True, True),
        ("ABLATE_BRIDGE_OFF", False, True),
        ("ABLATE_COPY_OFF", True, False),
        ("ABLATE_BOTH_OFF", False, False),
    ]:
        model.cfg.bridge_open = b_open
        model.cfg.copy_open = c_open
        snap = eval_snapshot(model, curr, vocab)
        live_ablations[label] = snap
        print(f"[LIVE {label:18s}] {snap}")
    model.cfg.bridge_open = True
    model.cfg.copy_open = True

    # 2. Matched 100-update training controls from chk14r_step350
    trained_controls = {}
    for cname in ("CTRL-V0-CONTINUED", "CTRL-V0.1-NO-BRIDGE", "CTRL-V0.1-NO-COPY"):
        trained_controls[cname] = run_matched_from_350(cname, steps=100)

    out = {
        "canonical_ckpt_audited": canon_p.stem,
        "live_modular_ablations": live_ablations,
        "matched_100step_controls_from_350": trained_controls,
    }
    out_p = ROOT / "results" / "chk2_v01_controls_and_ablations.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Checkpoint 2 controls & live ablations to {out_p}")


if __name__ == "__main__":
    main()
