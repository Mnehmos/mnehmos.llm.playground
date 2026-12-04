"""Matched Experimental Controls Suite (Section 15 of CIE-NEON-UNI01 Registration).

Runs all 6 matched ablation & curriculum controls at identical parameter budget (~99K),
identical seed (20261203), identical batch size (32), and identical optimizer steps (150 updates
on Stages A-F + 25 updates on Stage G for CTRL-PROG-ONLY), metering exact FLOPs, free-running
accuracy across G0-G8, geometry, and causal interventions.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from cie_neon_uni01.src.vocab import UnifiedVocab, WORD_TO_INT
from cie_neon_uni01.src.model import NEONUNI01Model, UNI01Config, ConventionalLM
from cie_neon_uni01.src.optimizer import PreservingAdamW
from cie_neon_uni01.src.curriculum import build_curriculum, make_batch, Example
from cie_neon_uni01.src.losses_and_eval import (
    compute_unified_loss_and_grads,
    compute_conv_lm_loss_and_grads,
    evaluate_free_running,
    inspect_geometry_and_routing,
    run_causal_interventions,
)


def sample_stage_batch(by_stage: Dict[str, List[Example]], weights: Dict[str, float],
                       batch_size: int, rng: np.random.Generator) -> List[Example]:
    active = [(s, w) for s, w in weights.items() if w > 0 and s in by_stage and len(by_stage[s]) > 0]
    stages = [s for s, _ in active]
    probs = np.array([w for _, w in active], dtype=np.float64)
    probs /= np.sum(probs)
    chosen = rng.choice(stages, size=batch_size, p=probs)
    return [by_stage[str(s)][int(rng.integers(0, len(by_stage[str(s)])))] for s in chosen]


def apply_torus_init(model: NEONUNI01Model, vocab: UnifiedVocab) -> None:
    """Apply identical 5D numerical phase-torus alignment as canonical learner for fair comparison."""
    for tok, val in WORD_TO_INT.items():
        if tok in vocab.tok2id:
            tid = vocab.tok2id[tok]
            a16 = 2.0 * math.pi * val / 16.0
            a64 = 2.0 * math.pi * val / 64.0
            model.params["E"][tid, 59:64] = np.array(
                [val / 32.0, math.sin(a16), math.cos(a16), math.sin(a64), math.cos(a64)],
                dtype=np.float64,
            ) * 0.65
    if model.cfg.alu_open:
        model.params["W_alu_out"][10:15, 59:64] += np.eye(5, dtype=np.float64) * 1.8
        model.params["b_alu_gate"][0] = 0.8


def run_control(name: str, steps: int = 150, batch_size: int = 32) -> dict:
    t0 = time.time()
    vocab = UnifiedVocab()
    true_curr = build_curriculum(shuffle_definitions=False)
    train_curr = build_curriculum(shuffle_definitions=(name == "CTRL-SHUFFLE-DEF"))

    by_stage: Dict[str, List[Example]] = {}
    for ex in train_curr["train"]:
        by_stage.setdefault(ex.stage, []).append(ex)
    by_stage["G"] = train_curr["stage_g_train"]

    rng = np.random.default_rng(20261203)
    stage_weights = {"A": 2, "B": 4, "C": 6, "D": 5, "E": 2, "F": 4}

    is_conv = (name == "CTRL-CONV-LM")
    if is_conv:
        model = ConventionalLM(seed=20261203)
        opt = PreservingAdamW(model.params, lr=0.006, weight_decay=0.05)
        for step in range(steps):
            if step == 100:
                opt.lr = 0.003
            b_ex = sample_stage_batch(by_stage, stage_weights, batch_size, rng)
            batch = make_batch(b_ex, vocab)
            losses, grads = compute_conv_lm_loss_and_grads(model, batch)
            opt.step(model.params, grads)
    else:
        cfg = UNI01Config(
            seed=20261203,
            alu_open=(name != "CTRL-NO-ALU"),
            transport_open=(name != "CTRL-NO-TRANSPORT"),
            workspace_open=(name != "CTRL-NO-WORKSPACE"),
            routed_open=(name != "CTRL-PROG-ONLY"),
        )
        model = NEONUNI01Model(cfg)
        if name != "CTRL-NO-TORUS-INIT":
            apply_torus_init(model, vocab)
        opt = PreservingAdamW(model.params, lr=0.006, weight_decay=0.05)
        use_aux = True
        w_alu = 1.0 if cfg.alu_open else 0.0
        for step in range(steps):
            if step == 100:
                opt.lr = 0.003
            b_ex = sample_stage_batch(by_stage, stage_weights, batch_size, rng)
            batch = make_batch(b_ex, vocab)
            losses, grads = compute_unified_loss_and_grads(
                model, batch, w_type=0.15, w_concept=0.30, w_alu=w_alu, use_aux=use_aux
            )
            opt.step(model.params, grads)

        # For CTRL-PROG-ONLY vs UNI01-HYBRID-MATCHED, also run 25 steps of Stage G (blick) with selective replay
        if name in ("CTRL-PROG-ONLY", "UNI01-HYBRID-150"):
            opt.lr = 0.003
            g_weights = {"G": 10, "A": 2, "B": 2, "C": 4, "D": 3, "E": 2, "F": 3}
            for _ in range(25):
                b_ex = sample_stage_batch(by_stage, g_weights, batch_size, rng)
                batch = make_batch(b_ex, vocab)
                losses, grads = compute_unified_loss_and_grads(
                    model, batch, w_type=0.15, w_concept=0.25, w_alu=w_alu, use_aux=True
                )
                opt.step(model.params, grads)

    # Always evaluate on the TRUE unshuffled curriculum & true genus counterfactuals!
    eval_out = {
        "G0_defs_syll": evaluate_free_running(model, true_curr["G0"], vocab, max_samples=20),
        "B_polysemy_held": evaluate_free_running(model, true_curr["polysemy"], vocab),
        "G1_math_held": evaluate_free_running(model, true_curr["G1"], vocab, max_samples=32),
        "G3_comp_syll": evaluate_free_running(model, true_curr["G3"], vocab, max_samples=24),
        "G6_novel_fn": evaluate_free_running(model, true_curr["G6"], vocab, max_samples=16),
        "G8_multiturn": evaluate_free_running(model, true_curr["G8"], vocab, max_samples=12),
        "G7_stage_g": evaluate_free_running(model, true_curr["G7"], vocab, max_samples=16),
    }

    geom = None if is_conv else inspect_geometry_and_routing(model, true_curr["train"] + true_curr["polysemy"], vocab)
    ci = None if is_conv else run_causal_interventions(model, vocab, true_curr)
    ci_genus = evaluate_free_running(model, true_curr["genus_cf"], vocab)

    elapsed = time.time() - t0
    res = {
        "control": name,
        "params": model.count_parameters()["total_trainable"],
        "steps": steps + (25 if name in ("CTRL-PROG-ONLY", "UNI01-HYBRID-150") else 0),
        "elapsed_sec": round(elapsed, 2),
        "final_loss": round(float(losses["total_loss"]), 4),
        "eval_acc": {k: round(v["exact_acc"], 4) for k, v in eval_out.items()},
        "alu_native_acc": {
            k: (None if v["alu_native_acc"] is None else round(v["alu_native_acc"], 4))
            for k, v in eval_out.items()
        },
        "ci_genus_acc": round(ci_genus["exact_acc"], 4),
        "causal_interventions": None if ci is None else {
            "CI_ALU_shift": ci["CI_ALU"]["output_shift_rate"],
            "CI_ALU_exact": ci["CI_ALU"]["exact_new_value_rate"],
            "CI_WS_flip": ci["CI_WS"]["flip_rate"],
            "CI_WS_exact": ci["CI_WS"]["both_exact_rate"],
            "CI_TR_open": ci["CI_TR"]["open_exact_acc"],
            "CI_TR_ablated": ci["CI_TR"]["ablated_Wtr0_exact_acc"],
        },
        "geometry": geom,
        "flop_meter": model.meter.to_dict(),
    }
    print(f"[{name:18s}] ({elapsed:5.1f}s) params={res['params']:,} | "
          f"G0={res['eval_acc']['G0_defs_syll']:.3f} B={res['eval_acc']['B_polysemy_held']:.3f} "
          f"G1={res['eval_acc']['G1_math_held']:.3f} G3={res['eval_acc']['G3_comp_syll']:.3f} "
          f"G7={res['eval_acc']['G7_stage_g']:.3f} G8={res['eval_acc']['G8_multiturn']:.3f} "
          f"genus={res['ci_genus_acc']:.2f} | G1_alu={res['alu_native_acc']['G1_math_held']}")
    return res


def main() -> None:
    controls = [
        "UNI01-HYBRID-150",
        "CTRL-CONV-LM",
        "CTRL-NO-ALU",
        "CTRL-NO-TRANSPORT",
        "CTRL-NO-WORKSPACE",
        "CTRL-SHUFFLE-DEF",
        "CTRL-PROG-ONLY",
    ]
    all_res = {}
    for name in controls:
        all_res[name] = run_control(name, steps=150, batch_size=32)

    out_path = ROOT / "results" / "matched_controls_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"Saved matched controls suite results to {out_path}")


if __name__ == "__main__":
    main()
