"""Active Developmental Supervision Boundary Runner (25-update increments).

Loads a complete 9-component developmental checkpoint, executes exactly N=25
supervised optimizer updates under explicit curriculum/hyperparameter/preservation
decisions, evaluates free-running generation, native ALU execution, workspace
activity, geometry, routing, and 4 causal interventions, and persists the new
checkpoint + structured supervision log.
"""

from __future__ import annotations

import argparse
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
from cie_neon_uni01.src.optimizer import (
    PreservingAdamW,
    SplitTransactionManager,
    save_checkpoint,
    load_checkpoint,
)
from cie_neon_uni01.src.curriculum import build_curriculum, make_batch, Example
from cie_neon_uni01.src.losses_and_eval import (
    compute_unified_loss_and_grads,
    evaluate_free_running,
    inspect_geometry_and_routing,
    run_causal_interventions,
)


def parse_stage_weights(spec: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        out[k.strip().upper()] = float(v)
    return out


def sample_stratified_batch(
    by_stage: Dict[str, List[Example]],
    stage_weights: Dict[str, float],
    batch_size: int,
    rng: np.random.Generator,
) -> List[Example]:
    active = [(s, w) for s, w in stage_weights.items() if w > 0 and s in by_stage and len(by_stage[s]) > 0]
    stages = [s for s, _ in active]
    probs = np.array([w for _, w in active], dtype=np.float64)
    probs /= np.sum(probs)
    chosen_stages = rng.choice(stages, size=batch_size, p=probs)
    batch: List[Example] = []
    for s in chosen_stages:
        pool = by_stage[str(s)]
        batch.append(pool[int(rng.integers(0, len(pool)))])
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-ckpt", required=True)
    ap.add_argument("--to-ckpt", required=True)
    ap.add_argument("--log-out", required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--w-type", type=float, default=0.15)
    ap.add_argument("--w-concept", type=float, default=0.12)
    ap.add_argument("--w-alu", type=float, default=0.35)
    ap.add_argument("--stage-weights", type=str, default="A:2,B:2,C:3,D:2,E:2,F:2")
    ap.add_argument("--mode", choices=("standard", "stage_g_preserve", "stage_g_unconstrained", "v01_preserve"), default="standard")
    ap.add_argument("--eps-max", type=float, default=0.10)
    ap.add_argument("--reclaim-pathway", type=int, default=-1)
    ap.add_argument("--boost-alu-access", action="store_true")
    ap.add_argument("--align-num-torus", action="store_true")
    ap.add_argument("--train-v01-only", action="store_true")
    ap.add_argument("--reopen-v01-gates", action="store_true")
    ap.add_argument("--note", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    from_path = ROOT / args.from_ckpt
    to_path = ROOT / args.to_ckpt
    log_path = ROOT / args.log_out

    meta_prev = json.loads(from_path.with_suffix(".json").read_text(encoding="utf-8"))
    vocab = UnifiedVocab.from_dict(meta_prev["vocab"])
    cfg = UNI01Config(**meta_prev["config"])
    model = NEONUNI01Model(cfg)
    opt = PreservingAdamW(model.params, lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(cfg.seed)
    meta_loaded = load_checkpoint(from_path, model, opt, rng)

    # Restore cumulative flop accounting & K_dev
    prev_fm = meta_loaded.get("flop_meter", {})
    model.meter.forward_flops = float(prev_fm.get("forward_flops", 0.0))
    model.meter.backward_flops = float(prev_fm.get("backward_flops", 0.0))
    model.meter.generation_flops = float(prev_fm.get("generation_flops", 0.0))
    model.meter.observation_flops = float(prev_fm.get("observation_flops", 0.0))
    model.meter.verification_flops = float(prev_fm.get("verification_flops", 0.0))
    model.meter.rollback_count = int(prev_fm.get("rollback_count", 0))
    model.meter.forward_tokens = int(prev_fm.get("forward_tokens", 0))
    model.meter.backward_tokens = int(prev_fm.get("backward_tokens", 0))

    txn = SplitTransactionManager()
    txn.k_dev = list(meta_loaded.get("k_dev", []))
    cursor = int(meta_loaded.get("curriculum_cursor", 0))

    # Apply supervisor's chosen LR & WD for this boundary
    opt.lr = args.lr
    opt.weight_decay = args.wd

    intervention_info = None
    if args.reclaim_pathway >= 0:
        intervention_info = model.reclaim_pathway_asymmetric(args.reclaim_pathway, rng)
    if args.boost_alu_access:
        old_wnorm = float(np.linalg.norm(model.params["W_alu_out"]))
        old_bgate = float(model.params["b_alu_gate"][0])
        model.params["W_alu_out"] *= 2.5
        model.params["b_alu_gate"][0] = 0.5
        intervention_info = {
            "type": "direct_alu_accessibility_edit",
            "W_alu_out_scale": 2.5,
            "old_W_alu_out_norm": round(old_wnorm, 4),
            "new_W_alu_out_norm": round(float(np.linalg.norm(model.params["W_alu_out"])), 4),
            "old_b_alu_gate": round(old_bgate, 4),
            "new_b_alu_gate": 0.5,
        }
    if args.align_num_torus:
        # CIE Direct Representational Edit (Phase VIII S3 + NEON11 phase-torus geometry):
        # Embed exact 5D numerical phase-torus [n/32, sin(2pi n/16), cos(2pi n/16), sin(2pi n/64), cos(2pi n/64)]
        # into dims 59..63 of number token rows (0..63 & zero..twenty), and align W_alu_out[10:15, 59:64] = I * 1.5
        # without overwriting lexical/conceptual dims 0..58!
        from cie_neon_uni01.src.vocab import WORD_TO_INT
        import math
        edited_tokens = 0
        for tok, val in WORD_TO_INT.items():
            if tok in vocab.tok2id:
                tid = vocab.tok2id[tok]
                a16 = 2.0 * math.pi * val / 16.0
                a64 = 2.0 * math.pi * val / 64.0
                model.params["E"][tid, 59:64] = np.array(
                    [val / 32.0, math.sin(a16), math.cos(a16), math.sin(a64), math.cos(a64)],
                    dtype=np.float64,
                ) * 0.65
                edited_tokens += 1
        # Align ALU phase-torus output features (indices 10..14) directly to embedding torus dims 59..63!
        model.params["W_alu_out"][10:15, 59:64] += np.eye(5, dtype=np.float64) * 1.8
        model.params["b_alu_gate"][0] = max(float(model.params["b_alu_gate"][0]), 0.8)
        intervention_info = {
            "type": "direct_numerical_torus_alignment",
            "edited_number_tokens": edited_tokens,
            "torus_dims": [59, 60, 61, 62, 63],
            "alu_torus_bridge_gain": 1.8,
        }
    if args.reopen_v01_gates:
        # CIE Direct Gate-Reopening Intervention: clear locked negative W_blend / w_copy_g AND their Adam moments
        # (prevents CIE-FV02 momentum leakage from immediately re-locking the gate on step 1!)
        model.params["W_blend"][:] = 0.0
        model.params["b_blend"][:2] = 2.0
        model.params["b_blend"][2:] = -3.0
        model.params["bridge_scale"][:2] = 1.2
        model.params["bridge_scale"][2:] = 0.0
        model.params["w_copy_g"][:] = 0.0
        model.params["b_copy_g"][0] = 0.8
        model.params["copy_scale"][0] = 0.65
        for gk in ("W_blend", "b_blend", "bridge_scale", "w_copy_g", "b_copy_g", "copy_scale"):
            if gk in opt.m:
                opt.m[gk][:] = 0.0
                opt.v[gk][:] = 0.0
        intervention_info = {
            "type": "direct_v01_gate_reopen_clean",
            "reason": "Cleared locked negative W_blend & Adam momentum (CIE-FV02 momentum leakage) after s_r aligned to exact [24.0, 11.0], [7.0, 5.0], [4.0, 3.0]",
            "bridge_scale": [1.2, 1.2, 0.0, 0.0],
            "copy_scale": 0.65,
        }

    curr = build_curriculum()
    by_stage: Dict[str, List[Example]] = {}
    for ex in curr["train"]:
        by_stage.setdefault(ex.stage, []).append(ex)
    by_stage["G"] = curr["stage_g_train"]
    stage_weights = parse_stage_weights(args.stage_weights)

    # Multi-constraint incumbent anchor panels for preservation modes
    inc_lang_panel: List[Example] = by_stage["A"][:8] + by_stage["E"][:6]
    inc_poly_panel: List[Example] = by_stage["B"][:12]
    inc_math_panel: List[Example] = by_stage["C"][:10] + by_stage["D"][:8] + by_stage["F"][:8]
    inc_lang_batch = make_batch(inc_lang_panel, vocab)
    inc_poly_batch = make_batch(inc_poly_panel, vocab)
    inc_math_batch = make_batch(inc_math_panel, vocab)

    if args.mode in ("stage_g_preserve", "v01_preserve"):
        opt.set_anchor(model.params)
        inc_l0, _ = compute_unified_loss_and_grads(
            model, inc_lang_batch, w_type=args.w_type, w_concept=args.w_concept, w_alu=0.0
        )
        inc_p0, _ = compute_unified_loss_and_grads(
            model, inc_poly_batch, w_type=args.w_type, w_concept=args.w_concept, w_alu=0.0
        )
        inc_m0, _ = compute_unified_loss_and_grads(
            model, inc_math_batch, w_type=args.w_type, w_concept=0.0, w_alu=1.0
        )
        inc_lang_base = inc_l0["total_loss"]
        inc_poly_base = inc_p0["total_loss"]
        inc_math_base = inc_m0["total_loss"]
    else:
        opt.clear_anchor()
        inc_lang_base = None
        inc_poly_base = None
        inc_math_base = None

    v01_keys = {
        "W_rq", "W_rk", "W_reg_bridge", "W_blend", "b_blend", "bridge_scale",
        "W_qc", "W_kc", "w_copy_g", "b_copy_g", "copy_scale",
    }
    frozen_keys = (set(model.params.keys()) - v01_keys) if args.train_v01_only else None

    step_logs = []
    proj_hits = 0
    for s in range(args.steps):
        batch_ex = sample_stratified_batch(by_stage, stage_weights, args.batch_size, rng)
        batch = make_batch(batch_ex, vocab)
        losses, grads = compute_unified_loss_and_grads(
            model, batch, w_type=args.w_type, w_concept=args.w_concept, w_alu=args.w_alu
        )

        if args.train_v01_only:
            opt_stat = opt.step(model.params, grads, frozen_keys=frozen_keys)
        elif args.mode in ("stage_g_preserve", "v01_preserve"):
            il, ig_lang = compute_unified_loss_and_grads(
                model, inc_lang_batch, w_type=args.w_type, w_concept=args.w_concept, w_alu=0.0
            )
            im, ig_math = compute_unified_loss_and_grads(
                model, inc_math_batch, w_type=args.w_type, w_concept=0.0, w_alu=1.0
            )
            budget = 0.04
            s_lang = 0.008 if (il["total_loss"] > inc_lang_base + 0.5 * budget) else 0.0
            s_math = 0.008 if (im["total_loss"] > inc_math_base + 0.5 * budget) else 0.0
            if args.mode == "v01_preserve":
                ip, ig_poly = compute_unified_loss_and_grads(
                    model, inc_poly_batch, w_type=args.w_type, w_concept=args.w_concept, w_alu=0.0
                )
                s_poly = 0.008 if (ip["total_loss"] > inc_poly_base + 0.5 * budget) else 0.0
                opt_stat = opt.step(
                    model.params, grads,
                    incumbent_grads=[ig_lang, ig_poly, ig_math],
                    slacks=[s_lang, s_poly, s_math],
                    eps_max=args.eps_max,
                )
            else:
                opt_stat = opt.step(
                    model.params, grads,
                    incumbent_grads=[ig_lang, ig_math], slacks=[s_lang, s_math], eps_max=0.08,
                )
            proj_hits += int(opt_stat["proj_active"])
            opt_stat["inc_lang_loss"] = round(il["total_loss"], 5)
            opt_stat["inc_math_loss"] = round(im["total_loss"], 5)
        else:
            opt_stat = opt.step(model.params, grads)

        cursor += 1
        if s in (0, args.steps // 2, args.steps - 1):
            step_logs.append({
                "update": opt.step_count,
                **{k: round(v, 5) for k, v in losses.items()},
                "grad_norm": round(opt_stat["grad_norm"], 4),
                "disp_norm": round(opt_stat["disp_norm"], 5),
                "m_norm": round(opt_stat["m_norm"], 4),
                "v_norm": round(opt_stat["v_norm"], 5),
                "proj_active": opt_stat["proj_active"],
            })

    # Comprehensive Free-Running Evaluation across Structural Generality Splits
    eval_results = {
        "G0_defs_syll": evaluate_free_running(model, curr["G0"], vocab, max_samples=20),
        "B_polysemy_held": evaluate_free_running(model, curr["polysemy"], vocab),
        "G1_math_held": evaluate_free_running(model, curr["G1"], vocab, max_samples=32),
        "G2_phrasing": evaluate_free_running(model, curr["G2"], vocab, max_samples=20),
        "G3_comp_syll": evaluate_free_running(model, curr["G3"], vocab, max_samples=24),
        "G4_range_extrap": evaluate_free_running(model, curr["G4"], vocab, max_samples=16),
        "G5_word_math": evaluate_free_running(model, curr["G5"], vocab),
        "G6_novel_fn": evaluate_free_running(model, curr["G6"], vocab, max_samples=16),
        "G8_multiturn": evaluate_free_running(model, curr["G8"], vocab, max_samples=12),
        "G7_stage_g": evaluate_free_running(model, curr["G7"], vocab, max_samples=16),
    }

    geom = inspect_geometry_and_routing(model, curr["train"] + curr["polysemy"], vocab)
    ci = run_causal_interventions(model, vocab, curr)

    # Probe exact iconic developmental targets from assignment Section 8
    iconic_prompts = [
        ("math_words", "<BOS> <Q> what is seven plus five ? <A>", None),
        ("math_digits", "<BOS> <Q> what is 7 plus 5 ? <A>", None),
        ("define_dax", "<BOS> <Q> define dax as twice x plus 3 . what is dax of 4 ? <A>", None),
        ("syllogism_sq", "<BOS> <Q> a square is a rectangle . a rectangle has four right angles . does a square have four right angles ? <A>", None),
        ("poly_bank_river", "<BOS> <Q> in water near the bank , what is bank ? <A>", None),
        ("poly_bank_money", "<BOS> <Q> in my money in the bank , what is bank ? <A>", None),
        ("multiturn_x", "<BOS> <Q> what is x plus 5 ? <A>", "<BOS> <TURN> let x be 7 . <EOS>"),
        ("discover_blick", "<BOS> <Q> what is blick of 5 and 3 ? <A>", None),
    ]
    iconic_outputs = {}
    for label, prompt, t1 in iconic_prompts:
        ws_i = None
        if t1 is not None:
            t1_ids, _ = vocab.encode(t1)
            ws_i = model.forward(np.array([t1_ids], dtype=np.int64), meter_kind="observation")["ws_final"]
        p_ids, _ = vocab.encode(prompt)
        g = model.generate(p_ids, vocab, max_new_tokens=18, ws_init=ws_i)
        iconic_outputs[label] = {
            "prompt": prompt,
            "turn1": t1,
            "generated": g["generated_text"],
            "eos": g["eos_reached"],
            "alu_r_out": round(g["alu_r_out_at_prompt_end"], 3),
            "alu_regs": [round(float(v), 2) for v in g["alu_regs_at_prompt_end"]],
            "route_probs": [round(float(v), 3) for v in g["route_probs_at_prompt_end"]],
            "g_mem_out": round(g["g_mem_out_at_prompt_end"], 3),
        }

    elapsed = time.time() - t0
    summary = {
        "step_end": opt.step_count,
        "steps_run": args.steps,
        "mode": args.mode,
        "lr": args.lr,
        "wd": args.wd,
        "stage_weights": stage_weights,
        "intervention": intervention_info,
        "proj_hits": proj_hits,
        "note": args.note,
        "elapsed_sec": round(elapsed, 2),
        "step_logs": step_logs,
        "eval_summary": {
            k: {
                "n": v["n"],
                "exact_acc": round(v["exact_acc"], 4),
                "eos_rate": round(v["eos_rate"], 4),
                "distinct_preds": int(v["distinct_preds"]),
                "alu_native_acc": None if v["alu_native_acc"] is None else round(v["alu_native_acc"], 4),
            }
            for k, v in eval_results.items()
        },
        "geometry": geom,
        "causal_interventions": ci,
        "iconic_samples": iconic_outputs,
        "flop_meter": model.meter.to_dict(),
    }

    txn.k_dev.append({
        "boundary_step": opt.step_count,
        "mode": args.mode,
        "note": args.note,
        "eval_acc": {k: v["exact_acc"] for k, v in summary["eval_summary"].items()},
    })

    sha = save_checkpoint(
        to_path, model, opt, rng, vocab,
        curriculum_cursor=cursor, k_dev=txn.k_dev,
        metadata={"step": opt.step_count, "mode": args.mode, "note": args.note},
    )
    summary["checkpoint_sha256"] = sha
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact console dashboard for active developmental supervision
    print(f"=== SUPERVISION BOUNDARY: Step {opt.step_count} ({elapsed:.1f}s, mode={args.mode}, lr={args.lr}, wd={args.wd}) ===")
    print(f"Losses: {step_logs[0]['total_loss']:.4f} -> {step_logs[-1]['total_loss']:.4f} "
          f"(lm={step_logs[-1]['lm_loss']:.4f}, type={step_logs[-1]['type_loss']:.4f}, "
          f"concept={step_logs[-1]['concept_loss']:.4f}, alu={step_logs[-1]['alu_loss']:.4f})")
    print("Free-Running Exact Acc:",
          " | ".join(f"{k.split('_')[0]}={v['exact_acc']:.3f}" for k, v in summary["eval_summary"].items()))
    print(f"Native ALU Acc: G1={summary['eval_summary']['G1_math_held']['alu_native_acc']} | "
          f"G3={summary['eval_summary']['G3_comp_syll']['alu_native_acc']} | "
          f"G4={summary['eval_summary']['G4_range_extrap']['alu_native_acc']} | "
          f"G5={summary['eval_summary']['G5_word_math']['alu_native_acc']} | "
          f"G6={summary['eval_summary']['G6_novel_fn']['alu_native_acc']} | "
          f"G8={summary['eval_summary']['G8_multiturn']['alu_native_acc']} | "
          f"G7_distinct={summary['eval_summary']['G7_stage_g']['distinct_preds']}/{summary['eval_summary']['G7_stage_g']['n']}")
    if model.cfg.use_scalar_bridge or model.cfg.use_pointer_copy:
        bs = [round(float(x), 3) for x in model.params.get("bridge_scale", np.zeros(4))]
        cs = round(float(model.params.get("copy_scale", np.zeros(1))[0]), 3)
        print(f"v0.1 Modular Scales: bridge_scale(x4)={bs} | copy_scale(x16)={cs}")
    print(f"Geometry: ||E||={geom['E_frobenius_norm']}, rankE={geom['E_effective_rank']}, "
          f"rankH={geom['H_effective_rank']}, type_acc={geom['anlu_type_acc']}, "
          f"ws_u={geom['ws_mean_usage']}, g_mem={geom['g_mem_out_mean']}, "
          f"poly_cross_cos={geom['polysemy_cross_sense_cos']}")
    print(f"Causal Interventions: CI_ALU(shift={ci['CI_ALU']['output_shift_rate']:.2f}, exact={ci['CI_ALU']['exact_new_value_rate']:.2f}) | "
          f"CI_WS(flip={ci['CI_WS']['flip_rate']:.2f}, exact={ci['CI_WS']['both_exact_rate']:.2f}) | "
          f"CI_TR(open={ci['CI_TR']['open_exact_acc']:.3f} -> Wtr0={ci['CI_TR']['ablated_Wtr0_exact_acc']:.3f}) | "
          f"CI_GENUS={ci['CI_GENUS']['exact_acc']:.2f}")
    print("Iconic Free-Running Generations:")
    for lbl, info in iconic_outputs.items():
        print(f"  [{lbl:15s}] -> '{info['generated']}' (eos={info['eos']}, r_out={info['alu_r_out']}, regs={info['alu_regs'][:2]})")


if __name__ == "__main__":
    main()
