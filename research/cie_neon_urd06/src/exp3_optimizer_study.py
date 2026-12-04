"""
CIE-URD-06 Checkpoint 2 — Priority 3: Multi-Seed x Multi-Vocab Optimizer & State-Transition Study
=================================================================================================
Rigorously tests all 6 embedding-row optimizers across:
  - 3 independent seeds ([101, 202, 303]) x 2 vocab populations (V=128 small, V=512 large)
  - Real coupled tied-LM softmax cross-entropy gradients (g_u = p(u)*h_t where p = softmax(h_t @ E^T))
  - Isolating adaptive normalization (adam_no_wd) vs weight decay (active_wd_only) vs sparse updates
  - Phase A (600 steps): unseen-token cosine collapse & norm preservation
  - Phase B (step 601..650): INACTIVE -> ACTIVE transition (measuring first-activation overshoot ratio
    vs exact 1.000x under `per_token_step` and 50-step target CE convergence!)
  - Phase C (step 651..750): ACTIVE -> INACTIVE transition (measuring stale-moment drift when
    previously trained tokens go silent!)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "portable"))
from sparse_tail_adamw import SparseTailAdamWNumPy, qualify_embedding_geometry

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def softmax_2d(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_single_trial(mode: str, V: int, D: int, seed: int) -> Dict[str, float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    E_raw = rng.normal(0.0, 1.0, size=(V, D))
    E = 2.0 * E_raw / np.linalg.norm(E_raw, axis=1, keepdims=True)

    n_unseen = 8 if V == 128 else 32
    unseen_ids = np.arange(V - n_unseen, V)
    seen_ids = np.arange(0, V - n_unseen)
    # Fixed semantic subspace centers for seen targets so softmax hidden states have realistic anisotropy
    base_dir = rng.normal(0.0, 1.0, size=(D,))
    base_dir /= np.linalg.norm(base_dir)
    class_dirs = rng.normal(0.0, 1.0, size=(V, D))
    class_dirs = class_dirs / np.linalg.norm(class_dirs, axis=1, keepdims=True)
    # Realistic positive mean bias in RMSNormed Transformer hidden states (||h|| ~= sqrt(D) = 8)
    H_proto = 3.0 * base_dir[None, :] + 5.0 * class_dirs

    opt = SparseTailAdamWNumPy(V, D, mode=mode, lr=3e-3, beta1=0.9, beta2=0.999, weight_decay=0.08)
    B = 32

    # --- Phase A: 600 steps where `unseen_ids` NEVER appear in batch ---
    for _ in range(600):
        y = rng.choice(seen_ids, size=B)
        h = H_proto[y] + rng.normal(0.0, 0.3, size=(B, D))
        logits = h @ E.T
        probs = softmax_2d(logits)
        dlm = probs.copy()
        dlm[np.arange(B), y] -= 1.0
        dlm /= float(B)
        g = dlm.T @ h  # exact tied-LM gradient on ALL V rows!
        act = np.zeros(V, dtype=bool)
        act[y] = True
        E, _ = opt.step_embedding(E, g, act)

    geo_A = qualify_embedding_geometry(E, unseen_ids)

    # --- Phase B: INACTIVE -> ACTIVE transition on first half of `unseen_ids` ---
    wake_ids = unseen_ids[: n_unseen // 2]
    stay_unseen = unseen_ids[n_unseen // 2 :]
    E_before_wake = E.copy()
    first_wake_ratio = 0.0
    wake_loss_after_25 = 0.0

    for step_b in range(1, 31):
        y = rng.choice(wake_ids, size=B) if step_b == 1 else rng.choice(np.concatenate([seen_ids[:24], wake_ids]), size=B)
        h = H_proto[y] + rng.normal(0.0, 0.2, size=(B, D))
        probs = softmax_2d(h @ E.T)
        dlm = probs.copy()
        dlm[np.arange(B), y] -= 1.0
        dlm /= float(B)
        g = dlm.T @ h
        act = np.zeros(V, dtype=bool)
        act[y] = True
        E_next, _ = opt.step_embedding(E, g, act)
        if step_b == 1:
            # Measure exact coordinate displacement / lr on newly awakened tokens
            first_wake_ratio = float(np.mean(np.abs(E_next[wake_ids] - E[wake_ids])) / 3e-3)
        E = E_next
        if step_b == 25:
            pw = softmax_2d(H_proto[wake_ids] @ E.T)
            wake_loss_after_25 = float(np.mean(-np.log(np.clip(pw[np.arange(len(wake_ids)), wake_ids], 1e-12, 1.0))))

    # --- Phase C: ACTIVE -> INACTIVE transition (wake_ids go silent for 100 steps!) ---
    E_before_sleep = E[wake_ids].copy()
    for _ in range(100):
        y = rng.choice(seen_ids, size=B)
        h = H_proto[y] + rng.normal(0.0, 0.3, size=(B, D))
        probs = softmax_2d(h @ E.T)
        dlm = probs.copy()
        dlm[np.arange(B), y] -= 1.0
        dlm /= float(B)
        g = dlm.T @ h
        act = np.zeros(V, dtype=bool)
        act[y] = True
        E, _ = opt.step_embedding(E, g, act)

    sleep_drift = float(np.mean(np.linalg.norm(E[wake_ids] - E_before_sleep, axis=1)))
    geo_stay = qualify_embedding_geometry(E, stay_unseen)
    pw_after_sleep = softmax_2d(H_proto[wake_ids] @ E.T)
    wake_acc_after_sleep = float(np.mean(np.argmax(pw_after_sleep, axis=1) == wake_ids))

    return {
        "phaseA_unseen_cos": geo_A["mean_offdiag_cosine"],
        "phaseA_unseen_norm": geo_A["mean_norm"],
        "phaseB_first_wake_ratio": first_wake_ratio,
        "phaseB_wake_loss_25": wake_loss_after_25,
        "phaseC_sleep_drift": sleep_drift,
        "phaseC_wake_acc_retained": wake_acc_after_sleep,
        "phaseC_still_unseen_cos": geo_stay["mean_offdiag_cosine"],
    }


def main() -> None:
    modes = ["std_adamw", "adam_no_wd", "active_wd_only", "sparse_tail_sgd", "selective_moment", "per_token_step"]
    seeds = [101, 202, 303]
    vocabs = [128, 512]
    results: Dict[str, Any] = {"seeds": seeds, "vocabs": vocabs, "by_vocab": {}}

    print("=== EXP 3: Multi-Seed x Multi-Vocab Optimizer & State-Transition Study ===")
    for V in vocabs:
        v_res: Dict[str, Any] = {}
        print(f"\n--- Vocabulary V={V} (D=64, 3 seeds) ---")
        for mode in modes:
            trials = [run_single_trial(mode, V=V, D=64, seed=s) for s in seeds]
            agg = {}
            for k in trials[0].keys():
                vals = [t[k] for t in trials]
                agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            v_res[mode] = agg
            print(
                f"  [{mode:16s}] cos={agg['phaseA_unseen_cos']['mean']:+.4f}±{agg['phaseA_unseen_cos']['std']:.3f} "
                f"| norm={agg['phaseA_unseen_norm']['mean']:.3f} "
                f"| wake1={agg['phaseB_first_wake_ratio']['mean']:.3f}x "
                f"| wakeCE25={agg['phaseB_wake_loss_25']['mean']:.3f} "
                f"| sleepDrift={agg['phaseC_sleep_drift']['mean']:.4f} "
                f"| retAcc={agg['phaseC_wake_acc_retained']['mean']*100:.1f}%"
            )
        results["by_vocab"][f"V{V}"] = v_res

    out = LOG_DIR / "exp3_optimizer_study.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
