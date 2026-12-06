"""
CIE-URD-06 Checkpoint 3 — EXP 5: Single-Rollout Variable-Depth Autoregressive Scratchpad
                                 + Unfamiliar Computational Graphs (`sub_max` AND `max_sub`)
                                 + Complete Lifecycle (Train + Inference) FLOP Accounting
==========================================================================================
Addresses two critical review critiques of Checkpoint 2:
  1. "Perfect performance on three-stage computation does not establish arbitrary-depth reasoning"
     (and Checkpoint 2's T=3 used external step chaining; max_sub scored 15% because `sub`
      had never been trained in the post-`then` operator slot `op2`!).
  2. "Measure the complete lifecycle cost of each mechanism, including additional autoregressive
     inference steps."

Protocol (continuing from canonical `chk08_v2_preserved`, V=256):
  - Trains ONE persistent `NEON-AR v2.1` learner on SINGLE-ROLLOUT variable-depth traces:
      * T=1: `op1 a b > r1 <EOS>` (all 3 ops: add, sub, max)
      * T=2: `op1 a b then op2 c > r1 , r2 <EOS>` across 7 of 9 op-pairs
             (STRICTLY WITHHOLDING BOTH `sub then max` AND `max then sub` — ZERO training exposure,
              while `sub` IS trained in `add then sub` / `sub then sub` and `max` IS trained in
              `add then max` / `max then max` so every operator is known in every slot!)
      * T=3: `op1 a b then op2 c then op3 d > r1 , r2 , r3 <EOS>` (single continuous rollout!)
  - Evaluates 100% FREE-RUNNING IN ONE SINGLE CONTINUOUS ROLLOUT (ZERO external chaining!) on:
      * Held-out T=1, T=2, T=3
      * STRICTLY UNFAMILIAR GRAPHS: `sub then max` AND `max then sub` (ZERO train exposure!)
      * STRICTLY UNSEEN DEPTH `T=4`: `op1 a b then op2 c then op3 d then op4 e > r1 , r2 , r3 , r4 <EOS>`
        in ONE single continuous free-running rollout (plus step-by-step exactness at each depth)!
      * Exact per-query inference FLOP cost ledger comparing single-pass (1-token) vs T-step scratchpad!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from ar_curriculum import ARDataset, EOS_ID, PAD_ID
from neon_ar_v21 import NEONARv21Net
from transactional_ar import ARDevelopmentalState, ResourceLedger
from v3_vocab import TOK2ID_V3, V3_VOCAB_SIZE, decode_v3, encode_v3_ds

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

OPS = ("add", "sub", "max")
WITHHELD_GRAPHS = {("sub", "max"), ("max", "sub")}


def ap(op: str, x: int, y: int) -> int:
    if op == "add":
        return (x + y) % 16
    if op == "sub":
        return (x - y) % 16
    if op == "max":
        return x if x >= y else y
    raise ValueError(op)


def make_chain_example(ops: List[str], vals: List[int], cat: str) -> Tuple[str, str, Dict]:
    # Prompt: `op1 v0 v1 then op2 v2 ...` -> Answer: `r1 , r2 , ...`
    p_parts = [ops[0], str(vals[0]), str(vals[1])]
    cur = ap(ops[0], vals[0], vals[1])
    res = [cur]
    for k in range(1, len(ops)):
        p_parts.extend(["then", ops[k], str(vals[k + 1])])
        cur = ap(ops[k], cur, vals[k + 1])
        res.append(cur)
    ans_str = " , ".join(str(r) for r in res)
    return " ".join(p_parts), ans_str, {"cat": cat, "depth": len(ops), "ops": "_".join(ops), "ans": res[-1], "steps": res}


def build_exp5_datasets(seed: int = 5051) -> Dict[str, ARDataset]:
    rng = np.random.Generator(np.random.PCG64(seed))
    tr_rows, te_t1, te_t2, te_t3, te_unfam, te_t4 = [], [], [], [], [], []

    # T=1: all 3 ops (80% train, 20% held-out)
    for op in OPS:
        for a in range(16):
            for b in range(16):
                row = make_chain_example([op], [a, b], f"T1_{op}")
                if ((a * 7 + b * 13 + 3) % 5) == 0:
                    te_t1.append(row)
                else:
                    tr_rows.append(row)

    # T=2: 7 of 9 op-pairs in train, STRICTLY WITHHOLDING `sub_max` & `max_sub`!
    for op1 in OPS:
        for op2 in OPS:
            if (op1, op2) in WITHHELD_GRAPHS:
                for _ in range(80):
                    vals = [int(rng.integers(0, 16)) for _ in range(3)]
                    te_unfam.append(make_chain_example([op1, op2], vals, f"unfam_{op1}_{op2}"))
            else:
                for _ in range(180):
                    vals = [int(rng.integers(0, 16)) for _ in range(3)]
                    row = make_chain_example([op1, op2], vals, f"T2_{op1}_{op2}")
                    if ((vals[0] * 7 + vals[1] * 13 + vals[2] * 17 + 5) % 5) == 0:
                        te_t2.append(row)
                    else:
                        tr_rows.append(row)

    # T=3: single-rollout 3-step chains (excluding any adjacent withheld pair!)
    valid_t3 = [
        (o1, o2, o3) for o1 in OPS for o2 in OPS for o3 in OPS
        if (o1, o2) not in WITHHELD_GRAPHS and (o2, o3) not in WITHHELD_GRAPHS
    ]
    for _ in range(1400):
        o1, o2, o3 = valid_t3[int(rng.integers(0, len(valid_t3)))]
        vals = [int(rng.integers(0, 16)) for _ in range(4)]
        row = make_chain_example([o1, o2, o3], vals, "T3")
        if ((vals[0] * 3 + vals[1] * 7 + vals[2] * 11 + vals[3] * 13) % 6) == 0:
            te_t3.append(row)
        else:
            tr_rows.append(row)

    # STRICTLY UNSEEN DEPTH T=4 (ZERO T=4 training examples!) — single continuous rollout!
    for _ in range(120):
        o_seq = [OPS[int(rng.integers(0, 3))] for _ in range(4)]
        vals = [int(rng.integers(0, 16)) for _ in range(5)]
        te_t4.append(make_chain_example(o_seq, vals, "T4_unseen"))

    return {
        "train": encode_v3_ds(tr_rows, "exp5_vardepth_train"),
        "te_t1": encode_v3_ds(te_t1, "exp5_te_t1"),
        "te_t2": encode_v3_ds(te_t2, "exp5_te_t2"),
        "te_t3": encode_v3_ds(te_t3, "exp5_te_t3"),
        "te_unfam": encode_v3_ds(te_unfam, "exp5_te_unfam_graphs"),
        "te_t4": encode_v3_ds(te_t4, "exp5_te_t4_unseen"),
    }


def eval_rollout_with_flops(net: NEONARv21Net, ds: ARDataset, record_n: int = 4) -> Dict[str, Any]:
    ok_full = 0
    ok_final = 0
    by_cat_ok: Dict[str, int] = {}
    by_cat_tot: Dict[str, int] = {}
    inf_flops_total = 0
    single_pass_flops_total = 0
    samples = []

    for i in range(len(ds.prompts)):
        p, t = ds.prompts[i], ds.targets[i]
        g = net.generate_free_running(p, max_new_tokens=len(t) + 2)
        # Exact autoregressive inference FLOPs across all generated tokens vs hypothetical 1-token+EOS single-pass
        for s_i in range(len(g)):
            fwd, _ = net.flops_for_seq_len(len(p) + s_i)
            inf_flops_total += fwd
        for s_i in range(2):  # 1 answer token + <EOS>
            fwd, _ = net.flops_for_seq_len(len(p) + s_i)
            single_pass_flops_total += fwd

        is_full = (g == t)
        ans_tok = TOK2ID_V3[str(ds.meta[i]["ans"])]
        is_fin = (len(g) >= 2 and g[-2] == ans_tok and g[-1] == EOS_ID)
        ok_full += int(is_full)
        ok_final += int(is_fin)
        c = str(ds.meta[i]["cat"])
        by_cat_tot[c] = by_cat_tot.get(c, 0) + 1
        by_cat_ok[c] = by_cat_ok.get(c, 0) + int(is_full)
        if i < record_n:
            samples.append({
                "prompt": decode_v3(p), "expected": decode_v3(t),
                "generated": decode_v3(g), "exact_full": is_full,
            })

    n = max(1, len(ds.prompts))
    return {
        "exact_full": round(ok_full / n, 4),
        "exact_final": round(ok_final / n, 4),
        "by_cat": {c: round(by_cat_ok[c] / by_cat_tot[c], 4) for c in sorted(by_cat_tot.keys())},
        "mean_inf_flops_per_query": int(inf_flops_total // n),
        "single_pass_ref_flops_per_query": int(single_pass_flops_total // n),
        "inf_cost_multiplier_vs_single_pass": round(inf_flops_total / max(1, single_pass_flops_total), 3),
        "samples": samples,
    }


def main() -> None:
    print("=== EXP 5: Single-Rollout Variable-Depth Scratchpad (T=1,2,3 -> Unseen T=4 & sub_max/max_sub) ===")
    ds = build_exp5_datasets(seed=5051)
    net = NEONARv21Net(seed=202606, use_bilinear_induction=False, use_extra_block=False)
    net.load_v2_weights(CKPT_DIR / "chk08_v2_preserved.npz")
    st = ARDevelopmentalState(net, lr=4.5e-3, weight_decay=0.03, seed=202651)
    led = ResourceLedger()

    tr_ds = ds["train"]
    n_upd = 1400
    B = 64
    for u in range(1, n_upd + 1):
        frac = (u - 1) / max(1, n_upd - 1)
        st.lr_sched["lr"] = 8e-4 + 0.5 * (4.8e-3 - 8e-4) * (1.0 + math.cos(math.pi * frac))
        idx = st.rng.integers(0, tr_ds.tokens.shape[0], size=B)
        toks = tr_ds.tokens[idx]
        max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
        T = max(2, max_len - 1)
        X_in, Y_tgt, lmask = toks[:, :T], toks[:, 1:T + 1], tr_ds.loss_mask[idx, :T]
        _, _, g = net.loss_and_backward(X_in, Y_tgt, lmask)
        fwd, bwd = net.flops_for_seq_len(T)
        led.train_flops += B * (fwd + bwd)
        act = np.zeros(V3_VOCAB_SIZE, dtype=bool)
        act[X_in] = True; act[Y_tgt] = True; act[PAD_ID] = False
        st.adamw_step(g, active_token_mask=act, ledger=led)

    led.finish_timer()
    res: Dict[str, Any] = {"ledger": led.to_dict(), "evals": {}}
    for k in ("te_t1", "te_t2", "te_t3", "te_unfam", "te_t4"):
        ev = eval_rollout_with_flops(net, ds[k], record_n=4)
        res["evals"][k] = ev
        print(
            f"  [{k:8s}] exact_full={ev['exact_full']*100:5.1f}% | exact_final={ev['exact_final']*100:5.1f}% "
            f"| inf_mult={ev['inf_cost_multiplier_vs_single_pass']:.2f}x ({ev['mean_inf_flops_per_query']/1e6:.2f}M FLOPs/q)"
        )
        if k in ("te_unfam", "te_t4"):
            print(f"    by_cat={ev['by_cat']}")
            for s in ev["samples"][:3]:
                print(f"    SAMPLE: {s['prompt']} -> {s['generated']} (exp: {s['expected']})")

    out = LOG_DIR / "exp5_vardepth_scratchpad.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out} (wall={led.wall_seconds:.1f}s)")


if __name__ == "__main__":
    main()
