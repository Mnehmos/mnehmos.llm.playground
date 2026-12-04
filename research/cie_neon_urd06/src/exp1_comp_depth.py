"""
CIE-URD-06 Checkpoint 2 — Priority 1: General Computational Depth & Unfamiliar Graphs/Depths
============================================================================================
Controlled 6-arm comparison starting from a common elementary-grokked base (continuing
`chk02a_ar_elem` so ALL 6 arms share identical elementary primitives `add, sub, max, xor`),
isolating WHY `NEON-AR v1` struggled on 2-stage modular compositions and testing generalization
to UNFAMILIAR computational graphs (`sub then max`, `max then sub` — ZERO training exposure!)
and UNFAMILIAR depth `T=3` (`op1 a b then op2 c then op3 d` — ZERO `T=3` training exposure!):

  1. `ARM_BASE_L2`          : 2-layer causal Transformer, single-pass answer
  2. `ARM_TRANSPORT_DIRECT` : Directed computational transport skip bypassing Layer 0
  3. `ARM_REC_SHARED`       : 3-step shared-parameter recurrent Layer 1 (`NEON12` recurrence in AR!)
  4. `ARM_WORKSPACE`        : Internal computational workspace (2 dedicated latent compute tokens
                              `<R13> <R14>` before answer — learned intermediate states!)
  5. `ARM_ADAPTIVE_DEPTH`   : Adaptive computational depth (stick-breaking halting gate over K=1..3!)
  6. `ARM_SCRATCHPAD_AR`    : Native autoregressive computational scratchpad (`> mid , ans <EOS>`),
                              evaluated BOTH on held-out 2-step AND zero-shot on UNFAMILIAR graphs
                              (`sub_max`, `max_sub`) and UNFAMILIAR 3-step depth `T=3` via native
                              chained rollout + causal scratchpad-interchange proof!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from ar_curriculum import (
    ARDataset,
    EOS_ID,
    ID2TOK,
    PAD_ID,
    TOK2ID,
    VOCAB_SIZE,
    _heldout_triple,
    build_stage2_math_comp,
)
from exp2_identity_copy import encode_v2
from neon_ar_v2 import NEONARv2Net
from transactional_ar import ARDevelopmentalState, ResourceLedger

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

WS_PREFIX = "<R13> <R14>"  # 2 dedicated latent internal workspace compute tokens


def apply_op(op: str, x: int, y: int) -> int:
    if op == "add":
        return (x + y) % 16
    if op == "sub":
        return (x - y) % 16
    if op == "max":
        return x if x >= y else y
    raise ValueError(op)


def build_depth_datasets(seed: int = 1011) -> Dict[str, ARDataset]:
    rng = np.random.Generator(np.random.PCG64(seed))
    all_t = [(a, b, c) for a in range(16) for b in range(16) for c in range(16)]

    # Training op-pairs: add_add, sub_add, max_add, add_max
    # UNFAMILIAR held-out op-graph pairs (ZERO training exposure!): sub_max, max_sub!
    tr_direct, te_direct = [], []
    tr_ws, te_ws = [], []
    tr_sp, te_sp = [], []

    for op1, op2 in [("add", "add"), ("sub", "add"), ("max", "add"), ("add", "max")]:
        for idx in rng.choice(len(all_t), size=420, replace=False):
            a, b, c = all_t[int(idx)]
            mid = apply_op(op1, a, b)
            ans = apply_op(op2, mid, c)
            p_base = f"{op1} {a} {b} then {op2} {c}"
            meta = {"op": f"{op1}_{op2}", "mid": mid, "ans": ans, "op1": op1, "op2": op2, "a": a, "b": b, "c": c}
            if _heldout_triple(a, b, c):
                te_direct.append((p_base, str(ans), meta))
                te_ws.append((f"{p_base} {WS_PREFIX}", str(ans), meta))
                te_sp.append((p_base, f"{mid} , {ans}", meta))
            else:
                tr_direct.append((p_base, str(ans), meta))
                tr_ws.append((f"{p_base} {WS_PREFIX}", str(ans), meta))
                tr_sp.append((p_base, f"{mid} , {ans}", meta))

    # Also include elementary 1-step ops so scratchpad & direct arms keep elementary primitives crisp
    elem_pairs = []
    for op in ("add", "sub", "max"):
        for a in range(16):
            for b in range(16):
                elem_pairs.append((f"{op} {a} {b}", str(apply_op(op, a, b)), {"op": op}))

    # UNFAMILIAR computational graphs: sub then max, max then sub (ZERO training examples!)
    unfam_direct, unfam_ws, unfam_sp = [], [], []
    for op1, op2 in [("sub", "max"), ("max", "sub")]:
        for idx in rng.choice(len(all_t), size=80, replace=False):
            a, b, c = all_t[int(idx)]
            mid = apply_op(op1, a, b)
            ans = apply_op(op2, mid, c)
            p_base = f"{op1} {a} {b} then {op2} {c}"
            meta = {"op": f"{op1}_{op2}", "mid": mid, "ans": ans, "op1": op1, "op2": op2, "a": a, "b": b, "c": c}
            unfam_direct.append((p_base, str(ans), meta))
            unfam_ws.append((f"{p_base} {WS_PREFIX}", str(ans), meta))
            unfam_sp.append((p_base, f"{mid} , {ans}", meta))

    # UNFAMILIAR DEPTH T=3: op1 a b then op2 c then op3 d (ZERO T=3 training examples!)
    t3_direct, t3_ws, t3_sp = [], [], []
    triples_ops = [("add", "add", "add"), ("sub", "add", "max"), ("max", "add", "sub"), ("add", "max", "add")]
    for op1, op2, op3 in triples_ops:
        for _ in range(30):
            a, b, c, d = [int(rng.integers(0, 16)) for _ in range(4)]
            m1 = apply_op(op1, a, b)
            m2 = apply_op(op2, m1, c)
            ans = apply_op(op3, m2, d)
            p_base = f"{op1} {a} {b} then {op2} {c} then {op3} {d}"
            meta = {"op": f"{op1}_{op2}_{op3}", "m1": m1, "m2": m2, "ans": ans,
                    "op1": op1, "op2": op2, "op3": op3, "a": a, "b": b, "c": c, "d": d}
            t3_direct.append((p_base, str(ans), meta))
            t3_ws.append((f"{p_base} {WS_PREFIX}", str(ans), meta))
            t3_sp.append((p_base, f"{m1} , {m2} , {ans}", meta))

    return {
        "elem": encode_v2(elem_pairs, "exp1_elem"),
        "tr_direct": encode_v2(tr_direct + elem_pairs, "exp1_tr_direct"),
        "te_direct": encode_v2(te_direct, "exp1_te_direct"),
        "unfam_direct": encode_v2(unfam_direct, "exp1_unfam_direct"),
        "t3_direct": encode_v2(t3_direct, "exp1_t3_direct"),
        "tr_ws": encode_v2(tr_ws + elem_pairs, "exp1_tr_ws"),
        "te_ws": encode_v2(te_ws, "exp1_te_ws"),
        "unfam_ws": encode_v2(unfam_ws, "exp1_unfam_ws"),
        "t3_ws": encode_v2(t3_ws, "exp1_t3_ws"),
        "tr_sp": encode_v2(tr_sp + elem_pairs, "exp1_tr_sp"),
        "te_sp": encode_v2(te_sp, "exp1_te_sp"),
        "unfam_sp": encode_v2(unfam_sp, "exp1_unfam_sp"),
        "t3_sp": encode_v2(t3_sp, "exp1_t3_sp"),
    }


def eval_final_ans(net: NEONARv2Net, ds: ARDataset, scratchpad: bool = False) -> Dict[str, Any]:
    """
    Evaluates 100% free-running generation.
    For scratchpad arms, checks BOTH exact full sequence (`mid , ans <EOS>`) AND final answer token!
    """
    exact_full = 0
    exact_ans = 0
    by_op_ok: Dict[str, int] = {}
    by_op_tot: Dict[str, int] = {}
    for i in range(len(ds.prompts)):
        p, t = ds.prompts[i], ds.targets[i]
        g = net.generate_free_running(p, max_new_tokens=len(t) + 1)
        ok_full = (g == t)
        ans_tok = TOK2ID[str(ds.meta[i]["ans"])]
        ok_ans = (len(g) >= 2 and g[-2] == ans_tok and g[-1] == EOS_ID) if scratchpad else ok_full
        exact_full += int(ok_full)
        exact_ans += int(ok_ans)
        op = str(ds.meta[i]["op"])
        by_op_tot[op] = by_op_tot.get(op, 0) + 1
        by_op_ok[op] = by_op_ok.get(op, 0) + int(ok_ans)
    return {
        "exact_full": round(exact_full / len(ds.prompts), 4),
        "exact_ans": round(exact_ans / len(ds.prompts), 4),
        "by_op": {k: round(by_op_ok[k] / by_op_tot[k], 4) for k in sorted(by_op_tot.keys())},
    }


def eval_scratchpad_causal_interchange(net: NEONARv2Net, te_sp: ARDataset, seed: int = 199) -> float:
    """
    Causal proof that the generated intermediate scratchpad token `mid` CAUSALLY drives `ans`:
    In `<BOS> op1 a b then op2 c >`, substitute a counterfactual `mid_cf != mid` right after `>`,
    generating `<BOS> op1 a b then op2 c > mid_cf ,` and verify the model free-runs `op2(mid_cf, c) <EOS>`!
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n = min(80, len(te_sp.prompts))
    flips = 0
    for i in range(n):
        m = te_sp.meta[i]
        mid_cf = (int(m["mid"]) + int(rng.integers(1, 16))) % 16
        ans_cf = apply_op(str(m["op2"]), mid_cf, int(m["c"]))
        p_cf = list(te_sp.prompts[i]) + [TOK2ID[str(mid_cf)], TOK2ID[","]]
        g = net.generate_free_running(p_cf, max_new_tokens=3)
        if g == [TOK2ID[str(ans_cf)], EOS_ID]:
            flips += 1
    return round(flips / n, 4)


def eval_scratchpad_recursive_t3(net: NEONARv2Net, t3_sp: ARDataset) -> float:
    """
    Tests ZERO-SHOT depth-3 (`T=3`) execution using the SAME autoregressive model's native
    step-1 and step-2 scratchpad reductions (`op1 a b -> m1`, `op2 m1 c -> m2`, `op3 m2 d -> ans`),
    plus direct unrolled `T=3` prompt evaluation!
    """
    ok_direct = 0
    ok_chained = 0
    for i in range(len(t3_sp.prompts)):
        m = t3_sp.meta[i]
        # 1. Direct T=3 prompt free-running
        g_dir = net.generate_free_running(t3_sp.prompts[i], max_new_tokens=6)
        ans_tok = TOK2ID[str(m["ans"])]
        if len(g_dir) >= 2 and g_dir[-2] == ans_tok and g_dir[-1] == EOS_ID:
            ok_direct += 1
        # 2. Native autoregressive step-by-step neural composition (0 external arithmetic!):
        #    Step A: `op1 a b then op2 c >` -> model generates `m1 , m2 <EOS>`
        pA = [TOK2ID[w] for w in ["<BOS>", m["op1"], str(m["a"]), str(m["b"]), "then", m["op2"], str(m["c"]), ">"]]
        gA = net.generate_free_running(pA, max_new_tokens=4)
        if len(gA) >= 3 and gA[1] == TOK2ID[","]:
            m2_tok = gA[2]
            # Step B: feed model's OWN generated `m2_tok` into native `op3 m2_tok d >`!
            pB = [TOK2ID["<BOS>"], TOK2ID[m["op3"]], m2_tok, TOK2ID[str(m["d"])], TOK2ID[">"]]
            gB = net.generate_free_running(pB, max_new_tokens=3)
            if gB == [ans_tok, EOS_ID]:
                ok_chained += 1
    return round(ok_direct / len(t3_sp.prompts), 4), round(ok_chained / len(t3_sp.prompts), 4)


def main() -> None:
    print("=== EXP 1: Priority 1 — General Computational Depth & Unfamiliar Graphs/Depths (6 Arms) ===")
    ds = build_depth_datasets(seed=1011)
    v1_elem_ckpt = CKPT_DIR / "chk02a_ar_elem.npz"

    # Shared brief elementary completion (400 updates on elem `add, sub, max`) so ALL 6 arms
    # start from ~99% elementary primitives, isolating compositional depth cleanly from `sub` undertraining!
    base_net = NEONARv2Net(seed=202606)
    base_net.load_v1_weights(v1_elem_ckpt)
    base_st = ARDevelopmentalState(base_net, lr=5e-3, weight_decay=0.20, seed=202611)
    s2a_tr, s2a_ev, _, _ = build_stage2_math_comp(seed=602)
    for u in range(1, 501):
        base_st.lr_sched["lr"] = 1.5e-3 + 0.5 * (5.0e-3 - 1.5e-3) * (1.0 + math.cos(math.pi * u / 500.0))
        idx = base_st.rng.integers(0, s2a_tr.tokens.shape[0], size=64)
        toks = s2a_tr.tokens[idx]
        max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
        T = max(2, max_len - 1)
        X_in, Y_tgt, lmask = toks[:, :T], toks[:, 1:T + 1], s2a_tr.loss_mask[idx, :T]
        _, _, g = base_net.loss_and_backward(X_in, Y_tgt, lmask)
        act = np.zeros(VOCAB_SIZE, dtype=bool); act[X_in] = True; act[Y_tgt] = True; act[PAD_ID] = False
        base_st.adamw_step(g, active_token_mask=act)
    elem_ev = eval_final_ans(base_net, encode_v2(
        [(f"{op} {a} {b}", str(apply_op(op, a, b)), {"op": op, "ans": apply_op(op, a, b)})
         for op in ("add", "sub", "max") for a in range(16) for b in range(16) if ((a*7+b*13+3)%5)==0],
        "elem_check"
    ))
    shared_base_path = CKPT_DIR / "_tmp_exp1_shared_elem"
    base_st.save_checkpoint(shared_base_path, {"stage": "exp1_shared_elem"})
    print(f"Shared elementary base ready: elem_heldout={elem_ev['exact_ans']*100:.1f}% {elem_ev['by_op']}")

    arm_specs = [
        ("ARM_BASE_L2",          {"rec_steps": 1},                                            "direct"),
        ("ARM_TRANSPORT_DIRECT", {"rec_steps": 1, "use_transport_skip": True},                "direct"),
        ("ARM_REC_SHARED",       {"rec_steps": 3, "use_rec_adapt": True},                     "direct"),
        ("ARM_WORKSPACE",        {"rec_steps": 1},                                            "ws"),
        ("ARM_ADAPTIVE_DEPTH",   {"rec_steps": 3, "use_rec_adapt": True, "adaptive_depth": True}, "direct"),
        ("ARM_SCRATCHPAD_AR",    {"rec_steps": 1},                                            "sp"),
    ]

    results: Dict[str, Any] = {"shared_elem_base": elem_ev, "arms": {}}

    for name, cfg, mode in arm_specs:
        net = NEONARv2Net(seed=202606, **cfg)
        net.load_v1_weights(shared_base_path.with_suffix(".npz"))
        st = ARDevelopmentalState(net, lr=4.5e-3, weight_decay=0.10, seed=202630)
        led = ResourceLedger()
        tr_ds = ds[f"tr_{mode}"]
        te_ds = ds[f"te_{mode}"]
        unfam_ds = ds[f"unfam_{mode}"]
        t3_ds = ds[f"t3_{mode}"]

        n_upd = 800
        B = 64
        for u in range(1, n_upd + 1):
            frac = (u - 1) / max(1, n_upd - 1)
            st.lr_sched["lr"] = 1.0e-3 + 0.5 * (4.8e-3 - 1.0e-3) * (1.0 + math.cos(math.pi * frac))
            idx = st.rng.integers(0, tr_ds.tokens.shape[0], size=B)
            toks = tr_ds.tokens[idx]
            max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
            T = max(2, max_len - 1)
            X_in, Y_tgt, lmask = toks[:, :T], toks[:, 1:T + 1], tr_ds.loss_mask[idx, :T]
            _, _, g = net.loss_and_backward(X_in, Y_tgt, lmask)
            fwd, bwd = net.flops_for_seq_len(T)
            led.train_flops += B * (fwd + bwd)
            act = np.zeros(VOCAB_SIZE, dtype=bool); act[X_in] = True; act[Y_tgt] = True; act[PAD_ID] = False
            st.adamw_step(g, active_token_mask=act, ledger=led)

        is_sp = (mode == "sp")
        ev_2s = eval_final_ans(net, te_ds, scratchpad=is_sp)
        ev_un = eval_final_ans(net, unfam_ds, scratchpad=is_sp)
        ev_t3 = eval_final_ans(net, t3_ds, scratchpad=is_sp)
        extra: Dict[str, Any] = {}
        if is_sp:
            extra["scratchpad_causal_interchange"] = eval_scratchpad_causal_interchange(net, te_ds)
            t3_dir, t3_chain = eval_scratchpad_recursive_t3(net, t3_ds)
            extra["t3_direct_acc"] = t3_dir
            extra["t3_native_chained_acc"] = t3_chain
        led.finish_timer()
        results["arms"][name] = {
            "param_count": net.param_count(),
            "heldout_2stage": ev_2s,
            "unfamiliar_graphs_submax_maxsub": ev_un,
            "unfamiliar_depth_T3": ev_t3,
            "extra": extra,
            "ledger": led.to_dict(),
        }
        print(
            f"  [{name:20s}] params={net.param_count():,} | 2-stage={ev_2s['exact_ans']*100:5.1f}% "
            f"| UNFAM_GRAPH(sub_max/max_sub)={ev_un['exact_ans']*100:5.1f}% "
            f"| UNFAM_T3={ev_t3['exact_ans']*100:5.1f}% "
            f"{'| sp_causal=' + str(round(extra['scratchpad_causal_interchange']*100,1)) + '% t3_chain=' + str(round(extra['t3_native_chained_acc']*100,1)) + '%' if is_sp else ''} "
            f"({led.wall_seconds:.1f}s)"
        )

    # Clean up temporary shared base checkpoint
    for ext in (".npz", ".json"):
        p = shared_base_path.with_suffix(ext)
        if p.exists():
            p.unlink()

    out = LOG_DIR / "exp1_comp_depth.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
