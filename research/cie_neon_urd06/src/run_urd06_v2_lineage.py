"""
CIE-URD-06 Checkpoint 2 — Canonical `NEON-AR v1.1 -> v2` Persistent Cumulative Lineage Runner
=============================================================================================
STRICT NON-RESTART CONTINUATION from canonical `chk04_ar_mystery` (commit 7d4f1366, 76,232 params):

  chk04_ar_mystery (v1.1)
    -> chk05_v2_grown            (GLM-TR-01 function-preserving growth: +8,707 params = 84,939)
    -> chk06_v2_anlu_copy        (Stage 5: Expanded ANLU typed vs untyped free-running + 8-unseen-ID copy-ptr)
    -> chk07_v2_scratchpad_kac01 (Stage 6: Integrated language+scratchpad math + CIE-KAC01 vs shuffled ctrl)
    -> chk08_v2_preserved        (Stage 7: Matched-FLOP preservation >71%: STRONG_REPLAY vs FUNC_KL_DIFF_PRES)

Enforces every URD-06 requirement:
  - 100% native free-running token-by-token generation at evaluation (zero templates/string ops).
  - 25-update active developmental supervision throughout every stage.
  - Per-Token-Step Sparse-Tail-Safe AdamW (`URD06-T6` + `URD06-V2-T3`) on tied embeddings `E`.
  - Complete 9-component transactional checkpoints + FLOP/wall-clock ledgers + decoded samples.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "portable"))

from ar_curriculum import (
    ARDataset,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    build_stage1_language_concepts,
    build_stage2_math_comp,
    build_stage3_conversational_binding,
    build_stage4_mystery_ar,
)
from cie_kac01_instrument import evaluate_cie_kac01
from neon_ar_v2 import NEONARv2Net
from run_urd06_lineage import combine_grads, compute_z16_dft_spectrum, probe_polysemy_sense_lowo
from sparse_tail_adamw import qualify_embedding_geometry
from transactional_ar import ARDevelopmentalState, ResourceLedger
from v2_curriculum import (
    ALL_8_UNSEEN_IDS,
    TOK2ID_V2,
    build_stage5_expanded_anlu_and_copy,
    build_stage6_integrated_kac01,
    decode_v2,
    encode_v2_ds,
)

CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"


def eval_free_v2(
    net: NEONARv2Net,
    ds: ARDataset,
    ledger: Optional[ResourceLedger] = None,
    max_samples: Optional[int] = None,
    record_n: int = 0,
) -> Dict[str, Any]:
    n_total = len(ds.prompts) if max_samples is None else min(len(ds.prompts), max_samples)
    exact = 0
    cat_ok: Dict[str, int] = {}
    cat_tot: Dict[str, int] = {}
    samples: List[Dict[str, Any]] = []
    for i in range(n_total):
        p, t = ds.prompts[i], ds.targets[i]
        gen = net.generate_free_running(p, max_new_tokens=len(t) + 1)
        if ledger is not None:
            for si in range(len(gen)):
                fwd, _ = net.flops_for_seq_len(len(p) + si)
                ledger.verif_flops += fwd
        ok = (gen == t)
        exact += int(ok)
        cat = str(ds.meta[i].get("cat", ds.meta[i].get("op", "all")))
        cat_tot[cat] = cat_tot.get(cat, 0) + 1
        cat_ok[cat] = cat_ok.get(cat, 0) + int(ok)
        if i < record_n:
            samples.append({
                "prompt": decode_v2(p),
                "expected": decode_v2(t),
                "generated": decode_v2(gen),
                "exact_match": ok,
                "cat": cat,
            })
    return {
        "exact_match": round(exact / max(1, n_total), 4),
        "n_eval": n_total,
        "by_cat": {c: round(cat_ok[c] / cat_tot[c], 4) for c in sorted(cat_tot.keys())},
        "samples": samples,
    }


def sample_trimmed_v2(
    ds: ARDataset, batch_size: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = ds.tokens.shape[0]
    idx = rng.integers(0, N, size=batch_size)
    toks = ds.tokens[idx]
    max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
    T = max(2, max_len - 1)
    return idx, toks[:, :T], toks[:, 1:T + 1], ds.loss_mask[idx, :T], ds.type_ids[idx, :T]


def ds_grad_v2(
    net: NEONARv2Net,
    ds: ARDataset,
    batch_size: int,
    rng: np.random.Generator,
    anlu_aux_weight: float = 0.0,
    teacher_net: Optional[NEONARv2Net] = None,
    kl_weight: float = 0.0,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[float, float, "OrderedDict[str, np.ndarray]", np.ndarray]:
    _, X_in, Y_tgt, lmask, tids = sample_trimmed_v2(ds, batch_size, rng)
    p_teach = None
    if teacher_net is not None and kl_weight > 0.0:
        p_teach, _, _ = teacher_net.forward(X_in)
        if ledger is not None:
            fwd_t, _ = teacher_net.flops_for_seq_len(X_in.shape[1])
            ledger.train_flops += batch_size * fwd_t
    lm_loss, aux_loss, grads = net.loss_and_backward(
        X_in, Y_tgt, lmask, tids,
        anlu_aux_weight=anlu_aux_weight,
        kl_teacher_probs=p_teach,
        kl_weight=kl_weight,
    )
    if ledger is not None:
        fwd, bwd = net.flops_for_seq_len(X_in.shape[1])
        ledger.train_flops += batch_size * (fwd + bwd)
    act = np.zeros(VOCAB_SIZE, dtype=bool)
    act[X_in] = True
    act[Y_tgt] = True
    act[PAD_ID] = False
    return lm_loss, aux_loss, grads, act


def train_v2_supervised(
    state: ARDevelopmentalState,
    primary_ds: ARDataset,
    eval_suite: Dict[str, ARDataset],
    ledger: ResourceLedger,
    n_updates: int,
    batch_size: int = 48,
    lr_start: float = 4.5e-3,
    lr_end: float = 8e-4,
    weight_decay: float = 0.03,
    anlu_aux_weight: float = 0.0,
    replay_specs: Optional[List[Tuple[float, ARDataset, float, float]]] = None,
    teacher_net: Optional[NEONARv2Net] = None,
    preserve_datasets: Optional[List[ARDataset]] = None,
    preserve_every: int = 8,
    supervise_every: int = 25,
    stage_label: str = "stage",
) -> List[Dict[str, Any]]:
    """
    `replay_specs` entries: `(grad_weight, dataset, anlu_aux_weight, kl_weight)`.
    Enforces 25-update active supervision + Per-Token-Step Sparse-Tail-Safe AdamW!
    """
    state.lr_sched["weight_decay"] = weight_decay
    replay_specs = replay_specs or []
    preserve_datasets = preserve_datasets or []
    w_rep = sum(w for w, _, _, _ in replay_specs)
    w_prim = max(0.15, 1.0 - w_rep)
    inc_cache = None
    sup_log: List[Dict[str, Any]] = []

    for u in range(1, n_updates + 1):
        frac = (u - 1) / max(1, n_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        state.lr_sched["lr"] = lr_now

        lm_loss, aux_loss, gp, act = ds_grad_v2(
            state.net, primary_ds, batch_size, state.rng,
            anlu_aux_weight=anlu_aux_weight, ledger=ledger,
        )
        weighted = [(w_prim, gp)]
        for rw, rds, raux, rkl in replay_specs:
            rb = max(16, int(batch_size * 0.5))
            _, _, rg, ract = ds_grad_v2(
                state.net, rds, rb, state.rng,
                anlu_aux_weight=raux, teacher_net=teacher_net, kl_weight=rkl, ledger=ledger,
            )
            weighted.append((rw, rg))
            act |= ract
        g_tot = combine_grads(weighted)

        if preserve_datasets and ((u - 1) % preserve_every == 0):
            inc_cache = []
            for pds in preserve_datasets:
                _, _, pg, _ = ds_grad_v2(state.net, pds, 24, state.rng, teacher_net=teacher_net, kl_weight=0.25 if teacher_net else 0.0, ledger=ledger)
                inc_cache.append(pg)

        tel = state.adamw_step(
            g_tot,
            incumbent_grads=inc_cache if preserve_datasets else None,
            active_token_mask=act,
            max_grad_norm=2.0,
            ledger=ledger,
        )

        if u % supervise_every == 0 or u == n_updates:
            rec: Dict[str, Any] = {
                "stage": stage_label,
                "update": u,
                "lr": round(lr_now, 6),
                "lm_loss": round(lm_loss, 5),
                "disp_norm": round(tel["disp_norm"], 5),
                "proj_dist": round(tel["proj_distortion"], 5),
            }
            for en, eds in eval_suite.items():
                ev = eval_free_v2(state.net, eds, ledger=ledger, max_samples=32)
                rec[f"acc_{en}"] = ev["exact_match"]
            sup_log.append(rec)
    return sup_log


def build_stage7_mystery_scratchpad(seed: int = 707) -> Tuple[ARDataset, ARDataset]:
    """New concurrent Stage-7 task: `mystery a b c > d , ans` where d=(a-b)%16, ans=(d^2+c)%16."""
    rng = np.random.Generator(np.random.PCG64(seed))
    all_t = [(a, b, c) for a in range(16) for b in range(16) for c in range(16)]
    tr, te = [], []
    for idx in rng.choice(len(all_t), size=1100, replace=False):
        a, b, c = all_t[int(idx)]
        d = (a - b) % 16
        ans = ((d * d) + c) % 16
        row = (f"mystery {a} {b} {c}", f"{d} , {ans}", {"cat": "mystery_sp", "d": d, "ans": ans})
        if ((a * 7 + b * 13 + c * 17 + 5) % 5) == 0:
            te.append(row)
        else:
            tr.append(row)
    return encode_v2_ds(tr, "stage7_mystery_sp_train"), encode_v2_ds(te, "stage7_mystery_sp_eval")


def make_v2_net(seed: int = 202606) -> NEONARv2Net:
    return NEONARv2Net(
        seed=seed,
        use_copy_ptr=True,
        use_id_match_attn=True,
        rec_steps=2,
        use_rec_adapt=True,
    )


def main() -> None:
    t_global = time.perf_counter()
    print("=== CIE-URD-06 Checkpoint 2: Canonical NEON-AR v1.1 (chk04) -> NEON-AR v2 Evolution ===")

    # Prior v1.1 datasets for retention verification
    s1_tr, s1_ev = build_stage1_language_concepts()
    s2a_tr, s2a_ev, s2b_tr, s2b_ev = build_stage2_math_comp(seed=602)
    _, s3_ev_unseen = build_stage3_conversational_binding(seed=603)
    s4_tr, s4_ev = build_stage4_mystery_ar(max_triples=1400, seed=604)

    # New V2 curriculum datasets
    s5_anlu_tr, s5_anlu_ev, s5_cp_tr, s5_cp_un8 = build_stage5_expanded_anlu_and_copy(seed=505)
    s6_kac_tr, s6_kac_un, s6_kac_unfam, s6_kac_shuf = build_stage6_integrated_kac01(seed=606)
    s7_mys_tr, s7_mys_ev = build_stage7_mystery_scratchpad(seed=707)

    # Subset of Stage 2a focusing specifically on `sub` (partially acquired skill in v1.1!)
    sub_idx = [i for i, m in enumerate(s2a_tr.meta) if m.get("op") == "sub"]
    s2a_sub_tr = ARDataset(
        s2a_tr.tokens[sub_idx], s2a_tr.loss_mask[sub_idx], s2a_tr.type_ids[sub_idx],
        [s2a_tr.prompts[i] for i in sub_idx], [s2a_tr.targets[i] for i in sub_idx],
        [s2a_tr.meta[i] for i in sub_idx], "s2a_sub_only",
    )

    unseen8_ids = np.array([TOK2ID_V2[w] for w in ALL_8_UNSEEN_IDS], dtype=np.int64)

    manifest: Dict[str, Any] = {
        "directive": "CIE-URD-06 Checkpoint 2",
        "parent_checkpoint": "checkpoints/chk04_ar_mystery.npz (NEON-AR v1.1, 76,232 params)",
        "stages": {},
        "supervision_logs": {},
        "free_running_samples": {},
    }

    # =========================================================================
    # CHECKPOINT 5: FUNCTION-PRESERVING GROWTH FROM chk04_ar_mystery (GLM-TR-01!)
    # =========================================================================
    print("\n--- GROWTH: chk04_ar_mystery (76,232) -> chk05_v2_grown (84,939) ---")
    net5 = make_v2_net(seed=202606)
    inherited = net5.load_v1_weights(CKPT_DIR / "chk04_ar_mystery.npz")
    st5 = ARDevelopmentalState(net5, lr=4e-3, weight_decay=0.03, seed=202650)

    # Verify exact pre-training retention on ALL v1.1 benchmarks + GLM-TR-01 live gradient check!
    ret_s1 = eval_free_v2(net5, s1_ev)
    ret_s2a = eval_free_v2(net5, s2a_ev)
    ret_s3 = eval_free_v2(net5, s3_ev_unseen)
    ret_s4 = eval_free_v2(net5, s4_ev)
    _, _, g_check, _ = ds_grad_v2(net5, s5_cp_tr, 16, st5.rng)
    grad_norms_new = {
        k: round(float(np.linalg.norm(g_check[k])), 6)
        for k in ("W_rec_out", "W_q_cp", "W_k_cp", "w_cp_g", "b_cp_g", "s_id_match")
    }
    geo5 = qualify_embedding_geometry(net5.params["E"], unseen8_ids)
    chk5_info = {
        "inherited_v1_params": inherited,
        "v2_total_params": net5.param_count(),
        "added_params": net5.param_count() - inherited,
        "insertion_retention": {
            "S1": ret_s1["exact_match"], "S2a": ret_s2a["exact_match"],
            "S3_unseen": ret_s3["exact_match"], "S4_mystery": ret_s4["exact_match"],
        },
        "glm_tr01_initial_grad_norms": grad_norms_new,
        "unseen8_geo": {k: round(v, 4) for k, v in geo5.items()},
    }
    st5.save_checkpoint(CKPT_DIR / "chk05_v2_grown", {"stage": "chk05_v2_grown", "metrics": chk5_info})
    manifest["stages"]["chk05_v2_grown"] = chk5_info
    print(f"  [chk05_v2_grown] params={net5.param_count():,} (+{net5.param_count()-inherited:,}) | ret={chk5_info['insertion_retention']}")
    print(f"    GLM-TR-01 non-deadlock step-0 grad norms: {grad_norms_new}")

    # =========================================================================
    # STAGE 5 (chk05 -> chk06): EXPANDED ANLU (TYPED vs UNTYPED) + 8-UNSEEN-ID COPY
    # =========================================================================
    print("\n--- STAGE 5: Expanded ANLU (Typed ANLU-R vs Untyped) + Native 8-Unseen-ID Copy ---")
    s5_res = {}
    for arm_name, aux_w in [("ANLU_R_TYPED", 0.20), ("CTRL_UNTYPED", 0.0)]:
        led5 = ResourceLedger()
        net = make_v2_net(seed=202606)
        st = ARDevelopmentalState(net, lr=4.5e-3, weight_decay=0.02, seed=202655)
        st.load_checkpoint(CKPT_DIR / "chk05_v2_grown")
        sup5 = train_v2_supervised(
            st, s5_cp_tr,
            {"s5_anlu_ho": s5_anlu_ev, "s5_copy_un8": s5_cp_un8, "s1": s1_ev},
            led5, n_updates=900, batch_size=48, lr_start=5.0e-3, lr_end=1.0e-3,
            weight_decay=0.02, anlu_aux_weight=0.0,
            replay_specs=[
                (0.28, s5_anlu_tr, aux_w, 0.0),
                (0.10, s1_tr, aux_w, 0.0),
                (0.10, s2a_tr, 0.0, 0.0),
                (0.08, s2a_sub_tr, 0.0, 0.0),
            ],
            supervise_every=25, stage_label=f"stage5_{arm_name}",
        )
        ev_anlu = eval_free_v2(net, s5_anlu_ev, ledger=led5, record_n=10)
        ev_cp8 = eval_free_v2(net, s5_cp_un8, ledger=led5, record_n=10)
        ev_s1 = eval_free_v2(net, s1_ev, ledger=led5)
        ev_s2a = eval_free_v2(net, s2a_ev, ledger=led5)
        probe_poly = probe_polysemy_sense_lowo(net)
        geo = qualify_embedding_geometry(net.params["E"], unseen8_ids)
        led5.finish_timer()
        s5_res[arm_name] = {
            "anlu_struct_heldout_exact": ev_anlu["exact_match"],
            "anlu_struct_by_cat": ev_anlu["by_cat"],
            "copy_unseen8_exact": ev_cp8["exact_match"],
            "copy_unseen8_by_cat": ev_cp8["by_cat"],
            "s1_ret": ev_s1["exact_match"],
            "s2a_ret": ev_s2a["exact_match"],
            "s2a_by_op": ev_s2a["by_cat"],
            "s_id_match_learned": round(float(net.params["s_id_match"][0]), 4),
            "polysemy_lowo_probe": probe_poly,
            "unseen8_geo": {k: round(v, 4) for k, v in geo.items()},
            "ledger": led5.to_dict(),
        }
        print(
            f"  [{arm_name:14s}] ANLU_heldout={ev_anlu['exact_match']*100:.1f}% {ev_anlu['by_cat']} "
            f"| COPY_UNSEEN8={ev_cp8['exact_match']*100:.1f}% {ev_cp8['by_cat']} "
            f"| s_id_match={net.params['s_id_match'][0]:.3f} | S1={ev_s1['exact_match']*100:.1f}% S2a={ev_s2a['exact_match']*100:.1f}% "
            f"| cos={geo['mean_offdiag_cosine']:+.4f} ({led5.wall_seconds:.1f}s)"
        )
        if arm_name == "ANLU_R_TYPED":
            st.save_checkpoint(CKPT_DIR / "chk06_v2_anlu_copy", {"stage": "chk06_v2_anlu_copy", "metrics": s5_res[arm_name]})
            manifest["supervision_logs"]["stage5"] = sup5
            manifest["free_running_samples"]["stage5_anlu_heldout"] = ev_anlu["samples"]
            manifest["free_running_samples"]["stage5_copy_unseen8"] = ev_cp8["samples"]
    manifest["stages"]["stage5_anlu_copy"] = s5_res

    # =========================================================================
    # STAGE 6 (chk06 -> chk07): INTEGRATED LANGUAGE + SCRATCHPAD + CIE-KAC01
    # =========================================================================
    print("\n--- STAGE 6: Integrated Linguistic + Scratchpad Computation & CIE-KAC01 ---")
    # 6a. Matched Shuffled-Rule Independent-Memorization Control (CIE-KAC01 KAC-4)
    led_shuf = ResourceLedger()
    net_shuf = make_v2_net(seed=202606)
    st_shuf = ARDevelopmentalState(net_shuf, lr=4.2e-3, weight_decay=0.02, seed=202661)
    st_shuf.load_checkpoint(CKPT_DIR / "chk06_v2_anlu_copy")
    train_v2_supervised(
        st_shuf, s6_kac_shuf, {"kac_un": s6_kac_un}, led_shuf,
        n_updates=900, batch_size=48, lr_start=4.5e-3, lr_end=8e-4, weight_decay=0.02,
        replay_specs=[(0.10, s5_anlu_tr, 0.20, 0.0), (0.12, s5_cp_tr, 0.0, 0.0), (0.12, s2a_tr, 0.0, 0.0)],
        supervise_every=100, stage_label="stage6_SHUFFLED_CTRL",
    )
    ev_shuf = eval_free_v2(net_shuf, s6_kac_un, ledger=led_shuf)
    led_shuf.finish_timer()
    print(f"  [SHUFFLED_CTRL ] KAC_unseen_eval={ev_shuf['exact_match']*100:.1f}% ({led_shuf.wall_seconds:.1f}s)")

    # 6b. Canonical NEON-AR v2 Structured Learner (continuing chk06_v2_anlu_copy!)
    led6 = ResourceLedger()
    net6 = make_v2_net(seed=202606)
    st6 = ARDevelopmentalState(net6, lr=4.2e-3, weight_decay=0.02, seed=202660)
    st6.load_checkpoint(CKPT_DIR / "chk06_v2_anlu_copy")
    sup6 = train_v2_supervised(
        st6, s6_kac_tr,
        {"kac_un": s6_kac_un, "kac_unfam": s6_kac_unfam, "cp8": s5_cp_un8},
        led6, n_updates=1000, batch_size=48, lr_start=4.8e-3, lr_end=8e-4, weight_decay=0.02,
        replay_specs=[
            (0.08, s1_tr, 0.20, 0.0),
            (0.10, s5_anlu_tr, 0.20, 0.0),
            (0.12, s5_cp_tr, 0.0, 0.0),
            (0.12, s2a_tr, 0.0, 0.0),
            (0.08, s2a_sub_tr, 0.0, 0.0),
        ],
        supervise_every=25, stage_label="stage6_kac01",
    )
    kac_report = evaluate_cie_kac01(
        lambda p, mn: net6.generate_free_running(p, max_new_tokens=mn),
        s6_kac_un, s6_kac_unfam, TOK2ID_V2, EOS_ID,
        shuffled_eval_acc=ev_shuf["exact_match"],
    )
    ev6_kac_samples = eval_free_v2(net6, s6_kac_un, ledger=led6, record_n=10)
    ev6_unfam_samples = eval_free_v2(net6, s6_kac_unfam, ledger=led6, record_n=6)
    ev6_s1 = eval_free_v2(net6, s1_ev, ledger=led6)
    ev6_s2a = eval_free_v2(net6, s2a_ev, ledger=led6)
    ev6_anlu = eval_free_v2(net6, s5_anlu_ev, ledger=led6)
    ev6_cp8 = eval_free_v2(net6, s5_cp_un8, ledger=led6)
    dft6 = compute_z16_dft_spectrum(net6.params["E"])
    geo6 = qualify_embedding_geometry(net6.params["E"], unseen8_ids)
    led6.finish_timer()
    s6_res = {
        "CIE_KAC01": kac_report,
        "retention": {
            "S1": ev6_s1["exact_match"], "S2a": ev6_s2a["exact_match"], "S2a_by_op": ev6_s2a["by_cat"],
            "S5_anlu_ho": ev6_anlu["exact_match"], "S5_copy_un8": ev6_cp8["exact_match"],
        },
        "z16_dft_top3": dft6["top3_power"],
        "unseen8_geo": {k: round(v, 4) for k, v in geo6.items()},
        "ledger": led6.to_dict(),
        "shuffled_ctrl_ledger": led_shuf.to_dict(),
    }
    st6.save_checkpoint(CKPT_DIR / "chk07_v2_scratchpad_kac01", {"stage": "chk07_v2_scratchpad_kac01", "metrics": s6_res})
    manifest["stages"]["stage6_kac01"] = s6_res
    manifest["supervision_logs"]["stage6"] = sup6
    manifest["free_running_samples"]["stage6_kac_unseen"] = ev6_kac_samples["samples"]
    manifest["free_running_samples"]["stage6_kac_unfam"] = ev6_unfam_samples["samples"]
    print(
        f"  [chk07_kac01   ] KAC1={kac_report['KAC1_unseen_integrated_exact']*100:.1f}% {kac_report['KAC1_by_cat']} "
        f"| KAC2_unfam={kac_report['KAC2_unfamiliar_graphs_exact']*100:.1f}% "
        f"| KAC3_causal={kac_report['KAC3_causal_intermediate_reuse']*100:.1f}% "
        f"| KAC4_gap=+{kac_report['KAC4_structured_minus_shuffled_gap']*100:.1f}pp "
        f"| QUALIFIED={kac_report['CIE_KAC01_QUALIFIED']} ({led6.wall_seconds:.1f}s)"
    )
    print(f"    Ret@chk07: S1={ev6_s1['exact_match']*100:.1f}% S2a={ev6_s2a['exact_match']*100:.1f}% S5_anlu={ev6_anlu['exact_match']*100:.1f}% S5_cp8={ev6_cp8['exact_match']*100:.1f}%")

    # =========================================================================
    # STAGE 7 (chk07 -> chk08): STRENGTHENING CUMULATIVE PRESERVATION (>71%)
    #                           MATCHED-FLOP COMPARISON!
    # =========================================================================
    print("\n--- STAGE 7: Matched-FLOP Cumulative Preservation Study (Priority 6) ---")
    # Frozen chk07 teacher for Functional Logit-KL Distillation
    teacher7 = make_v2_net(seed=202606)
    ARDevelopmentalState(teacher7).load_checkpoint(CKPT_DIR / "chk07_v2_scratchpad_kac01")

    s7_arms = [
        (
            "CONV_ADAMW",
            550,
            [],
            None,
            None,
        ),
        (
            "STRONG_UNIFORM_REPLAY",
            650,
            [
                (0.08, s1_tr, 0.20, 0.0),
                (0.10, s2a_tr, 0.0, 0.0),
                (0.09, s5_anlu_tr, 0.20, 0.0),
                (0.10, s5_cp_tr, 0.0, 0.0),
                (0.11, s6_kac_tr, 0.0, 0.0),
            ],
            None,
            None,
        ),
        (
            "FUNC_KL_DIFFICULTY_PRES",
            # Fewer updates so TOTAL lifecycle FLOPs (including KL teacher fwd + PreservingAdamW) match STRONG_UNIFORM_REPLAY!
            520,
            [
                (0.07, s1_tr, 0.20, 0.35),
                (0.08, s2a_tr, 0.0, 0.35),
                (0.08, s2a_sub_tr, 0.0, 0.20),  # Difficulty-weighted boost for partially-acquired `sub`!
                (0.09, s5_anlu_tr, 0.20, 0.35),
                (0.10, s5_cp_tr, 0.0, 0.35),
                (0.12, s6_kac_tr, 0.0, 0.35),
            ],
            teacher7,
            [s1_tr, s2a_tr, s5_cp_tr, s6_kac_tr],
        ),
    ]

    s7_results = {}
    best_st, best_score, best_arm = None, -1.0, ""
    for arm_name, n_upd, rspecs, tnet, pds in s7_arms:
        led7 = ResourceLedger()
        net7 = make_v2_net(seed=202606)
        st7 = ARDevelopmentalState(net7, lr=3.5e-3, weight_decay=0.02, seed=202670)
        st7.load_checkpoint(CKPT_DIR / "chk07_v2_scratchpad_kac01")
        sup7 = train_v2_supervised(
            st7, s7_mys_tr,
            {"s7_mys": s7_mys_ev, "s5_cp8": s5_cp_un8, "s6_kac": s6_kac_un},
            led7, n_updates=n_upd, batch_size=48, lr_start=3.8e-3, lr_end=7e-4, weight_decay=0.02,
            replay_specs=rspecs, teacher_net=tnet, preserve_datasets=pds, preserve_every=8,
            supervise_every=25, stage_label=f"stage7_{arm_name}",
        )
        e_s1 = eval_free_v2(net7, s1_ev, ledger=led7)
        e_s2a = eval_free_v2(net7, s2a_ev, ledger=led7)
        e_s5a = eval_free_v2(net7, s5_anlu_ev, ledger=led7)
        e_s5c = eval_free_v2(net7, s5_cp_un8, ledger=led7)
        e_s6 = eval_free_v2(net7, s6_kac_un, ledger=led7)
        e_s7 = eval_free_v2(net7, s7_mys_ev, ledger=led7, record_n=8)
        geo7 = qualify_embedding_geometry(net7.params["E"], unseen8_ids)
        led7.finish_timer()
        mean_ret = (e_s1["exact_match"] + e_s2a["exact_match"] + e_s5a["exact_match"] + e_s5c["exact_match"] + e_s6["exact_match"]) / 5.0
        s7_results[arm_name] = {
            "stage7_mystery_sp_exact": e_s7["exact_match"],
            "retention": {
                "S1_lang": e_s1["exact_match"],
                "S2a_elem": e_s2a["exact_match"],
                "S2a_sub_partial": e_s2a["by_cat"].get("sub", 0.0),
                "S5_anlu_ho": e_s5a["exact_match"],
                "S5_copy_un8": e_s5c["exact_match"],
                "S6_kac_unseen": e_s6["exact_match"],
            },
            "mean_5suite_retention": round(mean_ret, 4),
            "unseen8_geo": {k: round(v, 4) for k, v in geo7.items()},
            "ledger": led7.to_dict(),
        }
        print(
            f"  [{arm_name:23s}] S7_mys_sp={e_s7['exact_match']*100:5.1f}% "
            f"| MEAN_5RET={mean_ret*100:5.1f}% (S1={e_s1['exact_match']*100:.0f}% S2a={e_s2a['exact_match']*100:.0f}%[sub={e_s2a['by_cat'].get('sub',0)*100:.0f}%] "
            f"S5a={e_s5a['exact_match']*100:.0f}% S5c={e_s5c['exact_match']*100:.0f}% S6={e_s6['exact_match']*100:.0f}%) "
            f"| FLOPs={led7.total_flops():.2e} ({led7.wall_seconds:.1f}s)"
        )
        score = 0.4 * e_s7["exact_match"] + 0.6 * mean_ret
        if score > best_score:
            best_score, best_st, best_arm = score, st7, arm_name
            manifest["supervision_logs"]["stage7_promoted"] = sup7
            manifest["free_running_samples"]["stage7_mystery_sp"] = e_s7["samples"]

    assert best_st is not None
    best_st.save_checkpoint(
        CKPT_DIR / "chk08_v2_preserved",
        {"stage": f"chk08_v2_preserved_{best_arm}", "metrics": s7_results[best_arm]},
    )
    manifest["stages"]["stage7_preservation"] = s7_results
    manifest["promoted_stage7_arm"] = best_arm
    manifest["total_wall_seconds"] = round(time.perf_counter() - t_global, 2)

    out = LOG_DIR / "urd06_v2_lineage_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== V2 CANONICAL EVOLUTION COMPLETE in {manifest['total_wall_seconds']}s | Promoted chk08: {best_arm} ===")


if __name__ == "__main__":
    main()
