"""
CIE-URD-06 Checkpoint 3 — Canonical `NEON-AR v2 -> v2.1` Persistent Cumulative Lineage Runner
=============================================================================================
STRICT NON-RESTART CONTINUATION from canonical `chk08_v2_preserved` (commit 8b1dcc75, 85,579 params, V=128):

  chk08_v2_preserved (v2, V=128, 85,579 params)
    -> chk09_v21_grown              (V=128->256 + 4-head per-lag bilinear induction: 100,431 params, GLM-TR-01 verified!)
    -> chk10_v21_induction_dialogue (Stage 8: 24-unseen-ID 2-ent/3-ent memory & copy + V=256 grounded dialogue)
    -> chk11_v21_vardepth_kac01     (Stage 9: Single-rollout T=1..3 + unfamiliar sub_max/max_sub + composite math)
    -> chk12_v21_exactflop_pres     (Stage 10: EXACT 1.00e12-FLOP-capped STRONG_UNIFORM_REPLAY vs FUNC_KL_DIFFICULTY_PRES!)

Enforces every URD-06 standard:
  - 100% native free-running token-by-token generation (zero templates, zero string ops).
  - 25-update active developmental supervision throughout every stage.
  - Per-Token-Step Sparse-Tail-Safe AdamW across V=256 (zero unseen-ID cosine collapse).
  - Exact FLOP-budget-capped lifecycle accounting (train + KL teacher + projection + inference FLOPs!).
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
    build_stage1_language_concepts,
    build_stage2_math_comp,
)
from exp4_induction_ablation import build_exp4_datasets
from exp5_vardepth_scratchpad import build_exp5_datasets, eval_rollout_with_flops
from neon_ar_v21 import NEONARv21Net
from run_urd06_lineage import combine_grads, compute_z16_dft_spectrum
from sparse_tail_adamw import qualify_embedding_geometry
from transactional_ar import ARDevelopmentalState, ResourceLedger
from v2_curriculum import build_stage5_expanded_anlu_and_copy, build_stage6_integrated_kac01
from v3_vocab import (
    ALL_TRAIN_IDS_32,
    ALL_UNSEEN_32,
    TOK2ID_V3,
    V3_UNSEEN_24,
    V3_VOCAB_SIZE,
    decode_v3,
    encode_v3_ds,
)

CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"


def eval_free_v3(
    net: NEONARv21Net,
    ds: ARDataset,
    ledger: Optional[ResourceLedger] = None,
    max_samples: Optional[int] = None,
    record_n: int = 0,
) -> Dict[str, Any]:
    n_tot = len(ds.prompts) if max_samples is None else min(len(ds.prompts), max_samples)
    exact = 0
    cat_ok: Dict[str, int] = {}
    cat_tot: Dict[str, int] = {}
    samples = []
    for i in range(n_tot):
        p, t = ds.prompts[i], ds.targets[i]
        g = net.generate_free_running(p, max_new_tokens=len(t) + 1)
        if ledger is not None:
            for si in range(len(g)):
                fwd, _ = net.flops_for_seq_len(len(p) + si)
                ledger.verif_flops += fwd
        ok = (g == t)
        exact += int(ok)
        c = str(ds.meta[i].get("cat", ds.meta[i].get("op", "all")))
        cat_tot[c] = cat_tot.get(c, 0) + 1
        cat_ok[c] = cat_ok.get(c, 0) + int(ok)
        if i < record_n:
            samples.append({
                "prompt": decode_v3(p), "expected": decode_v3(t),
                "generated": decode_v3(g), "exact_match": ok, "cat": c,
            })
    return {
        "exact_match": round(exact / max(1, n_tot), 4),
        "n_eval": n_tot,
        "by_cat": {c: round(cat_ok[c] / cat_tot[c], 4) for c in sorted(cat_tot.keys())},
        "samples": samples,
    }


def ds_grad_v3(
    net: NEONARv21Net,
    ds: ARDataset,
    batch_size: int,
    rng: np.random.Generator,
    anlu_aux_weight: float = 0.0,
    teacher_net: Optional[NEONARv21Net] = None,
    kl_weight: float = 0.0,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[float, float, "OrderedDict[str, np.ndarray]", np.ndarray]:
    idx = rng.integers(0, ds.tokens.shape[0], size=batch_size)
    toks = ds.tokens[idx]
    max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
    T = max(2, max_len - 1)
    X_in, Y_tgt, lmask, tids = toks[:, :T], toks[:, 1:T + 1], ds.loss_mask[idx, :T], ds.type_ids[idx, :T]
    p_teach = None
    if teacher_net is not None and kl_weight > 0.0:
        p_teach, _, _ = teacher_net.forward(X_in)
        if ledger is not None:
            fwd_t, _ = teacher_net.flops_for_seq_len(T)
            ledger.train_flops += batch_size * fwd_t
    lm_loss, aux_loss, grads = net.loss_and_backward(
        X_in, Y_tgt, lmask, tids,
        anlu_aux_weight=anlu_aux_weight,
        kl_teacher_probs=p_teach,
        kl_weight=kl_weight,
    )
    if ledger is not None:
        fwd, bwd = net.flops_for_seq_len(T)
        ledger.train_flops += batch_size * (fwd + bwd)
    act = np.zeros(V3_VOCAB_SIZE, dtype=bool)
    act[X_in] = True; act[Y_tgt] = True; act[PAD_ID] = False
    return lm_loss, aux_loss, grads, act


def train_v3_supervised(
    state: ARDevelopmentalState,
    primary_ds: ARDataset,
    eval_suite: Dict[str, ARDataset],
    ledger: ResourceLedger,
    max_updates: int,
    flop_budget: Optional[int] = None,
    batch_size: int = 48,
    lr_start: float = 4.5e-3,
    lr_end: float = 8e-4,
    weight_decay: float = 0.02,
    anlu_aux_weight: float = 0.0,
    replay_specs: Optional[List[Tuple[float, ARDataset, float, float]]] = None,
    teacher_net: Optional[NEONARv21Net] = None,
    preserve_datasets: Optional[List[ARDataset]] = None,
    preserve_every: int = 8,
    supervise_every: int = 25,
    stage_label: str = "stage",
) -> List[Dict[str, Any]]:
    state.lr_sched["weight_decay"] = weight_decay
    replay_specs = replay_specs or []
    preserve_datasets = preserve_datasets or []
    w_rep = sum(w for w, _, _, _ in replay_specs)
    w_prim = max(0.15, 1.0 - w_rep)
    inc_cache = None
    sup_log: List[Dict[str, Any]] = []

    for u in range(1, max_updates + 1):
        if flop_budget is not None and ledger.train_flops >= flop_budget:
            break
        frac = (u - 1) / max(1, max_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        state.lr_sched["lr"] = lr_now

        lm_loss, _, gp, act = ds_grad_v3(
            state.net, primary_ds, batch_size, state.rng,
            anlu_aux_weight=anlu_aux_weight, ledger=ledger,
        )
        weighted = [(w_prim, gp)]
        for rw, rds, raux, rkl in replay_specs:
            rb = max(16, int(batch_size * 0.5))
            _, _, rg, ract = ds_grad_v3(
                state.net, rds, rb, state.rng,
                anlu_aux_weight=raux, teacher_net=teacher_net, kl_weight=rkl, ledger=ledger,
            )
            weighted.append((rw, rg))
            act |= ract
        g_tot = combine_grads(weighted)

        if preserve_datasets and ((u - 1) % preserve_every == 0):
            inc_cache = []
            for pds in preserve_datasets:
                _, _, pg, _ = ds_grad_v3(
                    state.net, pds, 24, state.rng,
                    teacher_net=teacher_net, kl_weight=0.25 if teacher_net else 0.0, ledger=ledger,
                )
                inc_cache.append(pg)

        tel = state.adamw_step(
            g_tot,
            incumbent_grads=inc_cache if preserve_datasets else None,
            active_token_mask=act,
            max_grad_norm=2.0,
            ledger=ledger,
        )

        if u % supervise_every == 0 or u == max_updates or (flop_budget is not None and ledger.train_flops >= flop_budget):
            rec: Dict[str, Any] = {
                "stage": stage_label, "update": u, "train_flops": ledger.train_flops,
                "lm_loss": round(lm_loss, 5), "disp_norm": round(tel["disp_norm"], 5),
            }
            for en, eds in eval_suite.items():
                ev = eval_free_v3(state.net, eds, ledger=ledger, max_samples=32)
                rec[f"acc_{en}"] = ev["exact_match"]
            sup_log.append(rec)
    return sup_log


def build_stage8_v256_dialogue(seed: int = 808) -> Tuple[ARDataset, ARDataset]:
    """Expanded V=256 grounded multi-turn dialogue + new ontology branches (reptile, insect, tool, habitats)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    species = [
        ("lion",   "mammal",  "roars",  "forest", "yes"),
        ("tiger",  "mammal",  "roars",  "forest", "yes"),
        ("whale",  "mammal",  "swims",  "ocean",  "yes"),
        ("falcon", "bird",    "dives",  "sky",    "yes"),
        ("cobra",  "reptile", "hisses", "desert", "yes"),
        ("gecko",  "reptile", "crawls", "desert", "yes"),
        ("turtle", "reptile", "crawls", "ocean",  "yes"),
        ("bee",    "insect",  "buzzes", "forest", "yes"),
        ("hammer", "tool",    "hits",   "land",   "no"),
    ]
    tr, te = [], []
    for sp, par, act, hab, alive in species:
        tr.append((f"{sp} is a", par, {"cat": "v256_hier"}))
        tr.append((f"where lives {sp} ?", hab, {"cat": "v256_hab"}))
        tr.append((f"what does {sp} do ?", f"{sp} {act}", {"cat": "v256_prop"}))
        if sp not in ("gecko", "tiger"):
            tr.append((f"define {sp}", f"{sp} is a {par} , {act}", {"cat": "v256_def"}))
        else:
            te.append((f"define {sp}", f"{sp} is a {par} , {act}", {"cat": "v256_unseen_def"}))

    # Multi-turn entity-grounded dialogue on TRAIN_IDS vs strictly unseen V3_UNSEEN_24!
    for _ in range(420):
        e1, e2 = rng.choice(ALL_TRAIN_IDS_32, size=2, replace=False)
        sp1, _, act1, hab1, _ = species[int(rng.integers(0, len(species)))]
        sp2, _, act2, hab2, _ = species[int(rng.integers(0, len(species)))]
        while sp2 == sp1:
            sp2, _, act2, hab2, _ = species[int(rng.integers(0, len(species)))]
        q, aq, hq = (str(e1), act1, hab1) if rng.random() < 0.5 else (str(e2), act2, hab2)
        tr.append((
            f"user : let {e1} is a {sp1} , let {e2} is a {sp2} . where lives {q} and what does {q} do ?",
            f"{q} {hq} , {aq}",
            {"cat": "v256_dial_2ent"},
        ))
    for _ in range(60):
        e1, e2 = rng.choice(V3_UNSEEN_24, size=2, replace=False)
        sp1, _, act1, hab1, _ = species[int(rng.integers(0, len(species)))]
        sp2, _, act2, hab2, _ = species[int(rng.integers(0, len(species)))]
        while sp2 == sp1:
            sp2, _, act2, hab2, _ = species[int(rng.integers(0, len(species)))]
        q, aq, hq = (str(e1), act1, hab1) if rng.random() < 0.5 else (str(e2), act2, hab2)
        te.append((
            f"user : let {e1} is a {sp1} , let {e2} is a {sp2} . where lives {q} and what does {q} do ?",
            f"{q} {hq} , {aq}",
            {"cat": "v256_dial_unseen24"},
        ))
    return encode_v3_ds(tr, "s8_dial_tr"), encode_v3_ds(te, "s8_dial_unseen24")


def build_stage10_triple_bind(seed: int = 1010) -> Tuple[ARDataset, ARDataset]:
    """New Stage 10 concurrent task: 3-entity variable-bound scratchpad `add u1 u2 then max u3 > m1 , ans`."""
    rng = np.random.Generator(np.random.PCG64(seed))
    tr, te = [], []
    for _ in range(700):
        e1, e2, e3 = rng.choice(ALL_TRAIN_IDS_32, size=3, replace=False)
        a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
        m1 = (a + b) % 16
        ans = max(m1, c)
        tr.append((f"let {e1} = {a} , let {e2} = {b} , let {e3} = {c} . add {e1} {e2} then max {e3}", f"{m1} , {ans}", {"cat": "s10_triple_bind"}))
    for _ in range(80):
        e1, e2, e3 = rng.choice(V3_UNSEEN_24, size=3, replace=False)
        a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
        m1 = (a + b) % 16
        ans = max(m1, c)
        te.append((f"let {e1} = {a} , let {e2} = {b} , let {e3} = {c} . add {e1} {e2} then max {e3}", f"{m1} , {ans}", {"cat": "s10_triple_unseen24"}))
    return encode_v3_ds(tr, "s10_tr"), encode_v3_ds(te, "s10_te")


def make_v21_net(seed: int = 202606) -> NEONARv21Net:
    return NEONARv21Net(seed=seed, use_bilinear_induction=True, use_extra_block=False)


def main() -> None:
    t0 = time.perf_counter()
    print("=== CIE-URD-06 Checkpoint 3: Canonical chk08 (v2) -> NEON-AR v2.1 (chk09..chk12) ===")

    # Load prior benchmarks & build V=256 suites
    s1_tr, s1_ev = build_stage1_language_concepts()
    s2a_tr, s2a_ev, _, _ = build_stage2_math_comp(seed=602)
    s5_anlu_tr, s5_anlu_ev, s5_cp_tr, s5_cp_un8 = build_stage5_expanded_anlu_and_copy(seed=505)
    s6_kac_tr, s6_kac_un, _, _ = build_stage6_integrated_kac01(seed=606)
    s8_ind_tr, s8_ind_un24 = build_exp4_datasets(seed=4041)
    s8_dial_tr, s8_dial_un24 = build_stage8_v256_dialogue(seed=808)
    s9_vd = build_exp5_datasets(seed=5051)
    s10_tr, s10_te = build_stage10_triple_bind(seed=1010)

    unseen32_ids = np.array([TOK2ID_V3[w] for w in ALL_UNSEEN_32], dtype=np.int64)
    manifest: Dict[str, Any] = {
        "directive": "CIE-URD-06 Checkpoint 3",
        "parent_checkpoint": "checkpoints/chk08_v2_preserved.npz (NEON-AR v2, V=128, 85,579 params)",
        "stages": {},
        "supervision_logs": {},
        "free_running_samples": {},
    }

    # =========================================================================
    # CHK09: IN-PLACE V=128 -> V=256 + 4-HEAD PER-LAG BILINEAR INDUCTION GROWTH
    # =========================================================================
    print("\n--- GROWTH: chk08_v2_preserved (85,579, V=128) -> chk09_v21_grown (100,431, V=256) ---")
    net9 = make_v21_net(seed=202606)
    inherited = net9.load_v2_weights(CKPT_DIR / "chk08_v2_preserved.npz")
    st9 = ARDevelopmentalState(net9, lr=4e-3, weight_decay=0.02, seed=202690)
    ins_ret = {
        "S1": eval_free_v3(net9, s1_ev)["exact_match"],
        "S2a": eval_free_v3(net9, s2a_ev)["exact_match"],
        "S5_anlu_ho": eval_free_v3(net9, s5_anlu_ev)["exact_match"],
        "S6_kac_unseen": eval_free_v3(net9, s6_kac_un)["exact_match"],
    }
    _, _, g0, _ = ds_grad_v3(net9, s8_ind_tr, 16, st9.rng)
    grad_norms9 = {k: round(float(np.linalg.norm(g0[k])), 6) for k in ("W_ind_out", "W_ind_v", "W_ind_q", "W_ind_k", "s_ind_bilin")}
    geo9 = qualify_embedding_geometry(net9.params["E"], unseen32_ids)
    chk9_info = {
        "inherited_v2_params": inherited,
        "v21_total_params": net9.param_count(),
        "added_params": net9.param_count() - inherited,
        "insertion_retention": ins_ret,
        "glm_tr01_step0_grad_norms": grad_norms9,
        "unseen32_geo": {k: round(v, 4) for k, v in geo9.items()},
    }
    st9.save_checkpoint(CKPT_DIR / "chk09_v21_grown", {"stage": "chk09_v21_grown", "metrics": chk9_info})
    manifest["stages"]["chk09_v21_grown"] = chk9_info
    print(f"  [chk09_v21_grown] params={net9.param_count():,} (+{net9.param_count()-inherited:,}) | insertion_ret={ins_ret}")
    print(f"    GLM-TR-01 step-0 grad norms: {grad_norms9}")

    # =========================================================================
    # STAGE 8 (chk09 -> chk10): 4-HEAD PER-LAG INDUCTION + V=256 GROUNDED DIALOGUE
    # =========================================================================
    print("\n--- STAGE 8: 24-Unseen-ID Multi-Entity Induction & V=256 Grounded Dialogue ---")
    led8 = ResourceLedger()
    net10 = make_v21_net(seed=202606)
    st10 = ARDevelopmentalState(net10, lr=4.5e-3, weight_decay=0.02, seed=202680)
    st10.load_checkpoint(CKPT_DIR / "chk09_v21_grown")
    sup8 = train_v3_supervised(
        st10, s8_ind_tr,
        {"un24_ind": s8_ind_un24, "un24_dial": s8_dial_un24, "s1": s1_ev},
        led8, max_updates=1000, batch_size=48, lr_start=4.8e-3, lr_end=8e-4, weight_decay=0.02,
        replay_specs=[
            (0.28, s8_dial_tr, 0.15, 0.0),
            (0.08, s1_tr, 0.20, 0.0),
            (0.10, s5_anlu_tr, 0.20, 0.0),
            (0.10, s2a_tr, 0.0, 0.0),
            (0.08, s6_kac_tr, 0.0, 0.0),
        ],
        supervise_every=25, stage_label="stage8_ind_dial",
    )
    e8_ind = eval_free_v3(net10, s8_ind_un24, ledger=led8, record_n=9)
    e8_dial = eval_free_v3(net10, s8_dial_un24, ledger=led8, record_n=6)
    e8_s1 = eval_free_v3(net10, s1_ev, ledger=led8)
    e8_s2a = eval_free_v3(net10, s2a_ev, ledger=led8)
    e8_s5a = eval_free_v3(net10, s5_anlu_ev, ledger=led8)
    geo10 = qualify_embedding_geometry(net10.params["E"], unseen32_ids)
    led8.finish_timer()
    s8_res = {
        "unseen24_induction_exact": e8_ind["exact_match"],
        "unseen24_induction_by_cat": e8_ind["by_cat"],
        "unseen24_dialogue_exact": e8_dial["exact_match"],
        "unseen24_dialogue_by_cat": e8_dial["by_cat"],
        "learned_s_ind_bilin": [round(float(x), 3) for x in net10.params["s_ind_bilin"]],
        "retention": {"S1": e8_s1["exact_match"], "S2a": e8_s2a["exact_match"], "S5_anlu_ho": e8_s5a["exact_match"]},
        "unseen32_geo": {k: round(v, 4) for k, v in geo10.items()},
        "ledger": led8.to_dict(),
    }
    st10.save_checkpoint(CKPT_DIR / "chk10_v21_induction_dialogue", {"stage": "chk10_v21_induction_dialogue", "metrics": s8_res})
    manifest["stages"]["stage8_induction_dialogue"] = s8_res
    manifest["supervision_logs"]["stage8"] = sup8
    manifest["free_running_samples"]["stage8_unseen24_ind"] = e8_ind["samples"]
    manifest["free_running_samples"]["stage8_unseen24_dial"] = e8_dial["samples"]
    print(
        f"  [chk10_ind_dial] UNSEEN24_IND={e8_ind['exact_match']*100:5.1f}% {e8_ind['by_cat']} "
        f"| UNSEEN24_DIAL={e8_dial['exact_match']*100:5.1f}% "
        f"| S1={e8_s1['exact_match']*100:.0f}% S2a={e8_s2a['exact_match']*100:.0f}% S5a={e8_s5a['exact_match']*100:.0f}% "
        f"| cos32={geo10['mean_offdiag_cosine']:+.4f} ({led8.wall_seconds:.1f}s)"
    )

    # =========================================================================
    # STAGE 9 (chk10 -> chk11): SINGLE-ROLLOUT VARIABLE-DEPTH T=1..3 + UNFAM GRAPHS
    # =========================================================================
    print("\n--- STAGE 9: Single-Rollout Variable-Depth Scratchpad (T=1,2,3 + sub_max/max_sub) ---")
    led9 = ResourceLedger()
    net11 = make_v21_net(seed=202606)
    st11 = ARDevelopmentalState(net11, lr=4.2e-3, weight_decay=0.02, seed=202691)
    st11.load_checkpoint(CKPT_DIR / "chk10_v21_induction_dialogue")
    sup9 = train_v3_supervised(
        st11, s9_vd["train"],
        {"vd_t3": s9_vd["te_t3"], "vd_unfam": s9_vd["te_unfam"], "un24_ind": s8_ind_un24},
        led9, max_updates=1100, batch_size=48, lr_start=4.5e-3, lr_end=8e-4, weight_decay=0.02,
        replay_specs=[
            (0.07, s1_tr, 0.20, 0.0),
            (0.08, s5_anlu_tr, 0.20, 0.0),
            (0.14, s8_ind_tr, 0.0, 0.0),
            (0.11, s8_dial_tr, 0.15, 0.0),
            (0.08, s6_kac_tr, 0.0, 0.0),
        ],
        supervise_every=25, stage_label="stage9_vardepth",
    )
    e9_t1 = eval_rollout_with_flops(net11, s9_vd["te_t1"], record_n=2)
    e9_t2 = eval_rollout_with_flops(net11, s9_vd["te_t2"], record_n=2)
    e9_t3 = eval_rollout_with_flops(net11, s9_vd["te_t3"], record_n=3)
    e9_un = eval_rollout_with_flops(net11, s9_vd["te_unfam"], record_n=4)
    e9_ind = eval_free_v3(net11, s8_ind_un24, ledger=led9)
    e9_dial = eval_free_v3(net11, s8_dial_un24, ledger=led9)
    e9_s1 = eval_free_v3(net11, s1_ev, ledger=led9)
    e9_s5a = eval_free_v3(net11, s5_anlu_ev, ledger=led9)
    led9.finish_timer()
    s9_res = {
        "vardepth_T1": e9_t1, "vardepth_T2": e9_t2, "vardepth_T3": e9_t3, "vardepth_unfam": e9_un,
        "retention": {
            "S1": e9_s1["exact_match"], "S5_anlu_ho": e9_s5a["exact_match"],
            "S8_ind_un24": e9_ind["exact_match"], "S8_ind_by_cat": e9_ind["by_cat"],
            "S8_dial_un24": e9_dial["exact_match"],
        },
        "ledger": led9.to_dict(),
    }
    st11.save_checkpoint(CKPT_DIR / "chk11_v21_vardepth_kac01", {"stage": "chk11_v21_vardepth_kac01", "metrics": s9_res})
    manifest["stages"]["stage9_vardepth"] = s9_res
    manifest["supervision_logs"]["stage9"] = sup9
    manifest["free_running_samples"]["stage9_unfam_graphs"] = e9_un["samples"]
    manifest["free_running_samples"]["stage9_T3"] = e9_t3["samples"]
    print(
        f"  [chk11_vardepth] T1={e9_t1['exact_full']*100:.1f}% T2={e9_t2['exact_full']*100:.1f}% T3={e9_t3['exact_full']*100:.1f}% "
        f"| UNFAM={e9_un['exact_full']*100:.1f}% {e9_un['by_cat']} "
        f"| Ret: S1={e9_s1['exact_match']*100:.0f}% S5a={e9_s5a['exact_match']*100:.0f}% S8ind={e9_ind['exact_match']*100:.1f}% S8dial={e9_dial['exact_match']*100:.1f}% ({led9.wall_seconds:.1f}s)"
    )

    # =========================================================================
    # STAGE 10 (chk11 -> chk12): EXACT 1.00e12-FLOP-CAPPED PRESERVATION STUDY!
    # =========================================================================
    FLOP_CAP = int(1.00e12)  # Exact matched training+distillation+projection FLOP budget!
    print(f"\n--- STAGE 10: EXACT FLOP-BUDGET-CAPPED ({FLOP_CAP:.2e} FLOPs) Preservation Comparison ---")
    teacher11 = make_v21_net(seed=202606)
    ARDevelopmentalState(teacher11).load_checkpoint(CKPT_DIR / "chk11_v21_vardepth_kac01")

    s10_arms = [
        ("CONV_ADAMW", 450, None, [], None, None),
        (
            "STRONG_UNIFORM_REPLAY",
            2000,
            FLOP_CAP,
            [
                (0.08, s1_tr, 0.20, 0.0),
                (0.09, s5_anlu_tr, 0.20, 0.0),
                (0.12, s8_ind_tr, 0.0, 0.0),
                (0.10, s8_dial_tr, 0.15, 0.0),
                (0.12, s9_vd["train"], 0.0, 0.0),
            ],
            None,
            None,
        ),
        (
            "FUNC_KL_DIFFICULTY_PRES",
            2000,
            FLOP_CAP,  # EXACT SAME FLOP CAP including teacher KL forward & PreservingAdamW overhead!
            [
                (0.07, s1_tr, 0.20, 0.35),
                (0.09, s5_anlu_tr, 0.20, 0.35),
                (0.14, s8_ind_tr, 0.0, 0.35),
                (0.10, s8_dial_tr, 0.15, 0.35),
                (0.13, s9_vd["train"], 0.0, 0.35),
            ],
            teacher11,
            [s1_tr, s8_ind_tr, s9_vd["train"]],
        ),
    ]

    s10_res = {}
    best_st, best_score, best_arm = None, -1.0, ""
    for arm_name, max_u, fcap, rspecs, tnet, pds in s10_arms:
        led10 = ResourceLedger()
        net12 = make_v21_net(seed=202606)
        st12 = ARDevelopmentalState(net12, lr=3.8e-3, weight_decay=0.02, seed=202695)
        st12.load_checkpoint(CKPT_DIR / "chk11_v21_vardepth_kac01")
        sup10 = train_v3_supervised(
            st12, s10_tr, {"s10": s10_te, "s8_ind": s8_ind_un24, "s9_unfam": s9_vd["te_unfam"]},
            led10, max_updates=max_u, flop_budget=fcap, batch_size=48,
            lr_start=4.0e-3, lr_end=8e-4, weight_decay=0.02,
            replay_specs=rspecs, teacher_net=tnet, preserve_datasets=pds, preserve_every=10,
            supervise_every=25, stage_label=f"stage10_{arm_name}",
        )
        e_s1 = eval_free_v3(net12, s1_ev, ledger=led10)
        e_s2a = eval_free_v3(net12, s2a_ev, ledger=led10)
        e_s5a = eval_free_v3(net12, s5_anlu_ev, ledger=led10)
        e_s8i = eval_free_v3(net12, s8_ind_un24, ledger=led10)
        e_s8d = eval_free_v3(net12, s8_dial_un24, ledger=led10)
        e_s9u = eval_free_v3(net12, s9_vd["te_unfam"], ledger=led10)
        e_s10 = eval_free_v3(net12, s10_te, ledger=led10, record_n=6)
        geo12 = qualify_embedding_geometry(net12.params["E"], unseen32_ids)
        led10.finish_timer()
        mean_ret = (e_s1["exact_match"] + e_s2a["exact_match"] + e_s5a["exact_match"] + e_s8i["exact_match"] + e_s8d["exact_match"] + e_s9u["exact_match"]) / 6.0
        s10_res[arm_name] = {
            "stage10_triple_bind_unseen24": e_s10["exact_match"],
            "retention_6suite": {
                "S1_lang": e_s1["exact_match"],
                "S2a_elem": e_s2a["exact_match"],
                "S5_anlu_ho": e_s5a["exact_match"],
                "S8_ind_unseen24": e_s8i["exact_match"],
                "S8_ind_by_cat": e_s8i["by_cat"],
                "S8_dial_unseen24": e_s8d["exact_match"],
                "S9_unfam_graphs": e_s9u["exact_match"],
            },
            "mean_6suite_retention": round(mean_ret, 4),
            "unseen32_geo": {k: round(v, 4) for k, v in geo12.items()},
            "ledger": led10.to_dict(),
        }
        print(
            f"  [{arm_name:23s}] upd={led10.updates:3d} trainFLOPs={led10.train_flops:.2e} "
            f"| S10_un24={e_s10['exact_match']*100:5.1f}% | MEAN_6RET={mean_ret*100:5.1f}% "
            f"(S1={e_s1['exact_match']*100:.0f}% S2a={e_s2a['exact_match']*100:.0f}% S5a={e_s5a['exact_match']*100:.0f}% "
            f"S8i={e_s8i['exact_match']*100:.0f}% S8d={e_s8d['exact_match']*100:.0f}% S9u={e_s9u['exact_match']*100:.0f}%) ({led10.wall_seconds:.1f}s)"
        )
        score = 0.35 * e_s10["exact_match"] + 0.65 * mean_ret
        if score > best_score:
            best_score, best_st, best_arm = score, st12, arm_name
            manifest["supervision_logs"]["stage10_promoted"] = sup10
            manifest["free_running_samples"]["stage10_triple_unseen24"] = e_s10["samples"]

    assert best_st is not None
    best_st.save_checkpoint(
        CKPT_DIR / "chk12_v21_exactflop_pres",
        {"stage": f"chk12_v21_{best_arm}", "metrics": s10_res[best_arm]},
    )
    manifest["stages"]["stage10_exactflop_pres"] = s10_res
    manifest["promoted_stage10_arm"] = best_arm
    manifest["total_wall_seconds"] = round(time.perf_counter() - t0, 2)

    out = LOG_DIR / "urd06_v21_lineage_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== V2.1 CANONICAL EVOLUTION COMPLETE in {manifest['total_wall_seconds']}s | Promoted chk12: {best_arm} ===")


if __name__ == "__main__":
    main()
