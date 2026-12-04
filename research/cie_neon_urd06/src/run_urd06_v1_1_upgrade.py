"""
CIE-URD-06 — `NEON-AR v1.1` Upgrade: Testing `URD06-T6` (Sparse-Tail-Safe AdamW)
             + Full Z_16 Elementary Grokking + Unseen-ID Binding & Distributed Causal Patching
==============================================================================================
Directly tests the mathematical diagnosis from `NEON-AR v1.0`:
  1. In `v1.0`, standard AdamW's scale-invariant `m / sqrt(v) = sign(h)` amplified tiny `1e-5`
     softmax negative tails on unvisited tied-embedding rows `E[ivo..leo]`, collapsing their
     pairwise cosine similarity from `0.062 -> 0.935` (`URD06-T6`) and destroying unseen-ID
     discrimination (`conv_mem=47.5%`, `concept_gen_action` ID copy=`0.0%`).
  2. Here we apply the 100% vocabulary-blind `URD06-T6` fix (`active_token_mask`: full AdamW
     on tokens occurring in the current batch `X_in`/`Y_tgt`, un-amplified plain SGD `-lr * g`
     with zero WD on unvisited rows) AND give Stage 2a sufficient updates (`2,800`) for `sub`
     to complete its cyclic DFT grokking transition before Stage 2b, 3, and 4!
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ar_curriculum import (
    ARDataset,
    EOS_ID,
    ID2TOK,
    PAD_ID,
    TOK2ID,
    UNSEEN_IDS,
    VOCAB_SIZE,
    build_stage1_language_concepts,
    build_stage2_math_comp,
    build_stage3_conversational_binding,
    build_stage3_fullrank_span_train,
    build_stage4_mystery_ar,
)
from neon_ar import NEONARNet
from transactional_ar import ARDevelopmentalState, ResourceLedger
from run_urd06_lineage import (
    combine_grads,
    compute_z16_dft_spectrum,
    decode_tokens,
    eval_free_running,
    flops_for_seq_len,
    probe_and_patch_stage4_mystery,
    probe_polysemy_sense_lowo,
    sample_batch_trimmed,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"


def unseen_embedding_geometry(E: np.ndarray) -> Dict[str, Any]:
    idx = [TOK2ID[w] for w in UNSEEN_IDS]
    Eu = E[idx]
    norms = np.linalg.norm(Eu, axis=1)
    C = (Eu @ Eu.T) / np.outer(norms, norms)
    off = [float(C[i, j]) for i in range(4) for j in range(4) if i != j]
    return {
        "norms": {w: round(float(norms[i]), 4) for i, w in enumerate(UNSEEN_IDS)},
        "mean_offdiag_cosine": round(float(np.mean(off)), 4),
        "max_offdiag_cosine": round(float(np.max(off)), 4),
    }


def dataset_grad_with_active(
    net: NEONARNet,
    ds: ARDataset,
    batch_size: int,
    rng: np.random.Generator,
    anlu_aux_weight: float = 0.0,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[float, float, "OrderedDict[str, np.ndarray]", np.ndarray]:
    X_in, Y_tgt, lmask, tids = sample_batch_trimmed(ds, batch_size, rng)
    lm_loss, aux_loss, grads = net.loss_and_backward(X_in, Y_tgt, lmask, tids, anlu_aux_weight=anlu_aux_weight)
    if ledger is not None:
        fwd, bwd = flops_for_seq_len(net, X_in.shape[1])
        ledger.train_flops += batch_size * (fwd + bwd)
    act = np.zeros(VOCAB_SIZE, dtype=bool)
    act[X_in] = True
    act[Y_tgt] = True
    act[PAD_ID] = False
    return lm_loss, aux_loss, grads, act


def train_stage_sparse_tail(
    state: ARDevelopmentalState,
    primary_ds: ARDataset,
    eval_suite: Dict[str, ARDataset],
    ledger: ResourceLedger,
    n_updates: int,
    batch_size: int = 64,
    lr_start: float = 5.0e-3,
    lr_end: float = 1.0e-3,
    weight_decay: float = 0.05,
    anlu_aux_weight: float = 0.20,
    replay_datasets: Optional[List[Tuple[float, ARDataset, float]]] = None,
    preserve_datasets: Optional[List[ARDataset]] = None,
    preserve_every: int = 8,
    supervise_every: int = 25,
    stage_label: str = "stage",
) -> List[Dict[str, Any]]:
    state.lr_sched["weight_decay"] = weight_decay
    sup_log: List[Dict[str, Any]] = []
    replay_datasets = replay_datasets or []
    preserve_datasets = preserve_datasets or []

    w_replay_tot = sum(w for w, _, _ in replay_datasets)
    w_primary = max(0.1, 1.0 - w_replay_tot)
    inc_grads_cache: Optional[List["OrderedDict[str, np.ndarray]"]] = None

    for u in range(1, n_updates + 1):
        frac = (u - 1) / max(1, n_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        state.lr_sched["lr"] = lr_now

        lm_loss, aux_loss, g_prim, act_mask = dataset_grad_with_active(
            state.net, primary_ds, batch_size, state.rng, anlu_aux_weight=anlu_aux_weight, ledger=ledger
        )
        weighted_grads = [(w_primary, g_prim)]
        for rw, rds, raux in replay_datasets:
            rb = max(16, int(batch_size * 0.5))
            _, _, rg, ract = dataset_grad_with_active(state.net, rds, rb, state.rng, anlu_aux_weight=raux, ledger=ledger)
            weighted_grads.append((rw, rg))
            act_mask |= ract
        g_tot = combine_grads(weighted_grads)

        if preserve_datasets and ((u - 1) % preserve_every == 0):
            inc_grads_cache = []
            for pds in preserve_datasets:
                _, _, pg, _ = dataset_grad_with_active(state.net, pds, 32, state.rng, anlu_aux_weight=0.0, ledger=ledger)
                inc_grads_cache.append(pg)

        step_tel = state.adamw_step(
            g_tot,
            incumbent_grads=inc_grads_cache if preserve_datasets else None,
            safety_margin=0.0,
            active_embed_wd=True,
            active_token_mask=act_mask,
            ledger=ledger,
        )

        if u % supervise_every == 0 or u == n_updates:
            rec: Dict[str, Any] = {
                "stage": stage_label,
                "update": u,
                "lr": round(lr_now, 6),
                "lm_loss": round(lm_loss, 5),
                "disp_norm": round(step_tel["disp_norm"], 5),
                "proj_dist": round(step_tel["proj_distortion"], 5),
            }
            for ename, eds in eval_suite.items():
                ev = eval_free_running(state.net, eds, ledger=ledger, max_samples=40)
                rec[f"acc_{ename}"] = round(ev["exact_match"], 4)
            sup_log.append(rec)

    return sup_log


def causal_workspace_patch_distributed(net: NEONARNet, seed: int = 913) -> Dict[str, Any]:
    """
    Tests distributed causal workspace control on STRICTLY UNSEEN identifiers (`ivo..leo`):
      1. `conv_mem`: patches layer-0 workspace over the declaration clause `pos=0..9`
         (`remember i1 has v1 , i2 has v2 .`) keeping the query `what has q_id ? >` UNTOUCHED!
      2. `var_bind_add`: patches layer-0 workspace over `pos=0..10` (`let i1 = a , let i2 = b ,`)
         keeping `add i1 i2 >` UNTOUCHED!
      3. `concept_gen_action`: patches layer-0 workspace over `pos=0..6` (`let ent is a kind .`)
         keeping `what does ent do ? >` UNTOUCHED — verifying both action AND entity flip!
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n = 60

    mem_base, mem_flip = 0, 0
    for _ in range(n):
        i1, i2 = rng.choice(UNSEEN_IDS, size=2, replace=False)
        v1 = int(rng.integers(0, 16))
        v1_cf = (v1 + int(rng.integers(1, 16))) % 16
        v2 = int(rng.integers(0, 16))
        p1 = [TOK2ID[w] for w in ["<BOS>", "remember", str(i1), "has", str(v1), ",", str(i2), "has", str(v2), ".", "what", "has", str(i1), "?", ">"]]
        p2 = [TOK2ID[w] for w in ["<BOS>", "remember", str(i1), "has", str(v1_cf), ",", str(i2), "has", str(v2), ".", "what", "has", str(i1), "?", ">"]]
        if net.generate_free_running(p1, 3) == [TOK2ID[str(v1)], EOS_ID]:
            mem_base += 1
        _, _, c2 = net.forward(np.array([p2], dtype=np.int64))
        sl = c2["layer_caches"][0]["h_out"][0, :10, :].copy()
        if net.generate_free_running(p1, 3, h_patch=(0, slice(0, 10), sl)) == [TOK2ID[str(v1_cf)], EOS_ID]:
            mem_flip += 1

    vb_base, vb_flip = 0, 0
    for _ in range(n):
        i1, i2 = rng.choice(UNSEEN_IDS, size=2, replace=False)
        a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        a2 = (a + int(rng.integers(1, 16))) % 16
        p1 = [TOK2ID[w] for w in ["<BOS>", "let", str(i1), "=", str(a), ",", "let", str(i2), "=", str(b), ",", "add", str(i1), str(i2), ">"]]
        p2 = [TOK2ID[w] for w in ["<BOS>", "let", str(i1), "=", str(a2), ",", "let", str(i2), "=", str(b), ",", "add", str(i1), str(i2), ">"]]
        if net.generate_free_running(p1, 3) == [TOK2ID[str((a + b) % 16)], EOS_ID]:
            vb_base += 1
        _, _, c2 = net.forward(np.array([p2], dtype=np.int64))
        sl = c2["layer_caches"][0]["h_out"][0, :11, :].copy()
        if net.generate_free_running(p1, 3, h_patch=(0, slice(0, 11), sl)) == [TOK2ID[str((a2 + b) % 16)], EOS_ID]:
            vb_flip += 1

    kinds = [("dog", "barks"), ("cat", "meows"), ("wolf", "howls"), ("eagle", "flies"), ("car", "drives"), ("boat", "floats")]
    cg_base_full, cg_flip_full, cg_flip_action = 0, 0, 0
    cg_examples = []
    for t_i in range(n):
        ent = str(rng.choice(UNSEEN_IDS))
        k1_i = int(rng.integers(0, len(kinds)))
        k2_i = (k1_i + int(rng.integers(1, len(kinds)))) % len(kinds)
        k1, a1 = kinds[k1_i]
        k2, a2 = kinds[k2_i]
        p1 = [TOK2ID[w] for w in ["<BOS>", "let", ent, "is", "a", k1, ".", "what", "does", ent, "do", "?", ">"]]
        p2 = [TOK2ID[w] for w in ["<BOS>", "let", ent, "is", "a", k2, ".", "what", "does", ent, "do", "?", ">"]]
        g1 = net.generate_free_running(p1, 4)
        if g1 == [TOK2ID[ent], TOK2ID[a1], EOS_ID]:
            cg_base_full += 1
        _, _, c2 = net.forward(np.array([p2], dtype=np.int64))
        sl = c2["layer_caches"][0]["h_out"][0, :7, :].copy()
        g2 = net.generate_free_running(p1, 4, h_patch=(0, slice(0, 7), sl))
        if g2 == [TOK2ID[ent], TOK2ID[a2], EOS_ID]:
            cg_flip_full += 1
        if len(g2) >= 3 and g2[1] == TOK2ID[a2] and g2[2] == EOS_ID:
            cg_flip_action += 1
        if t_i < 6:
            cg_examples.append({
                "orig_prompt": decode_tokens(p1),
                "orig_gen": decode_tokens(g1),
                "patched_clause_layer0": f"{k1} -> {k2}",
                "patched_gen": decode_tokens(g2),
                "expected_cf": f"{ent} {a2} <EOS>",
            })

    return {
        "conv_mem_base_acc": round(mem_base / n, 4),
        "conv_mem_l0_clause_causal_flip": round(mem_flip / n, 4),
        "var_bind_add_base_acc": round(vb_base / n, 4),
        "var_bind_add_l0_clause_causal_flip": round(vb_flip / n, 4),
        "concept_gen_base_full_exact": round(cg_base_full / n, 4),
        "concept_gen_l0_clause_full_causal_flip": round(cg_flip_full / n, 4),
        "concept_gen_l0_clause_action_causal_flip": round(cg_flip_action / n, 4),
        "examples": cg_examples,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Archive v1.0 baseline manifest before upgrading canonical checkpoints
    v10_path = LOG_DIR / "urd06_lineage_manifest.json"
    v10_arch = LOG_DIR / "urd06_v1_0_baseline_manifest.json"
    if v10_path.exists() and not v10_arch.exists():
        shutil.copy2(v10_path, v10_arch)
    v10_data = json.loads(v10_arch.read_text(encoding="utf-8")) if v10_arch.exists() else {}

    print("=== CIE-URD-06: NEON-AR v1.1 (URD06-T6 Sparse-Tail-Safe AdamW + Complete Z_16 Grokking) ===")
    s1_tr, s1_ev = build_stage1_language_concepts()
    s2a_tr, s2a_ev, s2b_tr, s2b_ev = build_stage2_math_comp(seed=602)
    _, s3_ev_unseen = build_stage3_conversational_binding(seed=603)
    s3_tr_fullrank = build_stage3_fullrank_span_train(seed=6031)
    s4_tr, s4_ev = build_stage4_mystery_ar(max_triples=1400, seed=604)

    manifest: Dict[str, Any] = {
        "directive": "CIE-URD-06",
        "version": "NEON-AR v1.1 (with URD06-T6 Sparse-Tail-Safe AdamW)",
        "architecture": "2-layer Causal Pre-RMSNorm Transformer, D=64, H=4, FFN=128, V=128, tied LM head E.T, zero LM bias",
        "param_count": NEONARNet().param_count(),
        "v1_0_controls_preserved": {
            "stage1_CTRL_NO_ANLU": v10_data.get("stages", {}).get("stage1", {}).get("CTRL_NO_ANLU"),
            "stage3_CTRL_LOWRANK_8IDS": v10_data.get("stages", {}).get("stage3", {}).get("CTRL_LOWRANK_8IDS"),
            "stage3_v1_0_STANDARD_ADAMW_COLLAPSED": v10_data.get("stages", {}).get("stage3", {}).get("FULLRANK_SPAN"),
            "v1_0_unseen_id_cosine_collapse": {"init_mean_cos": 0.062, "chk03_standard_adamw_mean_cos": 0.9345},
        },
        "stages": {},
        "supervision_logs": {},
        "free_running_samples": {},
    }

    # chk00_ar_init
    net0 = NEONARNet(seed=202606)
    st0 = ARDevelopmentalState(net0, lr=5e-3, weight_decay=0.02, seed=202606)
    dft0 = compute_z16_dft_spectrum(net0.params["E"])
    u_geo0 = unseen_embedding_geometry(net0.params["E"])
    st0.save_checkpoint(CKPT_DIR / "chk00_ar_init", {"stage": "init", "dft": dft0, "unseen_geo": u_geo0})
    manifest["chk00"] = {"dft": dft0, "unseen_geo": u_geo0}
    print(f"[chk00_ar_init] params={net0.param_count():,} | unseen_mean_cos={u_geo0['mean_offdiag_cosine']}")

    # STAGE 1 (ANLU-R + Sparse-Tail-Safe AdamW)
    print("\n--- STAGE 1 (v1.1): ANLU-R Language, Concepts & Polysemy ---")
    led1 = ResourceLedger()
    net1 = NEONARNet(seed=202606)
    st1 = ARDevelopmentalState(net1, lr=5.5e-3, weight_decay=0.02, seed=202606)
    st1.load_checkpoint(CKPT_DIR / "chk00_ar_init")
    sup1 = train_stage_sparse_tail(
        st1, s1_tr, {"s1_eval": s1_ev}, led1,
        n_updates=350, batch_size=32, lr_start=5.5e-3, lr_end=1.5e-3,
        weight_decay=0.02, anlu_aux_weight=0.20, supervise_every=25, stage_label="stage1_v1_1_ANLU_R",
    )
    ev1_tr = eval_free_running(net1, s1_tr, ledger=led1)
    ev1_te = eval_free_running(net1, s1_ev, ledger=led1, record_n=16)
    probe1 = probe_polysemy_sense_lowo(net1)
    u_geo1 = unseen_embedding_geometry(net1.params["E"])
    led1.finish_timer()
    s1_res = {
        "train_exact": round(ev1_tr["exact_match"], 4),
        "eval_exact": round(ev1_te["exact_match"], 4),
        "eval_by_cat": ev1_te["by_cat"],
        "polysemy_probe": probe1,
        "unseen_geo": u_geo1,
        "ledger": led1.to_dict(),
    }
    st1.save_checkpoint(CKPT_DIR / "chk01_ar_lang", {"stage": "stage1_v1_1_ANLU_R", "metrics": s1_res})
    manifest["stages"]["stage1_ANLU_R"] = s1_res
    manifest["supervision_logs"]["stage1"] = sup1
    manifest["free_running_samples"]["stage1_eval"] = ev1_te["samples"]
    print(f"  [chk01_ar_lang] S1_ev={ev1_te['exact_match']*100:.1f}% | LOWO_sense={probe1['lowo_linear_sense_acc']*100:.1f}% | unseen_cos={u_geo1['mean_offdiag_cosine']} ({led1.wall_seconds:.1f}s)")

    # STAGE 2a (Elementary Z_16 Grokking: 2,800 updates, wd=0.28 so sub groks completely!)
    print("\n--- STAGE 2a (v1.1): Complete Elementary Z_16 Grokking (add, sub, max, xor) ---")
    led2a = ResourceLedger()
    net2a = NEONARNet(seed=202606)
    st2a = ARDevelopmentalState(net2a, lr=6.0e-3, weight_decay=0.28, seed=202607)
    st2a.load_checkpoint(CKPT_DIR / "chk01_ar_lang")
    sup2a = train_stage_sparse_tail(
        st2a, s2a_tr, {"s1_eval": s1_ev, "s2a_elem": s2a_ev}, led2a,
        n_updates=2800, batch_size=64, lr_start=6.5e-3, lr_end=1.2e-3,
        weight_decay=0.28, anlu_aux_weight=0.0,
        replay_datasets=[(0.12, s1_tr, 0.20)],
        supervise_every=25, stage_label="stage2a_v1_1_elem",
    )
    ev2a_s1 = eval_free_running(net2a, s1_ev, ledger=led2a)
    ev2a_el = eval_free_running(net2a, s2a_ev, ledger=led2a, record_n=12)
    dft2a = compute_z16_dft_spectrum(net2a.params["E"])
    u_geo2a = unseen_embedding_geometry(net2a.params["E"])
    led2a.finish_timer()
    s2a_res = {
        "s1_retention_exact": round(ev2a_s1["exact_match"], 4),
        "s2a_elem_heldout_exact": round(ev2a_el["exact_match"], 4),
        "s2a_by_op": ev2a_el["by_cat"],
        "z16_dft_spectrum": dft2a,
        "unseen_geo": u_geo2a,
        "ledger": led2a.to_dict(),
    }
    st2a.save_checkpoint(CKPT_DIR / "chk02a_ar_elem", {"stage": "stage2a_v1_1", "metrics": s2a_res})
    manifest["stages"]["stage2a_elem"] = s2a_res
    manifest["supervision_logs"]["stage2a"] = sup2a
    manifest["free_running_samples"]["stage2a_elem"] = ev2a_el["samples"]
    print(f"  [chk02a_ar_elem] S2a_elem={ev2a_el['exact_match']*100:.1f}% | S1={ev2a_s1['exact_match']*100:.1f}% | top3 DFT={dft2a['top3_power']*100:.1f}% k={dft2a['top3_k']} | unseen_cos={u_geo2a['mean_offdiag_cosine']} ({led2a.wall_seconds:.1f}s)")
    print(f"    S2a by op: {ev2a_el['by_cat']}")

    # STAGE 2b (2-Stage Composition reusing grokked cyclic primitives!)
    print("\n--- STAGE 2b (v1.1): 2-Stage Arithmetic Composition ---")
    led2b = ResourceLedger()
    net2b = NEONARNet(seed=202606)
    st2b = ARDevelopmentalState(net2b, lr=4.5e-3, weight_decay=0.12, seed=202617)
    st2b.load_checkpoint(CKPT_DIR / "chk02a_ar_elem")
    sup2b = train_stage_sparse_tail(
        st2b, s2b_tr, {"s1_eval": s1_ev, "s2a_elem": s2a_ev, "s2b_comp": s2b_ev}, led2b,
        n_updates=1800, batch_size=64, lr_start=5.0e-3, lr_end=1.0e-3,
        weight_decay=0.12, anlu_aux_weight=0.0,
        replay_datasets=[(0.10, s1_tr, 0.20), (0.20, s2a_tr, 0.0)],
        supervise_every=25, stage_label="stage2b_v1_1_comp",
    )
    ev2b_s1 = eval_free_running(net2b, s1_ev, ledger=led2b)
    ev2b_el = eval_free_running(net2b, s2a_ev, ledger=led2b)
    ev2b_co = eval_free_running(net2b, s2b_ev, ledger=led2b, record_n=12)
    dft2b = compute_z16_dft_spectrum(net2b.params["E"])
    u_geo2b = unseen_embedding_geometry(net2b.params["E"])
    led2b.finish_timer()
    s2b_res = {
        "s1_retention_exact": round(ev2b_s1["exact_match"], 4),
        "s2a_elem_heldout_exact": round(ev2b_el["exact_match"], 4),
        "s2a_by_op": ev2b_el["by_cat"],
        "s2b_comp_heldout_exact": round(ev2b_co["exact_match"], 4),
        "s2b_by_op": ev2b_co["by_cat"],
        "z16_dft_spectrum": dft2b,
        "unseen_geo": u_geo2b,
        "ledger": led2b.to_dict(),
    }
    st2b.save_checkpoint(CKPT_DIR / "chk02_ar_math", {"stage": "stage2b_v1_1", "metrics": s2b_res})
    manifest["stages"]["stage2b_comp"] = s2b_res
    manifest["supervision_logs"]["stage2b"] = sup2b
    manifest["free_running_samples"]["stage2b_comp"] = ev2b_co["samples"]
    print(f"  [chk02_ar_math] S2a={ev2b_el['exact_match']*100:.1f}% | S2b={ev2b_co['exact_match']*100:.1f}% | S1={ev2b_s1['exact_match']*100:.1f}% | top3 DFT={dft2b['top3_power']*100:.1f}% | unseen_cos={u_geo2b['mean_offdiag_cosine']} ({led2b.wall_seconds:.1f}s)")
    print(f"    S2b by op: {ev2b_co['by_cat']}")

    # STAGE 3 (FULLRANK_SPAN + URD06-T6 Sparse-Tail-Safe AdamW!)
    print("\n--- STAGE 3 (v1.1): Unseen-ID Binding & Concept-Grounded Generation (URD06-T6 Fix!) ---")
    led3 = ResourceLedger()
    net3 = NEONARNet(seed=202606)
    st3 = ARDevelopmentalState(net3, lr=4.2e-3, weight_decay=0.03, seed=202608)
    st3.load_checkpoint(CKPT_DIR / "chk02_ar_math")
    sup3 = train_stage_sparse_tail(
        st3, s3_tr_fullrank, {"s1_eval": s1_ev, "s2a_elem": s2a_ev, "s3_unseen": s3_ev_unseen}, led3,
        n_updates=1500, batch_size=64, lr_start=4.5e-3, lr_end=8e-4,
        weight_decay=0.03, anlu_aux_weight=0.0,
        replay_datasets=[(0.09, s1_tr, 0.20), (0.11, s2a_tr, 0.0), (0.11, s2b_tr, 0.0)],
        preserve_datasets=[s1_tr, s2a_tr],
        preserve_every=8,
        supervise_every=25, stage_label="stage3_v1_1_FULLRANK",
    )
    ev3_s1 = eval_free_running(net3, s1_ev, ledger=led3)
    ev3_s2a = eval_free_running(net3, s2a_ev, ledger=led3)
    ev3_s2b = eval_free_running(net3, s2b_ev, ledger=led3)
    ev3_un = eval_free_running(net3, s3_ev_unseen, ledger=led3, record_n=24)
    # Also compute concept_gen_action grounded action-token accuracy
    cg_idx = [i for i in range(len(s3_ev_unseen.prompts)) if s3_ev_unseen.meta[i].get("cat") == "concept_gen_action"]
    cg_act_ok = sum(
        net3.generate_free_running(s3_ev_unseen.prompts[i], 4)[1:3] == s3_ev_unseen.targets[i][1:3]
        for i in cg_idx
    )
    dft3 = compute_z16_dft_spectrum(net3.params["E"])
    u_geo3 = unseen_embedding_geometry(net3.params["E"])
    patch3 = causal_workspace_patch_distributed(net3)
    led3.finish_timer()
    s3_res = {
        "s1_retention_exact": round(ev3_s1["exact_match"], 4),
        "s2a_elem_retention_exact": round(ev3_s2a["exact_match"], 4),
        "s2b_comp_retention_exact": round(ev3_s2b["exact_match"], 4),
        "s3_unseen_ids_exact": round(ev3_un["exact_match"], 4),
        "s3_unseen_by_cat": ev3_un["by_cat"],
        "s3_unseen_concept_action_token_acc": round(cg_act_ok / max(1, len(cg_idx)), 4),
        "z16_dft_spectrum": dft3,
        "unseen_geo": u_geo3,
        "causal_workspace_patching": patch3,
        "ledger": led3.to_dict(),
    }
    st3.save_checkpoint(CKPT_DIR / "chk03_ar_conv", {"stage": "stage3_v1_1_FULLRANK", "metrics": s3_res})
    manifest["stages"]["stage3_FULLRANK_SPARSE_TAIL"] = s3_res
    manifest["supervision_logs"]["stage3"] = sup3
    manifest["free_running_samples"]["stage3_unseen_ids"] = ev3_un["samples"]
    # Also record 8 concept_gen_action samples explicitly!
    manifest["free_running_samples"]["stage3_unseen_concept_gen"] = [
        {
            "prompt": decode_tokens(s3_ev_unseen.prompts[i]),
            "expected": decode_tokens(s3_ev_unseen.targets[i]),
            "generated": decode_tokens(net3.generate_free_running(s3_ev_unseen.prompts[i], 4)),
        }
        for i in cg_idx[:8]
    ]
    print(
        f"  [chk03_ar_conv] S3_UNSEEN={ev3_un['exact_match']*100:.1f}% "
        f"| by_cat={ev3_un['by_cat']} | cg_action_tok={cg_act_ok}/{len(cg_idx)} "
        f"| unseen_cos={u_geo3['mean_offdiag_cosine']} norms={u_geo3['norms']} ({led3.wall_seconds:.1f}s)"
    )
    print(f"    Distributed Causal Patching: { {k: v for k, v in patch3.items() if k != 'examples'} }")

    # STAGE 4: Zero-mid_loss Hidden-Latent Discovery + 3-Arm Preservation
    print("\n--- STAGE 4 (v1.1): Zero-mid_loss Hidden-Latent Discovery + 3-Arm Preservation ---")
    s4_results = {}
    best_st, best_score, best_arm = None, -1.0, ""
    for arm_name, replay_cfg, pres_cfg in [
        ("CONV_ADAMW", [], []),
        ("FIXED_REPLAY", [(0.08, s1_tr, 0.20), (0.09, s2a_tr, 0.0), (0.09, s2b_tr, 0.0), (0.14, s3_tr_fullrank, 0.0)], []),
        ("ADAPTIVE_PRES", [(0.08, s1_tr, 0.20), (0.09, s2a_tr, 0.0), (0.09, s2b_tr, 0.0), (0.14, s3_tr_fullrank, 0.0)], [s1_tr, s2a_tr, s3_tr_fullrank]),
    ]:
        led4 = ResourceLedger()
        net4 = NEONARNet(seed=202606)
        st4 = ARDevelopmentalState(net4, lr=3.8e-3, weight_decay=0.06, seed=202609)
        st4.load_checkpoint(CKPT_DIR / "chk03_ar_conv")
        sup4 = train_stage_sparse_tail(
            st4, s4_tr, {"s1_eval": s1_ev, "s3_unseen": s3_ev_unseen, "s4_mystery": s4_ev}, led4,
            n_updates=1400, batch_size=64, lr_start=4.2e-3, lr_end=8e-4,
            weight_decay=0.06, anlu_aux_weight=0.0,
            replay_datasets=replay_cfg,
            preserve_datasets=pres_cfg,
            preserve_every=8,
            supervise_every=25, stage_label=f"stage4_v1_1_{arm_name}",
        )
        ev4_s1 = eval_free_running(net4, s1_ev, ledger=led4)
        ev4_s2a = eval_free_running(net4, s2a_ev, ledger=led4)
        ev4_s2b = eval_free_running(net4, s2b_ev, ledger=led4)
        ev4_s3 = eval_free_running(net4, s3_ev_unseen, ledger=led4)
        ev4_s4 = eval_free_running(net4, s4_ev, ledger=led4, record_n=16)
        dft4 = compute_z16_dft_spectrum(net4.params["E"])
        u_geo4 = unseen_embedding_geometry(net4.params["E"])
        lat4 = probe_and_patch_stage4_mystery(net4, s4_ev)
        led4.finish_timer()
        mean_ret = (ev4_s1["exact_match"] + ev4_s2a["exact_match"] + ev4_s2b["exact_match"] + ev4_s3["exact_match"]) / 4.0
        s4_results[arm_name] = {
            "s4_mystery_heldout_exact": round(ev4_s4["exact_match"], 4),
            "s1_retention_exact": round(ev4_s1["exact_match"], 4),
            "s2a_elem_retention_exact": round(ev4_s2a["exact_match"], 4),
            "s2b_comp_retention_exact": round(ev4_s2b["exact_match"], 4),
            "s3_unseen_retention_exact": round(ev4_s3["exact_match"], 4),
            "s3_unseen_by_cat": ev4_s3["by_cat"],
            "mean_prior_retention": round(mean_ret, 4),
            "z16_dft_spectrum": dft4,
            "unseen_geo": u_geo4,
            "hidden_latent_u_diagnostics": lat4,
            "ledger": led4.to_dict(),
        }
        print(
            f"  [{arm_name}] S4_mystery={ev4_s4['exact_match']*100:.1f}% "
            f"| S1={ev4_s1['exact_match']*100:.1f}% S2a={ev4_s2a['exact_match']*100:.1f}% "
            f"S2b={ev4_s2b['exact_match']*100:.1f}% S3_un={ev4_s3['exact_match']*100:.1f}% (ret={mean_ret*100:.1f}%) "
            f"| u_probe_l1={lat4['latent_u_probe_l1_pos_b']*100:.1f}% "
            f"| u_patch_l0={lat4['causal_interchange_l0_pos_b']*100:.1f}% ({led4.wall_seconds:.1f}s)"
        )
        score = 0.5 * ev4_s4["exact_match"] + 0.5 * mean_ret
        if score > best_score:
            best_score, best_st, best_arm = score, st4, arm_name
            manifest["supervision_logs"]["stage4_promoted"] = sup4
            manifest["free_running_samples"]["stage4_mystery"] = ev4_s4["samples"]

    assert best_st is not None
    best_st.save_checkpoint(CKPT_DIR / "chk04_ar_mystery", {"stage": f"stage4_v1_1_{best_arm}", "metrics": s4_results[best_arm]})
    manifest["stages"]["stage4"] = s4_results
    manifest["promoted_stage4_arm"] = best_arm
    manifest["total_wall_seconds"] = round(time.perf_counter() - t0, 2)

    out_path = LOG_DIR / "urd06_lineage_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== v1.1 COMPLETE in {manifest['total_wall_seconds']}s | Promoted S4 arm: {best_arm} ===")


if __name__ == "__main__":
    main()
