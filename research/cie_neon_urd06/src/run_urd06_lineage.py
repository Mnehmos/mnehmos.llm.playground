"""
CIE-URD-06 — Canonical `NEON-AR v1` 4-Stage Cumulative Developmental Lineage Runner
===================================================================================
Executes the full unified persistent autoregressive neural intelligence program on
ONE canonical `NEON-AR v1` network (76,232 exact parameters, tied LM head `E.T`,
zero LM bias, zero-gradient-safe active-row embedding weight decay, training-only
ANLU-R auxiliary contextual type head):

  chk00_ar_init -> chk01_ar_lang -> chk02a_ar_elem -> chk02_ar_math -> chk03_ar_conv -> chk04_ar_mystery

Strict URD-06 Discipline:
  - 100% NATIVE FREE-RUNNING GENERATION at evaluation (zero teacher forcing, zero
    templates, zero external solvers, zero auxiliary type inputs at inference).
  - Exact causal sequence trimming to batch max non-PAD length (bit-for-bit identical
    under lower-triangular causal masking, 2.5x-3x faster wall-clock).
  - 25-update active developmental supervision throughout every stage.
  - Matched experimental controls:
      * Stage 1: ANLU-R (`anlu_aux_weight=0.20`) vs `CTRL-NO-ANLU` (`0.0`) + LOWO polysemy probe
      * Stage 2: Developmental staging (2a elementary Z_16 DFT grokking -> 2b 2-stage composition)
      * Stage 3: `FULLRANK-SPAN` (74 seen tokens, ZERO unseen IDs) vs `CTRL-LOWRANK-8IDS` (8 IDs)
                 testing Theorem `urd06_low_rank_key_blindspot` on strictly unseen `ivo, jude, kora, leo`
                 + causal workspace interchange patching (`h_patch`) on unseen identifiers
      * Stage 4: `CONV-ADAMW` vs `FIXED-REPLAY` vs `ADAPTIVE-PRES` (`PreservingAdamW`) on zero-`mid_loss`
                 `mystery a b c > ((a-b)^2 + c) % 16` + hidden-latent `u` probe & causal interchange!
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ar_curriculum import (
    ARDataset,
    EOS_ID,
    ID2TOK,
    MAX_SEQ,
    PAD_ID,
    TOK2ID,
    UNSEEN_IDS,
    build_stage1_language_concepts,
    build_stage2_math_comp,
    build_stage3_conversational_binding,
    build_stage3_fullrank_span_train,
    build_stage4_mystery_ar,
)
from neon_ar import NEONARNet
from transactional_ar import ARDevelopmentalState, ResourceLedger

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def flops_for_seq_len(net: NEONARNet, T: int) -> Tuple[int, int]:
    D, FFN = net.D, net.FFN
    per_layer_tok = 4 * (2 * D * D) + 2 * (2 * D * FFN)
    per_layer_attn = 4 * T * D
    fwd = T * (net.N_LAYERS * (per_layer_tok + per_layer_attn) + 2 * D * net.V)
    return fwd, 2 * fwd


def decode_tokens(ids: List[int]) -> str:
    return " ".join(ID2TOK[i] for i in ids if i != PAD_ID)


def eval_free_running(
    net: NEONARNet,
    ds: ARDataset,
    ledger: Optional[ResourceLedger] = None,
    max_samples: Optional[int] = None,
    record_n: int = 0,
) -> Dict[str, Any]:
    """100% NATIVE FREE-RUNNING TOKEN-BY-TOKEN GENERATION (exact match includes <EOS>)."""
    n_total = len(ds.prompts) if max_samples is None else min(len(ds.prompts), max_samples)
    exact = 0
    cat_ok: Dict[str, int] = {}
    cat_tot: Dict[str, int] = {}
    samples: List[Dict[str, Any]] = []

    for i in range(n_total):
        p = ds.prompts[i]
        t = ds.targets[i]
        gen = net.generate_free_running(p, max_new_tokens=len(t) + 1)
        if ledger is not None:
            for step_i in range(len(gen)):
                fwd, _ = flops_for_seq_len(net, len(p) + step_i)
                ledger.verif_flops += fwd
        ok = (gen == t)
        if ok:
            exact += 1
        cat = str(ds.meta[i].get("cat", ds.meta[i].get("op", "all")))
        cat_tot[cat] = cat_tot.get(cat, 0) + 1
        if ok:
            cat_ok[cat] = cat_ok.get(cat, 0) + 1
        if i < record_n:
            samples.append({
                "prompt": decode_tokens(p),
                "expected": decode_tokens(t),
                "generated": decode_tokens(gen),
                "exact_match": ok,
                "cat": cat,
            })

    by_cat = {c: round(cat_ok.get(c, 0) / max(1, cat_tot[c]), 4) for c in sorted(cat_tot.keys())}
    return {
        "exact_match": exact / max(1, n_total),
        "n_eval": n_total,
        "by_cat": by_cat,
        "samples": samples,
    }


def sample_batch_trimmed(
    ds: ARDataset, batch_size: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Samples a batch and trims trailing all-PAD columns (exact under causal masking)."""
    N = ds.tokens.shape[0]
    idx = rng.integers(0, N, size=batch_size)
    toks = ds.tokens[idx]
    non_pad = np.any(toks != PAD_ID, axis=0)
    max_len = int(np.max(np.nonzero(non_pad)[0])) + 1
    T = max(2, max_len - 1)
    return toks[:, :T], toks[:, 1:T + 1], ds.loss_mask[idx, :T], ds.type_ids[idx, :T]


def dataset_grad(
    net: NEONARNet,
    ds: ARDataset,
    batch_size: int,
    rng: np.random.Generator,
    anlu_aux_weight: float = 0.0,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[float, float, "OrderedDict[str, np.ndarray]"]:
    X_in, Y_tgt, lmask, tids = sample_batch_trimmed(ds, batch_size, rng)
    lm_loss, aux_loss, grads = net.loss_and_backward(X_in, Y_tgt, lmask, tids, anlu_aux_weight=anlu_aux_weight)
    if ledger is not None:
        fwd, bwd = flops_for_seq_len(net, X_in.shape[1])
        ledger.train_flops += batch_size * (fwd + bwd)
    return lm_loss, aux_loss, grads


def combine_grads(
    weighted: List[Tuple[float, "OrderedDict[str, np.ndarray]"]],
) -> "OrderedDict[str, np.ndarray]":
    keys = list(weighted[0][1].keys())
    out: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for k in keys:
        acc = np.zeros_like(weighted[0][1][k])
        for w, g in weighted:
            acc += w * g[k]
        out[k] = acc
    return out


def compute_z16_dft_spectrum(E: np.ndarray) -> Dict[str, Any]:
    En = E[:16] - np.mean(E[:16], axis=0, keepdims=True)
    F = np.fft.rfft(En, axis=0)
    pwr = np.sum(np.abs(F) ** 2, axis=1)
    pwr[0] = 0.0
    tot = float(np.sum(pwr)) + 1e-18
    frac = pwr / tot
    top3 = np.argsort(frac)[::-1][:3]
    return {
        "power_by_k": {str(k): round(float(frac[k]), 4) for k in range(1, 9)},
        "top3_k": [int(k) for k in top3],
        "top3_power": round(float(np.sum(frac[top3])), 4),
    }


def probe_polysemy_sense_lowo(net: NEONARNet) -> Dict[str, Any]:
    poly_items = [
        ("bank", 0, "in river context bank means"),
        ("bank", 0, "river bank means"),
        ("bank", 0, "what means bank in river context ?"),
        ("bank", 1, "in money context bank means"),
        ("bank", 1, "money bank means"),
        ("bank", 1, "what means bank in money context ?"),
        ("bat",  0, "in night context bat means"),
        ("bat",  0, "night bat means"),
        ("bat",  0, "what means bat in night context ?"),
        ("bat",  1, "in sport context bat means"),
        ("bat",  1, "sport bat means"),
        ("bat",  1, "what means bat in sport context ?"),
        ("light", 0, "in dark context light means"),
        ("light", 0, "dark light means"),
        ("light", 0, "what means light in dark context ?"),
        ("light", 1, "in weight context light means"),
        ("light", 1, "weight light means"),
        ("light", 1, "what means light in weight context ?"),
        ("bark", 0, "in dog context bark means"),
        ("bark", 0, "dog bark means"),
        ("bark", 0, "what means bark in dog context ?"),
        ("bark", 1, "in tree context bark means"),
        ("bark", 1, "tree bark means"),
        ("bark", 1, "what means bark in tree context ?"),
    ]
    feats, labels, words = [], [], []
    for w, lab, pstr in poly_items:
        pwords = ["<BOS>"] + pstr.split() + [">"]
        pos = pwords.index(w)
        X = np.array([[TOK2ID[t] for t in pwords]], dtype=np.int64)
        _, _, cache = net.forward(X)
        feats.append(cache["layer_caches"][1]["h_out"][0, pos, :])
        labels.append(lab)
        words.append(w)

    H = np.stack(feats, axis=0)
    y = np.array(labels, dtype=np.float64) * 2.0 - 1.0
    ok_lowo = 0
    for held in ("bank", "bat", "light", "bark"):
        tr_m = np.array([w != held for w in words])
        te_m = ~tr_m
        Xtr = np.hstack([H[tr_m], np.ones((np.sum(tr_m), 1))])
        Xte = np.hstack([H[te_m], np.ones((np.sum(te_m), 1))])
        w_sol = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ y[tr_m])
        pred = np.sign(Xte @ w_sol)
        ok_lowo += int(np.sum(pred == y[te_m]))

    cos_seps = []
    for w in ("bank", "bat", "light", "bark"):
        m0 = np.mean(H[(np.array(words) == w) & (np.array(labels) == 0)], axis=0)
        m1 = np.mean(H[(np.array(words) == w) & (np.array(labels) == 1)], axis=0)
        cos = float(np.dot(m0, m1) / (np.linalg.norm(m0) * np.linalg.norm(m1) + 1e-12))
        cos_seps.append(1.0 - cos)

    return {
        "lowo_linear_sense_acc": round(ok_lowo / len(poly_items), 4),
        "mean_sense_cosine_distance": round(float(np.mean(cos_seps)), 4),
    }


def causal_patch_stage3_unseen(net: NEONARNet, seed: int = 903) -> Dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    # 1. Conversational Memory Causal Patch (unseen IDs ivo..leo)
    mem_trials = 60
    mem_base_ok, mem_flip_ok = 0, 0
    for _ in range(mem_trials):
        i1, i2 = rng.choice(UNSEEN_IDS, size=2, replace=False)
        v1 = int(rng.integers(0, 16))
        v1_cf = (v1 + int(rng.integers(1, 16))) % 16
        v2 = int(rng.integers(0, 16))
        p_orig = [TOK2ID[w] for w in ["<BOS>", "remember", str(i1), "has", str(v1), ",", str(i2), "has", str(v2), ".", "what", "has", str(i1), "?", ">"]]
        p_cf   = [TOK2ID[w] for w in ["<BOS>", "remember", str(i1), "has", str(v1_cf), ",", str(i2), "has", str(v2), ".", "what", "has", str(i1), "?", ">"]]
        if net.generate_free_running(p_orig, max_new_tokens=3) == [TOK2ID[str(v1)], EOS_ID]:
            mem_base_ok += 1
        _, _, c_cf = net.forward(np.array([p_cf], dtype=np.int64))
        patch_vec = c_cf["layer_caches"][0]["h_out"][0, 4, :].copy()
        if net.generate_free_running(p_orig, max_new_tokens=3, h_patch=(0, 4, patch_vec)) == [TOK2ID[str(v1_cf)], EOS_ID]:
            mem_flip_ok += 1

    # 2. Concept-Grounded Multi-Token Generation Causal Patch (unseen IDs ivo..leo)
    kinds = [("dog", "barks"), ("cat", "meows"), ("wolf", "howls"), ("eagle", "flies"), ("car", "drives"), ("boat", "floats")]
    cg_trials = 60
    cg_base_ok, cg_flip_ok = 0, 0
    cg_examples = []
    for t_idx in range(cg_trials):
        ent = str(rng.choice(UNSEEN_IDS))
        k1_i = int(rng.integers(0, len(kinds)))
        k2_i = (k1_i + int(rng.integers(1, len(kinds)))) % len(kinds)
        k1, a1 = kinds[k1_i]
        k2, a2 = kinds[k2_i]
        p_orig = [TOK2ID[w] for w in ["<BOS>", "let", ent, "is", "a", k1, ".", "what", "does", ent, "do", "?", ">"]]
        p_cf   = [TOK2ID[w] for w in ["<BOS>", "let", ent, "is", "a", k2, ".", "what", "does", ent, "do", "?", ">"]]
        gen_orig = net.generate_free_running(p_orig, max_new_tokens=4)
        if gen_orig == [TOK2ID[ent], TOK2ID[a1], EOS_ID]:
            cg_base_ok += 1
        _, _, c_cf = net.forward(np.array([p_cf], dtype=np.int64))
        patch_vec = c_cf["layer_caches"][0]["h_out"][0, 5, :].copy()
        gen_patch = net.generate_free_running(p_orig, max_new_tokens=4, h_patch=(0, 5, patch_vec))
        if gen_patch == [TOK2ID[ent], TOK2ID[a2], EOS_ID]:
            cg_flip_ok += 1
        if t_idx < 6:
            cg_examples.append({
                "orig_prompt": decode_tokens(p_orig),
                "orig_gen": decode_tokens(gen_orig),
                "patched_concept": f"{k1} -> {k2}",
                "patched_gen": decode_tokens(gen_patch),
                "expected_cf": f"{ent} {a2} <EOS>",
            })

    return {
        "mem_base_acc": round(mem_base_ok / mem_trials, 4),
        "mem_causal_flip_rate": round(mem_flip_ok / mem_trials, 4),
        "concept_gen_base_acc": round(cg_base_ok / cg_trials, 4),
        "concept_gen_causal_flip_rate": round(cg_flip_ok / cg_trials, 4),
        "concept_patch_examples": cg_examples,
    }


def probe_and_patch_stage4_mystery(net: NEONARNet, te_ds: ARDataset, seed: int = 904) -> Dict[str, Any]:
    res_map = {0: 0, 1: 1, 4: 2, 9: 3}
    H_l0, H_l1, Y_u = [], [], []
    for i in range(len(te_ds.prompts)):
        X = np.array([te_ds.prompts[i]], dtype=np.int64)
        _, _, cache = net.forward(X)
        H_l0.append(cache["layer_caches"][0]["h_out"][0, 3, :])
        H_l1.append(cache["layer_caches"][1]["h_out"][0, 3, :])
        Y_u.append(res_map[int(te_ds.meta[i]["latent_u"])])
    H_l0 = np.stack(H_l0, axis=0)
    H_l1 = np.stack(H_l1, axis=0)
    Y_u = np.array(Y_u, dtype=np.int64)

    def fit_eval_probe(H: np.ndarray) -> float:
        n = H.shape[0]
        split = n // 2
        Xtr = np.hstack([H[:split], np.ones((split, 1))])
        Xte = np.hstack([H[split:], np.ones((n - split, 1))])
        Yoh = np.eye(4)[Y_u[:split]]
        W = np.linalg.solve(Xtr.T @ Xtr + 1e-2 * np.eye(Xtr.shape[1]), Xtr.T @ Yoh)
        return float(np.mean(np.argmax(Xte @ W, axis=1) == Y_u[split:]))

    probe_l0 = fit_eval_probe(H_l0)
    probe_l1 = fit_eval_probe(H_l1)

    rng = np.random.Generator(np.random.PCG64(seed))
    n_trials = 80
    flip_l0, flip_l1, base_ok = 0, 0, 0
    for _ in range(n_trials):
        a, b, c = int(rng.integers(0, 16)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
        u = ((a - b) * (a - b)) % 16
        while True:
            a2, b2 = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            u2 = ((a2 - b2) * (a2 - b2)) % 16
            if u2 != u:
                break
        ans, ans_cf = (u + c) % 16, (u2 + c) % 16
        p_orig = [TOK2ID[w] for w in ["<BOS>", "mystery", str(a), str(b), str(c), ">"]]
        p_cf   = [TOK2ID[w] for w in ["<BOS>", "mystery", str(a2), str(b2), str(c), ">"]]
        if net.generate_free_running(p_orig, max_new_tokens=3) == [TOK2ID[str(ans)], EOS_ID]:
            base_ok += 1
        _, _, c_cf = net.forward(np.array([p_cf], dtype=np.int64))
        v0 = c_cf["layer_caches"][0]["h_out"][0, 3, :].copy()
        v1 = c_cf["layer_caches"][1]["h_out"][0, 3, :].copy()
        if net.generate_free_running(p_orig, max_new_tokens=3, h_patch=(0, 3, v0)) == [TOK2ID[str(ans_cf)], EOS_ID]:
            flip_l0 += 1
        if net.generate_free_running(p_orig, max_new_tokens=3, h_patch=(1, 3, v1)) == [TOK2ID[str(ans_cf)], EOS_ID]:
            flip_l1 += 1

    return {
        "latent_u_probe_l0_pos_b": round(probe_l0, 4),
        "latent_u_probe_l1_pos_b": round(probe_l1, 4),
        "mystery_base_acc": round(base_ok / n_trials, 4),
        "causal_interchange_l0_pos_b": round(flip_l0 / n_trials, 4),
        "causal_interchange_l1_pos_b": round(flip_l1 / n_trials, 4),
    }


def train_stage_supervised(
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
    preserve_every: int = 6,
    safety_margin: float = 0.0,
    supervise_every: int = 25,
    stage_label: str = "stage",
) -> List[Dict[str, Any]]:
    """
    `replay_datasets` entries are `(weight, dataset, replay_anlu_aux_weight)` so Stage 1
    replay preserves ANLU-R sense geometry without conflicting with Stage 3 dummy keys!
    """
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

        lm_loss, aux_loss, g_prim = dataset_grad(
            state.net, primary_ds, batch_size, state.rng, anlu_aux_weight=anlu_aux_weight, ledger=ledger
        )
        weighted_grads = [(w_primary, g_prim)]
        for rw, rds, raux in replay_datasets:
            rb = max(16, int(batch_size * 0.5))
            _, _, rg = dataset_grad(state.net, rds, rb, state.rng, anlu_aux_weight=raux, ledger=ledger)
            weighted_grads.append((rw, rg))
        g_tot = combine_grads(weighted_grads)

        if preserve_datasets and ((u - 1) % preserve_every == 0):
            inc_grads_cache = []
            for pds in preserve_datasets:
                _, _, pg = dataset_grad(state.net, pds, 32, state.rng, anlu_aux_weight=0.0, ledger=ledger)
                inc_grads_cache.append(pg)

        step_tel = state.adamw_step(
            g_tot,
            incumbent_grads=inc_grads_cache if preserve_datasets else None,
            safety_margin=safety_margin,
            active_embed_wd=True,
            ledger=ledger,
        )

        if u % supervise_every == 0 or u == n_updates:
            rec: Dict[str, Any] = {
                "stage": stage_label,
                "update": u,
                "lr": round(lr_now, 6),
                "lm_loss": round(lm_loss, 5),
                "aux_loss": round(aux_loss, 5),
                "disp_norm": round(step_tel["disp_norm"], 5),
                "proj_dist": round(step_tel["proj_distortion"], 5),
            }
            for ename, eds in eval_suite.items():
                ev = eval_free_running(state.net, eds, ledger=ledger, max_samples=40)
                rec[f"acc_{ename}"] = round(ev["exact_match"], 4)
            sup_log.append(rec)

    return sup_log


def main() -> None:
    t_global = time.perf_counter()
    print("=== CIE-URD-06: NEON-AR v1 Unified Persistent Autoregressive Lineage ===")

    s1_tr, s1_ev = build_stage1_language_concepts()
    s2a_tr, s2a_ev, s2b_tr, s2b_ev = build_stage2_math_comp(seed=602)
    s3_tr_lowrank, s3_ev_unseen = build_stage3_conversational_binding(seed=603)
    s3_tr_fullrank = build_stage3_fullrank_span_train(seed=6031)
    s4_tr, s4_ev = build_stage4_mystery_ar(max_triples=1400, seed=604)

    print(
        f"Datasets: S1({len(s1_tr.prompts)}/{len(s1_ev.prompts)}), "
        f"S2a-elem({len(s2a_tr.prompts)}/{len(s2a_ev.prompts)}), "
        f"S2b-comp({len(s2b_tr.prompts)}/{len(s2b_ev.prompts)}), "
        f"S3-LR({len(s3_tr_lowrank.prompts)}) / S3-FR({len(s3_tr_fullrank.prompts)}) / S3-UNSEEN({len(s3_ev_unseen.prompts)}), "
        f"S4({len(s4_tr.prompts)}/{len(s4_ev.prompts)})"
    )

    manifest: Dict[str, Any] = {
        "directive": "CIE-URD-06",
        "architecture": "NEON-AR v1 (2-layer Causal Pre-RMSNorm Transformer, D=64, H=4, FFN=128, V=128, tied LM head E.T)",
        "param_count": NEONARNet().param_count(),
        "developmental_supervision_note": (
            "Initial single-stage Stage 2 attempt mixing elementary Z_16 ops + 2-stage compositions "
            "simultaneously at wd=0.10 reached only 41.2% held-out (add=31.4%, sub=5.9%, top3 DFT=58.0%). "
            "Active supervision aborted and staged Stage 2a (elementary ops, wd=0.25 -> cyclic DFT grokking) "
            "followed by Stage 2b (2-stage compositions reusing crystallized cyclic geometry)."
        ),
        "stages": {},
        "supervision_logs": {},
        "free_running_samples": {},
    }

    # -------------------------------------------------------------------------
    # CHECKPOINT 0: chk00_ar_init
    # -------------------------------------------------------------------------
    net0 = NEONARNet(seed=202606)
    st0 = ARDevelopmentalState(net0, lr=5e-3, weight_decay=0.02, seed=202606)
    dft0 = compute_z16_dft_spectrum(net0.params["E"])
    st0.save_checkpoint(CKPT_DIR / "chk00_ar_init", {"stage": "init", "dft": dft0})
    manifest["chk00_dft"] = dft0
    print(f"[chk00_ar_init] params={net0.param_count():,} | E[0..15] init top3 DFT={dft0['top3_power']:.3f}")

    # -------------------------------------------------------------------------
    # STAGE 1: ANLU LEXICAL, CONCEPTS, SYNONYMY/ANTONYMY & CONTEXTUAL POLYSEMY
    # -------------------------------------------------------------------------
    print("\n--- STAGE 1: ANLU Language, Concepts & Polysemy (ANLU-R vs CTRL-NO-ANLU) ---")
    s1_results = {}
    for arm_name, aux_w in [("ANLU_R", 0.20), ("CTRL_NO_ANLU", 0.0)]:
        led = ResourceLedger()
        net = NEONARNet(seed=202606)
        st = ARDevelopmentalState(net, lr=5e-3, weight_decay=0.02, seed=202606)
        st.load_checkpoint(CKPT_DIR / "chk00_ar_init")
        sup = train_stage_supervised(
            st, s1_tr, {"s1_eval": s1_ev}, led,
            n_updates=350, batch_size=32, lr_start=5.5e-3, lr_end=1.5e-3,
            weight_decay=0.02, anlu_aux_weight=aux_w, supervise_every=25,
            stage_label=f"stage1_{arm_name}",
        )
        ev_tr = eval_free_running(net, s1_tr, ledger=led)
        ev_te = eval_free_running(net, s1_ev, ledger=led, record_n=16)
        probe = probe_polysemy_sense_lowo(net)
        led.finish_timer()
        s1_results[arm_name] = {
            "train_exact": round(ev_tr["exact_match"], 4),
            "eval_exact": round(ev_te["exact_match"], 4),
            "eval_by_cat": ev_te["by_cat"],
            "polysemy_probe": probe,
            "ledger": led.to_dict(),
        }
        print(
            f"  [{arm_name}] S1_tr={ev_tr['exact_match']*100:.1f}% | S1_ev={ev_te['exact_match']*100:.1f}% "
            f"| unseen_trans={ev_te['by_cat'].get('unseen_trans', 0)*100:.1f}% "
            f"| poly={ev_te['by_cat'].get('poly', 0)*100:.1f}% "
            f"| LOWO_sense_probe={probe['lowo_linear_sense_acc']*100:.1f}% "
            f"| sense_cos_dist={probe['mean_sense_cosine_distance']:.3f} ({led.wall_seconds:.1f}s)"
        )
        if arm_name == "ANLU_R":
            st.save_checkpoint(CKPT_DIR / "chk01_ar_lang", {"stage": "stage1_ANLU_R", "metrics": s1_results[arm_name]})
            manifest["supervision_logs"]["stage1_ANLU_R"] = sup
            manifest["free_running_samples"]["stage1_eval"] = ev_te["samples"]
    manifest["stages"]["stage1"] = s1_results

    # -------------------------------------------------------------------------
    # STAGE 2a: ELEMENTARY ARITHMETIC GROKKING (add, sub, max, xor + Z_16 DFT!)
    # -------------------------------------------------------------------------
    print("\n--- STAGE 2a: Elementary Z_16 Arithmetic Grokking (Continuing chk01_ar_lang) ---")
    led2a = ResourceLedger()
    net2a = NEONARNet(seed=202606)
    st2a = ARDevelopmentalState(net2a, lr=5.5e-3, weight_decay=0.25, seed=202607)
    st2a.load_checkpoint(CKPT_DIR / "chk01_ar_lang")
    sup2a = train_stage_supervised(
        st2a, s2a_tr, {"s1_eval": s1_ev, "s2a_elem": s2a_ev}, led2a,
        n_updates=1800, batch_size=64, lr_start=6.0e-3, lr_end=1.2e-3,
        weight_decay=0.25, anlu_aux_weight=0.05,
        replay_datasets=[(0.15, s1_tr, 0.20)],
        supervise_every=25, stage_label="stage2a_elem_grok",
    )
    ev2a_s1 = eval_free_running(net2a, s1_ev, ledger=led2a)
    ev2a_el = eval_free_running(net2a, s2a_ev, ledger=led2a, record_n=12)
    dft2a = compute_z16_dft_spectrum(net2a.params["E"])
    led2a.finish_timer()
    s2a_res = {
        "s1_retention_exact": round(ev2a_s1["exact_match"], 4),
        "s2a_elem_heldout_exact": round(ev2a_el["exact_match"], 4),
        "s2a_by_op": ev2a_el["by_cat"],
        "z16_dft_spectrum": dft2a,
        "ledger": led2a.to_dict(),
    }
    st2a.save_checkpoint(CKPT_DIR / "chk02a_ar_elem", {"stage": "stage2a_elem", "metrics": s2a_res})
    manifest["stages"]["stage2a_elem"] = s2a_res
    manifest["supervision_logs"]["stage2a_elem"] = sup2a
    print(
        f"  [chk02a_ar_elem] S2a_elem={ev2a_el['exact_match']*100:.1f}% | S1_ret={ev2a_s1['exact_match']*100:.1f}% "
        f"| E[0..15] top3 DFT={dft2a['top3_power']*100:.1f}% on k={dft2a['top3_k']} ({led2a.wall_seconds:.1f}s)"
    )
    print(f"    S2a by op: {ev2a_el['by_cat']}")

    # -------------------------------------------------------------------------
    # STAGE 2b: 2-STAGE ARITHMETIC COMPOSITION (Reusing Grokked Cyclic Geometry!)
    # -------------------------------------------------------------------------
    print("\n--- STAGE 2b: 2-Stage Arithmetic Composition (Continuing chk02a_ar_elem) ---")
    led2b = ResourceLedger()
    net2b = NEONARNet(seed=202606)
    st2b = ARDevelopmentalState(net2b, lr=4.5e-3, weight_decay=0.10, seed=202617)
    st2b.load_checkpoint(CKPT_DIR / "chk02a_ar_elem")
    sup2b = train_stage_supervised(
        st2b, s2b_tr, {"s1_eval": s1_ev, "s2a_elem": s2a_ev, "s2b_comp": s2b_ev}, led2b,
        n_updates=1400, batch_size=64, lr_start=4.8e-3, lr_end=1.0e-3,
        weight_decay=0.10, anlu_aux_weight=0.05,
        replay_datasets=[(0.12, s1_tr, 0.20), (0.22, s2a_tr, 0.05)],
        supervise_every=25, stage_label="stage2b_comp",
    )
    ev2b_s1 = eval_free_running(net2b, s1_ev, ledger=led2b)
    ev2b_el = eval_free_running(net2b, s2a_ev, ledger=led2b)
    ev2b_co = eval_free_running(net2b, s2b_ev, ledger=led2b, record_n=12)
    dft2b = compute_z16_dft_spectrum(net2b.params["E"])
    led2b.finish_timer()
    s2b_res = {
        "s1_retention_exact": round(ev2b_s1["exact_match"], 4),
        "s2a_elem_heldout_exact": round(ev2b_el["exact_match"], 4),
        "s2a_by_op": ev2b_el["by_cat"],
        "s2b_comp_heldout_exact": round(ev2b_co["exact_match"], 4),
        "s2b_by_op": ev2b_co["by_cat"],
        "z16_dft_spectrum": dft2b,
        "ledger": led2b.to_dict(),
    }
    st2b.save_checkpoint(CKPT_DIR / "chk02_ar_math", {"stage": "stage2b_math_comp", "metrics": s2b_res})
    manifest["stages"]["stage2b_comp"] = s2b_res
    manifest["supervision_logs"]["stage2b_comp"] = sup2b
    manifest["free_running_samples"]["stage2a_elem"] = ev2a_el["samples"]
    manifest["free_running_samples"]["stage2b_comp"] = ev2b_co["samples"]
    print(
        f"  [chk02_ar_math] S2a_elem={ev2b_el['exact_match']*100:.1f}% | S2b_comp={ev2b_co['exact_match']*100:.1f}% "
        f"| S1_ret={ev2b_s1['exact_match']*100:.1f}% | E[0..15] top3 DFT={dft2b['top3_power']*100:.1f}% on k={dft2b['top3_k']} ({led2b.wall_seconds:.1f}s)"
    )
    print(f"    S2b by op: {ev2b_co['by_cat']}")

    # -------------------------------------------------------------------------
    # STAGE 3: UNSEEN-ID CONVERSATIONAL BINDING & CONCEPT-GROUNDED GENERATION
    #          Matched Ablation: CTRL_LOWRANK_8IDS vs FULLRANK_SPAN (Theorem URD06-T5)
    # -------------------------------------------------------------------------
    print("\n--- STAGE 3: Unseen-ID Conversational Binding & Concept-Grounded Generation ---")
    s3_results = {}
    for arm_name, train_ds, n_upd in [
        ("CTRL_LOWRANK_8IDS", s3_tr_lowrank, 800),
        ("FULLRANK_SPAN", s3_tr_fullrank, 1200),
    ]:
        led3 = ResourceLedger()
        net3 = NEONARNet(seed=202606)
        st3 = ARDevelopmentalState(net3, lr=4.0e-3, weight_decay=0.03, seed=202608)
        st3.load_checkpoint(CKPT_DIR / "chk02_ar_math")
        sup3 = train_stage_supervised(
            st3, train_ds, {"s1_eval": s1_ev, "s2a_elem": s2a_ev, "s3_unseen": s3_ev_unseen}, led3,
            n_updates=n_upd, batch_size=64, lr_start=4.2e-3, lr_end=8e-4,
            weight_decay=0.03, anlu_aux_weight=0.0,
            replay_datasets=[(0.10, s1_tr, 0.20), (0.12, s2a_tr, 0.0), (0.12, s2b_tr, 0.0)],
            preserve_datasets=[s1_tr, s2a_tr] if arm_name == "FULLRANK_SPAN" else None,
            preserve_every=8,
            supervise_every=25, stage_label=f"stage3_{arm_name}",
        )
        ev3_s1 = eval_free_running(net3, s1_ev, ledger=led3)
        ev3_s2a = eval_free_running(net3, s2a_ev, ledger=led3)
        ev3_s2b = eval_free_running(net3, s2b_ev, ledger=led3)
        ev3_unseen = eval_free_running(net3, s3_ev_unseen, ledger=led3, record_n=20)
        dft3 = compute_z16_dft_spectrum(net3.params["E"])
        patch3 = causal_patch_stage3_unseen(net3) if arm_name == "FULLRANK_SPAN" else None
        led3.finish_timer()
        s3_results[arm_name] = {
            "s1_retention_exact": round(ev3_s1["exact_match"], 4),
            "s2a_elem_retention_exact": round(ev3_s2a["exact_match"], 4),
            "s2b_comp_retention_exact": round(ev3_s2b["exact_match"], 4),
            "s3_unseen_ids_exact": round(ev3_unseen["exact_match"], 4),
            "s3_unseen_by_cat": ev3_unseen["by_cat"],
            "z16_dft_spectrum": dft3,
            "causal_workspace_patching": patch3,
            "ledger": led3.to_dict(),
        }
        print(
            f"  [{arm_name}] S3_UNSEEN(ivo..leo)={ev3_unseen['exact_match']*100:.1f}% "
            f"| S1={ev3_s1['exact_match']*100:.1f}% S2a={ev3_s2a['exact_match']*100:.1f}% S2b={ev3_s2b['exact_match']*100:.1f}% "
            f"| by_cat={ev3_unseen['by_cat']} ({led3.wall_seconds:.1f}s)"
        )
        if arm_name == "FULLRANK_SPAN":
            print(f"    Causal Workspace Patching (unseen IDs): { {k: v for k, v in patch3.items() if k != 'concept_patch_examples'} }")
            st3.save_checkpoint(CKPT_DIR / "chk03_ar_conv", {"stage": "stage3_FULLRANK_SPAN", "metrics": s3_results[arm_name]})
            manifest["supervision_logs"]["stage3_FULLRANK_SPAN"] = sup3
            manifest["free_running_samples"]["stage3_unseen_ids"] = ev3_unseen["samples"]
    manifest["stages"]["stage3"] = s3_results

    # -------------------------------------------------------------------------
    # STAGE 4: ZERO-`mid_loss` UNFAMILIAR HIDDEN-LATENT DISCOVERY (`mystery`)
    #          3-Arm Preservation Comparison: CONV_ADAMW vs FIXED_REPLAY vs ADAPTIVE_PRES
    # -------------------------------------------------------------------------
    print("\n--- STAGE 4: Zero-mid_loss Hidden-Latent Discovery + 3-Arm Preservation ---")
    s4_results = {}
    best_arm_state = None
    best_arm_score = -1.0
    best_arm_name = ""

    for arm_name, replay_cfg, pres_cfg in [
        ("CONV_ADAMW", [], []),
        ("FIXED_REPLAY", [(0.08, s1_tr, 0.20), (0.10, s2a_tr, 0.0), (0.10, s2b_tr, 0.0), (0.14, s3_tr_fullrank, 0.0)], []),
        ("ADAPTIVE_PRES", [(0.08, s1_tr, 0.20), (0.10, s2a_tr, 0.0), (0.10, s2b_tr, 0.0), (0.14, s3_tr_fullrank, 0.0)], [s1_tr, s2a_tr, s3_tr_fullrank]),
    ]:
        led4 = ResourceLedger()
        net4 = NEONARNet(seed=202606)
        st4 = ARDevelopmentalState(net4, lr=3.5e-3, weight_decay=0.06, seed=202609)
        st4.load_checkpoint(CKPT_DIR / "chk03_ar_conv")
        sup4 = train_stage_supervised(
            st4, s4_tr, {"s1_eval": s1_ev, "s3_unseen": s3_ev_unseen, "s4_mystery": s4_ev}, led4,
            n_updates=1200, batch_size=64, lr_start=4.0e-3, lr_end=8e-4,
            weight_decay=0.06, anlu_aux_weight=0.0,
            replay_datasets=replay_cfg,
            preserve_datasets=pres_cfg,
            preserve_every=8,
            supervise_every=25, stage_label=f"stage4_{arm_name}",
        )
        ev4_s1 = eval_free_running(net4, s1_ev, ledger=led4)
        ev4_s2a = eval_free_running(net4, s2a_ev, ledger=led4)
        ev4_s2b = eval_free_running(net4, s2b_ev, ledger=led4)
        ev4_s3 = eval_free_running(net4, s3_ev_unseen, ledger=led4)
        ev4_s4 = eval_free_running(net4, s4_ev, ledger=led4, record_n=16)
        dft4 = compute_z16_dft_spectrum(net4.params["E"])
        latent_diag = probe_and_patch_stage4_mystery(net4, s4_ev)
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
            "hidden_latent_u_diagnostics": latent_diag,
            "ledger": led4.to_dict(),
        }
        print(
            f"  [{arm_name}] S4_mystery={ev4_s4['exact_match']*100:.1f}% "
            f"| S1={ev4_s1['exact_match']*100:.1f}% S2a={ev4_s2a['exact_match']*100:.1f}% S2b={ev4_s2b['exact_match']*100:.1f}% "
            f"S3_unseen={ev4_s3['exact_match']*100:.1f}% (mean_ret={mean_ret*100:.1f}%) "
            f"| u_probe_l1={latent_diag['latent_u_probe_l1_pos_b']*100:.1f}% "
            f"| u_patch_l0/l1={latent_diag['causal_interchange_l0_pos_b']*100:.1f}%/{latent_diag['causal_interchange_l1_pos_b']*100:.1f}% "
            f"({led4.wall_seconds:.1f}s)"
        )
        joint_score = 0.5 * ev4_s4["exact_match"] + 0.5 * mean_ret
        if joint_score > best_arm_score:
            best_arm_score = joint_score
            best_arm_state = st4
            best_arm_name = arm_name
            manifest["supervision_logs"]["stage4_promoted"] = sup4
            manifest["free_running_samples"]["stage4_mystery"] = ev4_s4["samples"]

    assert best_arm_state is not None
    best_arm_state.save_checkpoint(
        CKPT_DIR / "chk04_ar_mystery",
        {"stage": f"stage4_{best_arm_name}", "metrics": s4_results[best_arm_name]},
    )
    manifest["stages"]["stage4"] = s4_results
    manifest["promoted_stage4_arm"] = best_arm_name
    manifest["total_wall_seconds"] = round(time.perf_counter() - t_global, 2)

    out_path = LOG_DIR / "urd06_lineage_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== COMPLETE in {manifest['total_wall_seconds']}s | Promoted S4 arm: {best_arm_name} ===")
    print(f"Manifest saved: {out_path}")


if __name__ == "__main__":
    main()
