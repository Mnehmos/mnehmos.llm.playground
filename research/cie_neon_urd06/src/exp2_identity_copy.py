"""
CIE-URD-06 Checkpoint 2 — Priority 2: Native Neural Identity Preservation & Unseen-ID Copying
=============================================================================================
Controlled 3-arm comparison continuing from `chk02_ar_math` (all sharing identical pre-trained
language + math weights and `Per-Token-Step Sparse-Tail-Safe AdamW`):
  1. `COPY_ATTN_LEARNED` : Standard `NEON-AR v1.1` (`h_fin @ E.T`)
  2. `COPY_ID_TRANSPORT` : Explicit differentiable identity transport (`h_fin += g_id * (alpha_id @ E[X])`)
  3. `COPY_PTR_SHARED`   : Native Shared Generative-Copy Distribution (`p_tot = (1-g) p_gen + g p_copy`)

Zero external string manipulation — 100% native differentiable neural computation!
Evaluated 100% FREE-RUNNING on 8 STRICTLY WITHHELD IDENTIFIERS:
  - 4 original unseen IDs: `ivo, jude, kora, leo` (slots 109..112)
  - 4 brand-new withheld IDs: `mira, nate, omar, pia` (mapped into reserved slots 113..116, <R0>..<R3>!)
Across:
  (a) Single-entity concept-grounded copying: `let <u1> is a <kind> . what does <u1> do ? > <u1> <action> <EOS>`
  (b) Multi-entity contextual reference: `remember <u1> has <v1> , <u2> has <v2> . what has <q> ? > <ans> <EOS>`
  (c) Multi-entity selective copying (2 unseen entities in context!):
      `let <u1> is a <k1> , let <u2> is a <k2> . what does <q> do ? > <q> <act_q> <EOS>`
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
    TOKENS,
    TRAIN_IDS,
    UNSEEN_IDS,
    VOCAB_SIZE,
    contextual_types,
)
from neon_ar_v2 import NEONARv2Net
from transactional_ar import ARDevelopmentalState, ResourceLedger
from run_urd06_lineage import combine_grads

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

# Extra withheld identifiers mapped onto existing reserved vocab slots <R0>..<R3> (zero E resize!)
EXTRA_UNSEEN_ALIAS = {"mira": "<R0>", "nate": "<R1>", "omar": "<R2>", "pia": "<R3>"}
REV_ALIAS = {v: k for k, v in EXTRA_UNSEEN_ALIAS.items()}
ALL_8_UNSEEN = UNSEEN_IDS + ["<R0>", "<R1>", "<R2>", "<R3>"]

KINDS = [
    ("dog", "barks"),
    ("cat", "meows"),
    ("wolf", "howls"),
    ("eagle", "flies"),
    ("sparrow", "flies"),
    ("car", "drives"),
    ("boat", "floats"),
]


def pretty_decode(ids: List[int]) -> str:
    return " ".join(REV_ALIAS.get(ID2TOK[i], ID2TOK[i]) for i in ids if i != PAD_ID)


def encode_v2(pairs: List[Tuple[str, str, Dict]], name: str, max_seq: int = 26) -> ARDataset:
    N = len(pairs)
    toks = np.full((N, max_seq), PAD_ID, dtype=np.int64)
    lmask = np.zeros((N, max_seq - 1), dtype=np.float64)
    tids = np.zeros((N, max_seq), dtype=np.int64)
    prompts, targets, metas = [], [], []
    for i, (p_str, a_str, m) in enumerate(pairs):
        pw = ["<BOS>"] + p_str.strip().split() + [">"]
        aw = a_str.strip().split() + ["<EOS>"]
        fw = pw + aw
        assert len(fw) <= max_seq, f"Too long ({len(fw)}): {fw}"
        ids = [TOK2ID[w] for w in fw]
        ct = contextual_types(fw)
        toks[i, :len(ids)] = ids
        tids[i, :len(ct)] = ct
        for pos in range(len(pw) - 1, len(ids) - 1):
            lmask[i, pos] = 1.0
        prompts.append([TOK2ID[w] for w in pw])
        targets.append([TOK2ID[w] for w in aw])
        metas.append(m)
    return ARDataset(toks, lmask, tids, prompts, targets, metas, name)


def build_copy_datasets(seed: int = 2022) -> Tuple[ARDataset, ARDataset]:
    rng = np.random.Generator(np.random.PCG64(seed))
    unseen_set = set(ALL_8_UNSEEN)
    seen_pool = TRAIN_IDS + [t for t in TOKENS[51:101] if t not in unseen_set] + [t for t in TOKENS[0:16]]
    assert not (set(seen_pool) & unseen_set)

    def make_split(pool: List[str], n_single: int, n_mem: int, n_multi: int, is_train: bool) -> List[Tuple[str, str, Dict]]:
        out = []
        for i in range(n_single):
            src = TRAIN_IDS if (is_train and i < n_single // 4) else pool
            ent = str(rng.choice(src))
            k, act = KINDS[int(rng.integers(0, len(KINDS)))]
            out.append((f"let {ent} is a {k} . what does {ent} do ?", f"{ent} {act}", {"cat": "single_copy"}))
        for i in range(n_mem):
            src = TRAIN_IDS if (is_train and i < n_mem // 4) else pool
            e1, e2 = rng.choice(src, size=2, replace=False)
            v1, v2 = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            q, ans = (str(e1), str(v1)) if rng.random() < 0.5 else (str(e2), str(v2))
            out.append((f"remember {e1} has {v1} , {e2} has {v2} . what has {q} ?", ans, {"cat": "multi_mem"}))
        for i in range(n_multi):
            src = TRAIN_IDS if (is_train and i < n_multi // 4) else pool
            e1, e2 = rng.choice(src, size=2, replace=False)
            k1, a1 = KINDS[int(rng.integers(0, len(KINDS)))]
            k2, a2 = KINDS[int(rng.integers(0, len(KINDS)))]
            while k2 == k1:
                k2, a2 = KINDS[int(rng.integers(0, len(KINDS)))]
            q, act_q = (str(e1), a1) if rng.random() < 0.5 else (str(e2), a2)
            out.append((
                f"let {e1} is a {k1} , let {e2} is a {k2} . what does {q} do ?",
                f"{q} {act_q}",
                {"cat": "multi_ent_copy"},
            ))
        return out

    tr_pairs = make_split(seen_pool, n_single=600, n_mem=600, n_multi=700, is_train=True)
    te_pairs = make_split(ALL_8_UNSEEN, n_single=60, n_mem=60, n_multi=80, is_train=False)
    for p, a, _ in tr_pairs:
        assert not ((set(p.split()) | set(a.split())) & unseen_set), "LEAKAGE!"
    return encode_v2(tr_pairs, "exp2_copy_train"), encode_v2(te_pairs, "exp2_copy_unseen8")


def eval_free_v2(net: NEONARv2Net, ds: ARDataset, record_n: int = 8) -> Dict[str, Any]:
    ok_tot = 0
    cat_ok: Dict[str, int] = {}
    cat_tot: Dict[str, int] = {}
    samples = []
    for i in range(len(ds.prompts)):
        p, t = ds.prompts[i], ds.targets[i]
        g = net.generate_free_running(p, max_new_tokens=len(t) + 1)
        ok = (g == t)
        ok_tot += int(ok)
        cat = str(ds.meta[i]["cat"])
        cat_tot[cat] = cat_tot.get(cat, 0) + 1
        cat_ok[cat] = cat_ok.get(cat, 0) + int(ok)
        if len(samples) < record_n and (cat == "multi_ent_copy" or i < 4):
            samples.append({
                "cat": cat,
                "prompt": pretty_decode(p),
                "expected": pretty_decode(t),
                "generated": pretty_decode(g),
                "exact_match": ok,
            })
    return {
        "exact_match": round(ok_tot / len(ds.prompts), 4),
        "by_cat": {c: round(cat_ok[c] / cat_tot[c], 4) for c in sorted(cat_tot.keys())},
        "samples": samples,
    }


def main() -> None:
    print("=== EXP 2: Native Neural Identity Preservation & Unseen-ID Copying (8 Unseen IDs) ===")
    tr_ds, te_ds = build_copy_datasets(seed=2022)
    v1_ckpt = CKPT_DIR / "chk02_ar_math.npz"

    arms = [
        ("COPY_ATTN_LEARNED", {"use_copy_ptr": False, "use_id_transport": False}),
        ("COPY_ID_TRANSPORT", {"use_copy_ptr": False, "use_id_transport": True}),
        ("COPY_PTR_SHARED",   {"use_copy_ptr": True,  "use_id_transport": False}),
    ]
    results: Dict[str, Any] = {}

    for name, cfg in arms:
        t0 = time.perf_counter()
        net = NEONARv2Net(seed=202606, **cfg)
        net.load_v1_weights(v1_ckpt)
        st = ARDevelopmentalState(net, lr=5e-3, weight_decay=0.02, seed=202620)
        led = ResourceLedger()
        n_upd = 700
        B = 48
        for u in range(1, n_upd + 1):
            frac = (u - 1) / max(1, n_upd - 1)
            st.lr_sched["lr"] = 1.0e-3 + 0.5 * (5.5e-3 - 1.0e-3) * (1.0 + math.cos(math.pi * frac))
            idx = st.rng.integers(0, tr_ds.tokens.shape[0], size=B)
            toks = tr_ds.tokens[idx]
            max_len = int(np.max(np.nonzero(np.any(toks != PAD_ID, axis=0))[0])) + 1
            T = max(2, max_len - 1)
            X_in, Y_tgt, lmask = toks[:, :T], toks[:, 1:T + 1], tr_ds.loss_mask[idx, :T]
            _, _, g = net.loss_and_backward(X_in, Y_tgt, lmask)
            fwd, bwd = net.flops_for_seq_len(T)
            led.train_flops += B * (fwd + bwd)
            act = np.zeros(VOCAB_SIZE, dtype=bool)
            act[X_in] = True
            act[Y_tgt] = True
            act[PAD_ID] = False
            st.adamw_step(g, active_token_mask=act, ledger=led)

        ev_tr = eval_free_v2(net, ARDataset(tr_ds.tokens[:60], tr_ds.loss_mask[:60], tr_ds.type_ids[:60], tr_ds.prompts[:60], tr_ds.targets[:60], tr_ds.meta[:60], "tr_sub"), record_n=0)
        ev_un = eval_free_v2(net, te_ds, record_n=10)
        led.finish_timer()
        results[name] = {
            "param_count": net.param_count(),
            "seen_train_sub_exact": ev_tr["exact_match"],
            "unseen8_exact": ev_un["exact_match"],
            "unseen8_by_cat": ev_un["by_cat"],
            "samples": ev_un["samples"],
            "ledger": led.to_dict(),
        }
        print(
            f"  [{name:18s}] params={net.param_count():,} | seen_tr={ev_tr['exact_match']*100:.1f}% "
            f"| UNSEEN8={ev_un['exact_match']*100:.1f}% | by_cat={ev_un['by_cat']} ({led.wall_seconds:.1f}s)"
        )
        if name == "COPY_PTR_SHARED":
            for s in ev_un["samples"][:6]:
                print(f"    SAMPLE [{s['cat']}]: {s['prompt']} -> {s['generated']} (exp: {s['expected']})")

    out = LOG_DIR / "exp2_identity_copy.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
