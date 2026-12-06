"""
CIE-URD-06 Checkpoint 3 — EXP 4: Multi-Entity Unseen-Identifier Induction Ablation (24 Unseen IDs)
==================================================================================================
Directly addresses the critical review on Checkpoint 2:
  "Selecting the correct identity among multiple entities remains considerably harder, at 60%
   accuracy... the failed identity-bias intervention does not prove that a dedicated induction
   head is the only possible solution."

Fairly compares THREE zero-perturbation architectural hypotheses continuing directly from canonical
`chk08_v2_preserved` (expanded in-place from V=128 -> V=256) with `Per-Token-Step Sparse-Tail-Safe AdamW`:
  1. `IND_ARM_A_BASE`                : Unmodified `chk08` architecture (+0 induction params, 94,283 total at V=256)
  2. `IND_ARM_B_BILINEAR_INDUCTION`  : Dedicated zero-init learned-offset 4-tap bilinear induction head (+6,149 params)
  3. `IND_ARM_C_EXTRA_BLOCK_LEARNED` : General zero-init extra Transformer block, ZERO explicit E·E bias (+24,960 params)

Evaluated 100% FREE-RUNNING on 24 BRAND-NEW STRICTLY WITHHELD UNSEEN IDENTIFIERS (`aria .. zara`) across:
  - 2-entity memory recall (`remember aria has 7 , finn has 3 . what has aria ? > 7 <EOS>`)
  - 3-entity memory recall (`remember aria has 7 , finn has 3 , luna has 11 . what has finn ? > 3 <EOS>`)
  - 2-entity selective unseen copying (`let aria is a shark , let finn is a eagle . what does aria do ? > aria swims <EOS>`)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "portable"))

from ar_curriculum import ARDataset, EOS_ID, PAD_ID
from neon_ar_v21 import NEONARv21Net
from sparse_tail_adamw import qualify_embedding_geometry
from transactional_ar import ARDevelopmentalState, ResourceLedger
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

KINDS = [
    ("dog", "barks"), ("cat", "meows"), ("wolf", "howls"),
    ("eagle", "flies"), ("shark", "swims"), ("oak", "grows"),
    ("car", "drives"), ("boat", "floats"),
]


def build_exp4_datasets(seed: int = 4041) -> Tuple[ARDataset, ARDataset]:
    rng = np.random.Generator(np.random.PCG64(seed))
    unseen_set = set(ALL_UNSEEN_32)
    train_pool = list(ALL_TRAIN_IDS_32) + ["dog", "cat", "wolf", "eagle", "shark", "salmon", "oak", "car", "boat", "river", "tree", "money", "sport"]
    assert not (set(train_pool) & unseen_set)

    def make_split(pool: List[str], n2m: int, n3m: int, n2c: int) -> List[Tuple[str, str, Dict]]:
        out = []
        # 1. 2-entity memory recall
        for _ in range(n2m):
            e1, e2 = rng.choice(pool, size=2, replace=False)
            v1, v2 = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            while v2 == v1:
                v2 = int(rng.integers(0, 16))
            q, ans = (str(e1), str(v1)) if rng.random() < 0.5 else (str(e2), str(v2))
            out.append((f"remember {e1} has {v1} , {e2} has {v2} . what has {q} ?", ans, {"cat": "mem_2ent"}))
        # 2. 3-entity memory recall
        for _ in range(n3m):
            e1, e2, e3 = rng.choice(pool, size=3, replace=False)
            vs = rng.choice(16, size=3, replace=False)
            pick = int(rng.integers(0, 3))
            q = str([e1, e2, e3][pick])
            ans = str(int(vs[pick]))
            out.append((
                f"remember {e1} has {vs[0]} , {e2} has {vs[1]} , {e3} has {vs[2]} . what has {q} ?",
                ans,
                {"cat": "mem_3ent"},
            ))
        # 3. 2-entity selective unseen copying + grounded action
        for _ in range(n2c):
            e1, e2 = rng.choice(pool, size=2, replace=False)
            k1, a1 = KINDS[int(rng.integers(0, len(KINDS)))]
            k2, a2 = KINDS[int(rng.integers(0, len(KINDS)))]
            while k2 == k1:
                k2, a2 = KINDS[int(rng.integers(0, len(KINDS)))]
            q, aq = (str(e1), a1) if rng.random() < 0.5 else (str(e2), a2)
            out.append((
                f"let {e1} is a {k1} , let {e2} is a {k2} . what does {q} do ?",
                f"{q} {aq}",
                {"cat": "copy_2ent"},
            ))
        return out

    tr = make_split(train_pool, n2m=700, n3m=700, n2c=700)
    te = make_split(V3_UNSEEN_24, n2m=80, n3m=80, n2c=80)
    for p, a, _ in tr:
        assert not ((set(p.split()) | set(a.split())) & unseen_set), "UNSEEN LEAKAGE!"
    return encode_v3_ds(tr, "exp4_ind_train"), encode_v3_ds(te, "exp4_ind_unseen24")


def eval_exp4(net: NEONARv21Net, ds: ARDataset, record_n: int = 6) -> Dict[str, Any]:
    ok_tot = 0
    cat_ok: Dict[str, int] = {}
    cat_tot: Dict[str, int] = {}
    samples = []
    for i in range(len(ds.prompts)):
        p, t = ds.prompts[i], ds.targets[i]
        g = net.generate_free_running(p, max_new_tokens=len(t) + 1)
        ok = (g == t)
        ok_tot += int(ok)
        c = str(ds.meta[i]["cat"])
        cat_tot[c] = cat_tot.get(c, 0) + 1
        cat_ok[c] = cat_ok.get(c, 0) + int(ok)
        if len(samples) < record_n and (i % 40 == 0 or i < 3):
            samples.append({
                "cat": c, "prompt": decode_v3(p),
                "expected": decode_v3(t), "generated": decode_v3(g), "exact_match": ok,
            })
    return {
        "exact_match": round(ok_tot / len(ds.prompts), 4),
        "by_cat": {c: round(cat_ok[c] / cat_tot[c], 4) for c in sorted(cat_tot.keys())},
        "samples": samples,
    }


def main() -> None:
    print("=== EXP 4: Multi-Entity Unseen-ID Induction Ablation (24 New Unseen IDs aria..zara) ===")
    tr_ds, te_ds = build_exp4_datasets(seed=4041)
    v2_ckpt = CKPT_DIR / "chk08_v2_preserved.npz"
    unseen24_ids = np.array([TOK2ID_V3[w] for w in V3_UNSEEN_24], dtype=np.int64)

    arms = [
        ("IND_ARM_A_BASE",                {"use_bilinear_induction": False, "use_extra_block": False}),
        ("IND_ARM_B_BILINEAR_INDUCTION",  {"use_bilinear_induction": True,  "use_extra_block": False}),
        ("IND_ARM_C_EXTRA_BLOCK_LEARNED", {"use_bilinear_induction": False, "use_extra_block": True}),
    ]
    results: Dict[str, Any] = {}

    for name, cfg in arms:
        net = NEONARv21Net(seed=202606, **cfg)
        net.load_v2_weights(v2_ckpt)
        st = ARDevelopmentalState(net, lr=4.5e-3, weight_decay=0.02, seed=202640)
        led = ResourceLedger()
        n_upd = 800
        B = 48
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

        ev_tr = eval_exp4(net, ARDataset(tr_ds.tokens[:60], tr_ds.loss_mask[:60], tr_ds.type_ids[:60], tr_ds.prompts[:60], tr_ds.targets[:60], tr_ds.meta[:60], "tr_sub"), record_n=0)
        ev_un = eval_exp4(net, te_ds, record_n=6)
        geo = qualify_embedding_geometry(net.params["E"], unseen24_ids)
        led.finish_timer()
        extra = {}
        if cfg["use_bilinear_induction"]:
            extra["learned_w_ind_off"] = [round(float(x), 4) for x in net.params["w_ind_off"]]
            extra["learned_s_ind_bilin"] = round(float(net.params["s_ind_bilin"][0]), 4)
        results[name] = {
            "param_count": net.param_count(),
            "seen_train_sub_exact": ev_tr["exact_match"],
            "unseen24_exact": ev_un["exact_match"],
            "unseen24_by_cat": ev_un["by_cat"],
            "unseen24_geo": {k: round(v, 4) for k, v in geo.items()},
            "extra": extra,
            "samples": ev_un["samples"],
            "ledger": led.to_dict(),
        }
        print(
            f"  [{name:30s}] params={net.param_count():,} | seen={ev_tr['exact_match']*100:.1f}% "
            f"| UNSEEN24={ev_un['exact_match']*100:5.1f}% | by_cat={ev_un['by_cat']} "
            f"| cos={geo['mean_offdiag_cosine']:+.4f} ({led.wall_seconds:.1f}s)"
        )
        if extra:
            print(f"    Learned induction kernel: {extra}")

    out = LOG_DIR / "exp4_induction_ablation.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
