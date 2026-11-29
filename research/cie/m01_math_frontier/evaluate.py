"""CIE-M01 scoring: exact string match of the greedy-decoded answer.

  python evaluate.py --ckpt RUN/final.pt --split interpolate --per_module 1000 --out RUN/score_interp_dev.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from data import BOS, SEP, encode, decode, load_regime
from model import MathLM, Config


def score(model, pairs_by_module, batch_size=256, return_preds=False):
    """pairs_by_module: {module: [(q, a), ...]}.  Greedy decoding; prompts of
    identical length are batched so no padding is ever fed to the model."""
    model.eval()
    items = []
    for m, pairs in pairs_by_module.items():
        for i, (q, a) in enumerate(pairs):
            items.append((len(q), m, i, q, a))
    items.sort(key=lambda t: t[0])
    preds = {}
    j = 0
    while j < len(items):
        L = items[j][0]
        k = j
        while k < len(items) and items[k][0] == L and k - j < batch_size:
            k += 1
        chunk = items[j:k]
        ids = torch.tensor([[BOS] + encode(t[3]) + [SEP] for t in chunk], dtype=torch.long)
        outs = model.greedy(ids)
        for t, o in zip(chunk, outs):
            preds[(t[1], t[2])] = decode(o)
        j = k
    per_module, records = {}, []
    for m, pairs in pairs_by_module.items():
        c = 0
        for i, (q, a) in enumerate(pairs):
            p = preds[(m, i)]
            ok = p == a
            c += ok
            if return_preds:
                records.append(dict(module=m, i=i, q=q, a=a, pred=p, ok=bool(ok)))
        per_module[m] = c / len(pairs)
    mean = float(np.mean(list(per_module.values())))
    return (mean, per_module, records) if return_preds else (mean, per_module)


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = MathLM(Config(**ck["config"]))
    m.load_state_dict(ck["model"])
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="/home/user/m01_data")
    ap.add_argument("--split", choices=["interpolate", "extrapolate"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--per_module", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model, ck = load_model(a.ckpt)
    data = load_regime(a.data, a.split)
    data = {m: v[a.start:a.start + a.per_module] for m, v in data.items()}
    t0, c0 = time.time(), time.process_time()
    mean, per, recs = score(model, data, return_preds=True)
    res = dict(ckpt=a.ckpt, split=a.split, start=a.start, per_module=a.per_module,
               n_questions=sum(len(v) for v in data.values()), mean=mean,
               modules=per, wall_s=round(time.time() - t0, 1),
               cpu_s=round(time.process_time() - c0, 1), threads=a.threads)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    if a.preds:
        with open(a.preds, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    print(f"[eval] {a.split} start={a.start} n={res['n_questions']} mean={mean:.4f} wall={res['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
