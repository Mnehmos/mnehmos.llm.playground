"""A9.3 post-hoc analysis (REGISTRATION_A9.md §10): sense readings split into cross-POS coarse,
same-POS coarse and fine minor-sense items, for phase-2 checkpoints. Run after the arms stop:
    NLTK_DATA=... python tests/a93_split.py <arm> <t> [<arm> <t> ...]
Writes results/a9p2_split/<arm>_b<t>.json."""
import os, sys, pickle, json
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(H, p))
import a9qual
from a9lex import load_lex2

lx = load_lex2(); lx.rel_sets(False)
mfs = a9qual.mfs_table(lx)
SETS = {"Q2": a9qual.sense_items(lx, lx.dev["semcor"], np.random.default_rng(21)),
        "Q6a": a9qual.sense_items(lx, lx.dev["transfer"], np.random.default_rng(22), key=None)}


def cls(x):
    g, m = x["c"], mfs[x["w"]]
    if g == m:
        return "mfs"
    if lx.cpos[g] != lx.cpos[m]:
        return "xpos"
    return "samepos_coarse" if a9qual.is_coarse(lx, g, m) else "fine"


os.makedirs(os.path.join(H, "results", "a9p2_split"), exist_ok=True)
args = sys.argv[1:]
for arm, t in zip(args[::2], args[1::2]):
    r, cs, _ = pickle.load(open(os.path.join(H, ".tmp", "a9p2", arm, f"b{t}.pkl"), "rb"))
    en = a9qual.Enc2(r, lx, cs["cfg"])
    out = {}
    for nm, it in SETS.items():
        pred = a9qual.choose(en, en.tokz([x["tokens"] for x in it], [x["pos"] for x in it]), it)
        c = np.array([cls(x) for x in it]); gold = np.array([x["c"] for x in it])
        for k in ("mfs", "xpos", "samepos_coarse", "fine"):
            s = c == k; n = int(s.sum()); h = int((pred[s] == gold[s]).sum())
            out[f"{nm}_{k}_n"] = n
            out[f"{nm}_{k}_acc"] = h / n if n else None
            out[f"{nm}_{k}_ci"] = a9qual.wilson(h, n) if n else None
    json.dump(out, open(os.path.join(H, "results", "a9p2_split", f"{arm}_b{t}.json"), "w"), indent=1)
    print(arm, t, {k: round(v, 3) for k, v in out.items() if k.endswith("_acc") and v is not None},
          {k: v for k, v in out.items() if k.endswith("_n")})
