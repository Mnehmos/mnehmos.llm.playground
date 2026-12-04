"""Finite-difference check of the Amendment 10 decoder: every decoder block and the trunk path
through the conditioning vector / attention, for cond in c, attn, prefix (run from anlu/)."""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import onto2
from onto2 import Onto2
from a9lex import load_lex2
from a10tasks import GenTasks
import gen10

lx = load_lex2(); lx.rel_sets(False)
T = GenTasks(lx)
vocab, cnt = T.vocab_counts(np.random.default_rng(0), 2000)
worst = 0.0
for cond in ("c", "attn", "prefix"):
    r, cs, gen = pickle.load(open(os.path.join(HERE, ".tmp", "a9p2", "L", "b41.pkl"), "rb"))
    gen10.insert_decoder(r, cnt, Hd=16, cond=cond)
    rng = np.random.default_rng(3)
    for k in gen10.DEC_KEYS:                    # move off the symmetric init
        if k in r.p:
            r.p[k] = r.p[k] + rng.standard_normal(r.p[k].shape) * 0.05
    cfg = dict(cs["cfg"])
    items = T.batch(6, np.random.default_rng(5))
    dec = gen10.Decoder(r, vocab, cond)
    def L():
        return gen10.gen_objective(Onto2(r, lx, cfg, 1), dec, items, {}, 1.0, True)
    g = {}; gen10.gen_objective(Onto2(r, lx, cfg, 1), dec, items, g, 1.0, True)
    keys = [k for k in gen10.DEC_KEYS if k in r.p] + ([] if cond == "prefix" else ["W1", "b1"])
    for k in keys:
        flat = r.p[k].reshape(-1); gg = np.asarray(g[k]).reshape(-1)
        for i in np.argsort(-np.abs(gg))[:3]:
            old = flat[i]; eps = 1e-5
            flat[i] = old + eps; lp = L(); flat[i] = old - eps; lm = L(); flat[i] = old
            fd = (lp - lm) / (2 * eps); rel = abs(fd - gg[i]) / max(1e-8, abs(fd) + abs(gg[i]))
            worst = max(worst, rel)
            if rel > 1e-4:
                print(f"{cond:6s} {k:7s} fd={fd:.6e} an={gg[i]:.6e} rel={rel:.1e}")
    print(f"{cond:6s} checked {keys}")
print("worst relative error", worst)
