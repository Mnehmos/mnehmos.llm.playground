"""Finite-difference check of every Amendment 9 gradient path (run from anlu/)."""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import onto2
from onto2 import Onto2, nrm
from a9lex import load_lex2

r, cs, gen = pickle.load(open(os.path.join(HERE, ".tmp", "canonical", "b68.pkl"), "rb"))
lx = load_lex2()
cfg = {"ctx": "semcor", "rel": "concept", "K": 6, "H2": 64, "factor": True, "keep": True, "conv": True}
onto2.insert(r, cfg)
lx.rel_sets(True)
rng = np.random.default_rng(0)
for k in ("W1x", "Wz_x", "Wd_x", "Wy_x", "Wl_x", "V_ant", "V_part", "V_attr"):
    r.p[k] = r.p[k] + rng.standard_normal(r.p[k].shape) * 0.05
# fake teacher from the current state
o = Onto2(r, lx, cfg, 1)
w_idx = sorted(lx.t1w)[:400]; d_idx = sorted(lx.t1c - lx.HD)[:400]
trw = o.words_alone(w_idx); Zw = nrm(o.zh(trw, np.arange(len(w_idx))))[0]
trd = o.trunk([lx.defs[c] for c in d_idx]); Zd = nrm(o.zdef(trd))[0]
T = {"w_idx": w_idx, "Zw": Zw, "d_idx": d_idx, "Zd": Zd}
cfg_nf = dict(cfg, factor=False)
checks = [
    ("type_id(factor)", cfg, lambda o, g: o.obj_type_id(g, 1.0, 1.0, 0.5, n=16), ["Ty", "W1x", "Wl", "Wl_x", "Wy_x", "E", "W2"]),
    ("type_id(I1 sense-set)", cfg_nf, lambda o, g: o.obj_type_id(g, 0.0, 1.0, 0.0, n=16), ["Wz", "Wd_x", "W1", "b2"]),
    ("orth", cfg, lambda o, g: o.obj_orth(g, 1.0), ["Wl", "Wz"]),
    ("def", cfg, lambda o, g: o.obj_def(g, 1.0, 0.0, n=16), ["Wd", "Wz_x", "W1x"]),
    ("sense(semcor)", cfg, lambda o, g: o.obj_sense(g, 1.0, 0.0, n=16), ["Wz", "Wd", "W1"]),
    ("sense(semcor,I7,bal)", dict(cfg, wsense=True, sbal=True), lambda o, g: o.obj_sense(g, 1.0, 0.0, n=16), ["Wz", "Wd", "W1"]),
    ("sense(wn,I7)", dict(cfg, ctx="wn", wsense=True), lambda o, g: o.obj_sense(g, 1.0, 0.0, n=16), ["Wz", "Wd", "W1x"]),
    ("rel isa (concept)", cfg, lambda o, g: o.obj_rel(g, 1.0, 0.0, "isa", n=16), ["U_isa", "V_isa", "Wz", "Wd", "W1x"]),
    ("rel part (concept)", cfg, lambda o, g: o.obj_rel(g, 1.0, 0.0, "part", n=16), ["U_part", "V_part"]),
    ("keep", cfg, lambda o, g: o.obj_keep(g, 1.0, 0.0, n=16), ["Wz", "Wd", "W2"]),
    ("conv", cfg, lambda o, g: o.obj_conv(g, 1.0, n=16), ["Wm", "Wz_x", "E"]),
    ("syn", cfg, lambda o, g: o.obj_syn(g, 1.0, 0.0, n=16), ["Wz", "W1"]),
    ("eq", cfg, lambda o, g: o.obj_eq(g, 1.0, 0.0, n=16), ["Wd"]),
]
worst = 0.0
for name, c, f, keys in checks:
    def L(seed=7):
        oo = Onto2(r, lx, c, seed, teacher=T); return f(oo, {})
    oo = Onto2(r, lx, c, 7, teacher=T); g = {}; f(oo, g)
    for k in keys:
        if k not in g:
            print(name, k, "NO GRAD"); continue
        flat = r.p[k].reshape(-1); gg = np.asarray(g[k]).reshape(-1)
        idx = np.argsort(-np.abs(gg))[:3]
        for i in idx:
            old = flat[i]; eps = 1e-5
            flat[i] = old + eps; lp = L(); flat[i] = old - eps; lm = L(); flat[i] = old
            fd = (lp - lm) / (2 * eps); rel = abs(fd - gg[i]) / max(1e-8, abs(fd) + abs(gg[i]))
            worst = max(worst, rel)
            if rel > 1e-4:
                print(f"{name:22s} {k:6s} fd={fd:.6e} an={gg[i]:.6e} rel={rel:.1e}")
    print(f"{name:22s} checked {keys}")
print("worst relative error", worst)
