"""Finite-difference check of run_a11.ws_backward (parameters and trunk states)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
for p in ("../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, "..", p))
import run_a11 as A

rng = np.random.default_rng(0); H = 128
p = {"WS_q": rng.standard_normal((H, A.WS_D)) * .1, "WS_k": rng.standard_normal((H, A.WS_D)) * .1,
     "WS_v": rng.standard_normal((H, H)) * .1}
lens = [5, 7, 4]; starts = list(np.cumsum([0] + lens[:-1])); focus = [2, 0, 3]; T = sum(lens)
trh = rng.standard_normal((T, H)); G = rng.standard_normal((3, H))


def L(p, trh):
    Rr, _ = A.ws_forward(p, trh, starts, lens, focus); return float((Rr * G).sum())


_, cache = A.ws_forward(p, trh, starts, lens, focus); g = {}
dh = A.ws_backward(p, cache, G, T, H, g)
# the norm-alignment scale is detached by design: check against a forward with sc frozen
sc = [c[-1] for c in cache]


def Lfrozen(p, trh):
    tot = 0.0
    for b, (s, l, f) in enumerate(zip(starts, lens, focus)):
        M = trh[s:s + l]; hf = M[f]; q = hf @ p["WS_q"]; K = M @ p["WS_k"]
        a = A.softmax(K @ q / np.sqrt(A.WS_D)); u = a @ M
        tot += float((sc[b] * (u @ p["WS_v"]) * G[b]).sum())
    return tot


worst = 0.0
for k in ("WS_q", "WS_k", "WS_v"):
    for _ in range(6):
        i = tuple(rng.integers(n) for n in p[k].shape); e = 1e-6
        pp = {kk: v.copy() for kk, v in p.items()}; pp[k][i] += e; up = Lfrozen(pp, trh)
        pp[k][i] -= 2 * e; dn = Lfrozen(pp, trh)
        num = (up - dn) / (2 * e); worst = max(worst, abs(num - g[k][i]) / max(1e-8, abs(num) + abs(g[k][i])))
for _ in range(12):
    i = (int(rng.integers(T)), int(rng.integers(H))); e = 1e-6
    t2 = trh.copy(); t2[i] += e; up = Lfrozen(p, t2); t2[i] -= 2 * e; dn = Lfrozen(p, t2)
    num = (up - dn) / (2 * e); worst = max(worst, abs(num - dh[i]) / max(1e-8, abs(num) + abs(dh[i])))
print("ws_backward max rel err", worst)
assert worst < 1e-5
