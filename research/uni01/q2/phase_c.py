"""UNI01-Q2 Phase C1-C4 (Amendment 2). Measurement only; the canonical parent is never modified.

python phase_c.py  -> results/phase_c.json
"""
import copy, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", "../q0", "../q1", "."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, instruments as ins                       # noqa: E402
from episodes import Gen, Names, lexicon                  # noqa: E402
from geometry import Evaluator, resid, cos, PAIR_SCALE    # noqa: E402

PARENT = "q1_b100"
OBJ = {"A": ("role", "type"), "D": ("pair",)}
TARGET = {"A": "A_role_acc_CD", "D": "D_ratio_novel"}
B1, B2, EPS, LR = 0.9, 0.999, 1e-8, 3e-3
KS = (32, 128, 384)


class Flat:
    def __init__(self, r):
        self.keys = sorted(r.p); self.shapes = [r.p[k].shape for k in self.keys]
        self.sizes = [r.p[k].size for k in self.keys]

    def vec(self, d):
        return np.concatenate([np.asarray(d[k], float).ravel() for k in self.keys])

    def unvec(self, x):
        out, i = {}, 0
        for k, sh, n in zip(self.keys, self.shapes, self.sizes):
            out[k] = x[i:i + n].reshape(sh); i += n
        return out


def grad(r, batch, kw):
    """Gradient of the objective at r, leaving r (theta, Omega, counters) untouched."""
    c = copy.deepcopy(r); c.step(batch, lr=0.0, **kw); return c._last_grads


class Stream:
    def __init__(self, terms, seed):
        self.terms, self.gen = terms, Gen(seed, Names(100, lexicon()))
        self.tri_rng, self.tri_names = np.random.default_rng(seed + 20_000), Names(101, lexicon())

    def next(self):
        b = self.gen.train_sentences(32, ["A", "B"]); kw = {"value_aux": 1.0, "terms": set(self.terms)}
        if "pair" in self.terms:
            tri, pairs = ins.training_triples(self.tri_rng, self.tri_names, 8)
            kw.update(pairs=[(a + len(b), c + len(b), d + len(b)) for a, c, d in pairs], pair_weight=1.0, pair_scale=PAIR_SCALE)
            b = b + tri
        return b, kw, sum(len(s["tokens"]) for s in b)


def run(r0, F, terms, seed, regime, updates=25, Q=None, sgd_lr=None, zero=False):
    """regime: inherit | reset_m | reset_v | fresh | sgd. Returns (reader, displacement vector, tokens)."""
    r = copy.deepcopy(r0); o = r0.opt
    m = F.vec(o["m"]) if regime in ("inherit", "reset_v") else np.zeros(sum(F.sizes))
    v = F.vec(o["v"]) if regime in ("inherit", "reset_m") else np.zeros(sum(F.sizes))
    tm = o["t"] if regime in ("inherit", "reset_v") else 0
    tv = o["t"] if regime in ("inherit", "reset_m") else 0
    st, toks = Stream(terms, seed), 0
    theta = F.vec(r.p)
    for _ in range(updates):
        b, kw, nt = st.next(); toks += nt
        g = np.zeros_like(theta) if zero else F.vec(grad(r, b, kw))
        if regime == "sgd":
            d = -sgd_lr * g
        else:
            m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g; tm += 1; tv += 1
            d = -LR * (m / (1 - B1 ** tm)) / (np.sqrt(v / (1 - B2 ** tv)) + EPS)
        if Q is not None:
            d = d - Q @ (Q.T @ d)
        theta = theta + d
        r.p = {k: x.copy() for k, x in F.unvec(theta).items()}
    return r, theta - F.vec(r0.p), toks


def with_delta(r0, F, delta):
    r = copy.deepcopy(r0); r.p = {k: x.copy() for k, x in F.unvec(F.vec(r0.p) + delta).items()}; return r


def sketch(r0, F, sents, k, seed=0):
    """Randomized range finder for J_P^T: k VJPs with Gaussian cotangents on all protected logits."""
    rng = np.random.default_rng(seed)
    (rl, vl, il), _ = r0.forward(sents)
    Y = np.zeros((sum(F.sizes), k), np.float32)
    for j in range(k):
        cot = (rng.standard_normal(rl.shape), rng.standard_normal(vl.shape), rng.standard_normal(il.shape))
        c = copy.deepcopy(r0); c.step(sents, lr=0.0, cot=cot); Y[:, j] = F.vec(c._last_grads)
    U, s, _ = np.linalg.svd(Y, full_matrices=False)
    return U, s


def main():
    t0 = time.process_time()
    st = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st.digest(); r0 = st.theta
    F, E = Flat(r0), Evaluator()
    from develop import decisions
    _, rp, vp, ip = decisions(r0, E.inc); ref = (rp, vp, ip)
    M = lambda r, ep=True: E.metrics(r, ref, episodes=ep)
    R = {"parent": PARENT, "parent_digest": d0, "parent_metrics": M(r0), "C1": {}, "C1_compose": {}, "C1_seeds": {},
         "C2": {}, "C3": {}, "C4": {}, "cost_tokens": {}}
    print("parent", R["parent_metrics"], flush=True)

    # ---- C1: regimes -------------------------------------------------------------------
    D = {}
    _, drift, _ = run(r0, F, OBJ["A"], 720, "inherit", zero=True)
    R["C1"]["drift_norm"] = float(np.linalg.norm(drift))
    R["C1"]["R1_zero_grad"] = {"metrics": M(with_delta(r0, F, drift))}
    # SGD step size: first-step norm equal to fresh Adam's first step, per objective
    for k, terms in OBJ.items():
        b, kw, _ = Stream(terms, 720).next(); g = F.vec(grad(r0, b, kw))
        adam1 = LR * np.linalg.norm(g / (np.abs(g) + EPS))   # fresh Adam first step: lr * sign(g)
        sgd_lr = float(adam1 / np.linalg.norm(g))
        R["C1"][k] = {"sgd_lr": sgd_lr}
        for reg in ("inherit", "reset_m", "reset_v", "fresh", "sgd"):
            r, dl, nt = run(r0, F, terms, 720, reg, sgd_lr=sgd_lr)
            D[(k, reg)] = dl; R["cost_tokens"][f"{k}_{reg}"] = nt
            R["C1"][k][reg] = {"norm": float(np.linalg.norm(dl)), "metrics": M(r)}
            print(k, reg, R["C1"][k][reg], flush=True)
        # R7 first-order direct edit: mean parent gradient over the same 25 batches, norm-matched to fresh
        s_, gs = Stream(terms, 720), []
        for _ in range(25):
            b, kw, _ = s_.next(); gs.append(F.vec(grad(r0, b, kw)))
        gbar = np.mean(gs, 0); de = -gbar / np.linalg.norm(gbar) * np.linalg.norm(D[(k, "fresh")])
        D[(k, "edit")] = de
        R["C1"][k]["direct_edit"] = {"norm": float(np.linalg.norm(de)), "metrics": M(with_delta(r0, F, de))}
        obj_inh = D[(k, "inherit")] - drift
        R["C1"][k]["cos"] = {"inherit_minus_drift_vs_fresh": cos(obj_inh, D[(k, "fresh")]),
                             "reset_m_vs_fresh": cos(D[(k, "reset_m")], D[(k, "fresh")]),
                             "reset_v_vs_fresh": cos(D[(k, "reset_v")], D[(k, "fresh")]),
                             "sgd_vs_fresh": cos(D[(k, "sgd")], D[(k, "fresh")]),
                             "edit_vs_fresh": cos(de, D[(k, "fresh")]),
                             "inherit_vs_drift": cos(D[(k, "inherit")], drift)}
        print(k, "cos", R["C1"][k]["cos"], flush=True)
        for reg in ("fresh", "sgd"):
            ds = [D[(k, reg)]] + [run(r0, F, terms, s, reg, sgd_lr=sgd_lr)[1] for s in (721, 722)]
            R["C1_seeds"][f"{k}_{reg}"] = [cos(ds[0], ds[1]), cos(ds[0], ds[2]), cos(ds[1], ds[2])]
    # composition A+D per regime
    F0 = E.logits(r0)
    for reg in ("inherit", "fresh", "sgd"):
        if reg == "inherit":
            uA, uD, base = D[("A", reg)] - drift, D[("D", reg)] - drift, drift
        else:
            uA, uD, base = D[("A", reg)], D[("D", reg)], 0 * drift
        rb = with_delta(r0, F, base); Fb = E.logits(rb)
        rs = with_delta(r0, F, base + uA + uD)
        FA, FD, FS = E.logits(with_delta(r0, F, base + uA)), E.logits(with_delta(r0, F, base + uD)), E.logits(rs)
        rj, dj, nt = run(r0, F, OBJ["A"] + OBJ["D"], 720, reg, sgd_lr=R["C1"]["D"]["sgd_lr"])
        js = dj - base
        R["C1_compose"][reg] = {"interaction_residual": resid(Fb, FA, FD, FS),
                                "joint_vs_sum_cos": cos(js, uA + uD),
                                "joint_vs_sum_rel": float(np.linalg.norm(js - uA - uD) / np.linalg.norm(uA + uD)),
                                "sum": M(rs), "joint": M(rj)}
        print("compose", reg, {k: v for k, v in R["C1_compose"][reg].items() if k not in ("sum", "joint")},
              R["C1_compose"][reg]["sum"]["episodes"], R["C1_compose"][reg]["joint"]["episodes"], flush=True)

    # ---- C2: incumbent-sensitive subspace (sketch on training-stream sentences, disjoint from evaluation)
    prot = Gen(4243, Names(100, lexicon())).train_sentences(600, ["A", "B"])
    ts = time.process_time()
    U, s = sketch(r0, F, prot, max(KS))
    R["C2"]["sketch_cpu_s"] = round(time.process_time() - ts, 1)
    R["C2"]["sketch_token_passes"] = max(KS) * sum(len(x["tokens"]) for x in prot)
    R["C2"]["spectrum"] = [float(x) for x in s[[0, 1, 3, 7, 15, 31, 63, 127, 255, 383]]]
    rng = np.random.default_rng(5)
    vecs = {"u_A_fresh": D[("A", "fresh")], "u_D_fresh": D[("D", "fresh")], "drift": drift,
            "u_A_edit": D[("A", "edit")], "u_D_edit": D[("D", "edit")]}
    for i in range(3):
        vecs[f"random_{i}"] = rng.standard_normal(len(drift))
    R["C2"]["fraction_in_sensitive_subspace"] = {
        name: {k: float(np.linalg.norm(U[:, :k].T @ u) ** 2 / np.linalg.norm(u) ** 2) for k in KS} for name, u in vecs.items()}
    print("C2", R["C2"], flush=True)

    # ---- C3: post-hoc projection ----------------------------------------------------------
    for k in KS:
        Q = U[:, :k].astype(float)
        for obj in OBJ:
            u = D[(obj, "fresh")]; us = u - Q @ (Q.T @ u)
            R["C3"][f"{obj}_k{k}"] = {"norm_kept": float(np.linalg.norm(us) / np.linalg.norm(u)), "metrics": M(with_delta(r0, F, us))}
            print("C3", obj, k, R["C3"][f"{obj}_k{k}"], flush=True)

    # ---- C4: projected-gradient training (fresh Adam, every update projected with Q_384) ---------
    Q = U[:, :max(KS)].astype(float)
    for obj, terms in OBJ.items():
        for seed in (720, 721, 722):
            r, dl, nt = run(r0, F, terms, seed, "fresh", Q=Q)
            R["C4"][f"{obj}_{seed}"] = {"norm": float(np.linalg.norm(dl)), "metrics": M(r, ep=True)}
            if seed != 720:   # ordinary fresh-Adam reference on the same seed
                R["C4"][f"{obj}_{seed}_ordinary"] = {"metrics": M(run(r0, F, terms, seed, "fresh")[0], ep=True)}
            print("C4", obj, seed, R["C4"][f"{obj}_{seed}"], flush=True)

    assert state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0
    R["cpu_s"] = round(time.process_time() - t0, 1)
    json.dump(R, open(os.path.join(HERE, "results", "phase_c.json"), "w"), indent=1, default=float)
    print("done", R["cpu_s"])


if __name__ == "__main__":
    main()
