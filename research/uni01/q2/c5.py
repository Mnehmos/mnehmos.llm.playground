"""UNI01-Q2 C5 (Amendment 3): persistent developmental geometry. Measurement only.

Runs one boundary per invocation, so each boundary can be inspected before the next:
    python c5.py 0      # parent sketch, rank sweep, sparse basis, G diagnosis / protection test
    python c5.py 1..4   # one 25-update intervention for every arm
Temporary states live in $C5_TMP (default: q2/.c5_tmp, not committed). Results: results/c5/b<t>.json.
Every arm descends from q1_b100; nothing is promoted and q2test is never built.
"""
import copy, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", "../q0", "../q1", "."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io, suite, diagnose as dg, instruments as ins     # noqa: E402
from episodes import Gen, Names, lexicon                      # noqa: E402
from run import eval_panel                                    # noqa: E402
from develop import decisions                                 # noqa: E402
from geometry import Evaluator                                # noqa: E402
from phase_c import Flat, Stream, grad, sketch, B1, B2, EPS, LR   # noqa: E402

PARENT, K = "q1_b100", 384
SCHEDULE = {1: ("D", ("pair",), 720), 2: ("A", ("role", "type"), 721),
            3: ("D", ("pair",), 722), 4: ("A", ("role", "type"), 723)}
ARMS = "ABCDEFG"
TMP = os.environ.get("C5_TMP", os.path.join(HERE, ".c5_tmp"))
OUT = os.path.join(HERE, "results", "c5")
os.makedirs(TMP, exist_ok=True); os.makedirs(OUT, exist_ok=True)
NPROBE, NINC, TAU = 32, 64, 0.8


def toks(sents):
    return sum(len(s["tokens"]) for s in sents)


# ---- protection operators ----------------------------------------------------------------
def dense(Q):
    Q = Q.astype(np.float32)
    return lambda d: d - (Q @ (Q.T @ d.astype(np.float32))).astype(np.float64)


def blocks(F, U, s, k=K):
    """Block-local bases: SVD of each tensor's rows of U diag(s) (= that block of the sketch Y up to a
    right rotation); rank split across tensors in proportion to sketch energy."""
    US = U * s; e, i = [], 0
    for n in F.sizes:
        e.append(float((US[i:i + n] ** 2).sum())); i += n
    e = np.array(e); r = np.floor(k * e / e.sum()).astype(int)
    for j in np.argsort(-(k * e / e.sum() - r))[:k - r.sum()]:
        r[j] += 1
    out, i = [], 0
    for n, rb in zip(F.sizes, r):
        rb = int(min(rb, n))
        Qb = np.linalg.svd(US[i:i + n], full_matrices=False)[0][:, :rb].astype(np.float32) if rb else None
        out.append((i, n, Qb)); i += n
    return out, [int(x) for x in r]


def blockproj(B):
    def f(d):
        d = d.copy()
        for i, n, Qb in B:
            if Qb is not None:
                d[i:i + n] -= (Qb @ (Qb.T @ d[i:i + n].astype(np.float32))).astype(np.float64)
        return d
    return f


def train(r0, F, terms, seed, proj=None, updates=25):
    """Fresh Adam (the C4 operator), every update optionally projected."""
    r = copy.deepcopy(r0); n = sum(F.sizes)
    m, v, t, st, nt = np.zeros(n), np.zeros(n), 0, Stream(terms, seed), 0
    theta = F.vec(r.p)
    for _ in range(updates):
        b, kw, k_ = st.next(); nt += k_
        g = F.vec(grad(r, b, kw))
        m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g; t += 1
        d = -LR * (m / (1 - B1 ** t)) / (np.sqrt(v / (1 - B2 ** t)) + EPS)
        if proj is not None:
            d = proj(d)
        theta = theta + d
        r.p = {k: x.copy() for k, x in F.unvec(theta).items()}
    return r, nt


def probes(r, F, sents, seed):
    """NPROBE fresh random-cotangent VJPs at r (columns)."""
    rng = np.random.default_rng(seed)
    (rl, vl, il), _ = r.forward(sents)
    P = np.zeros((sum(F.sizes), NPROBE), np.float32)
    for j in range(NPROBE):
        cot = (rng.standard_normal(rl.shape), rng.standard_normal(vl.shape), rng.standard_normal(il.shape))
        c = copy.deepcopy(r); c.step(sents, lr=0.0, cot=cot); P[:, j] = F.vec(c._last_grads)
    return P


def capture(U, P):
    return float(np.linalg.norm(U.T @ P) ** 2 / np.linalg.norm(P) ** 2)


def overlap(Ua, Ub):
    """Mean squared cosine of the principal angles between two k-dimensional subspaces."""
    return float(np.linalg.norm(Ua.T @ Ub) ** 2 / Ua.shape[1])


def fd_merge(U, s, Ynew):
    """Frequent-directions merge: old sketch energy and new VJP energy weighted equally."""
    S = np.hstack([np.sqrt(0.5) * U * (s / np.sqrt(K)), np.sqrt(0.5) * Ynew / np.sqrt(Ynew.shape[1])])
    Un, sn, _ = np.linalg.svd(S, full_matrices=False)
    return Un[:, :K].astype(np.float32), (sn[:K] * np.sqrt(K)).astype(np.float32)


# ---- measurement -------------------------------------------------------------------------
class Meas:
    def __init__(self, r0):
        self.E = Evaluator()
        _, rp, vp, ip = decisions(r0, self.E.inc); self.ref = (rp, vp, ip)
        G = self.E.panels["G"]; self.G = {"simple6": G[:100], "comp5": G[100:]}
        self.eval_tokens = (toks(self.E.CD) + 2 * toks(self.E.S) + toks(self.E.inc)
                            + sum(toks(dg.sents_of(self.E.panels[p])) for p in "CDG") + 60 * 8 * 30)  # approx.

    def __call__(self, r, prev=None):
        m = self.E.metrics(r, self.ref)
        pg = ins.paraphrase_geometry(r, n=60)
        m["paraphrase_abs"] = {k: pg[k] for k in ("d_paraphrase_train_novel", "d_paraphrase_train_train",
                                                  "d_change_value", "d_change_operation", "d_change_name")}
        m["G_by_kind"] = {k: eval_panel(r, v)[0]["correct"] for k, v in self.G.items()}
        if prev is not None:
            _, rc, vc, ic = decisions(r, self.E.inc)
            m["incumbent_unchanged_vs_prev"] = float(((prev[0] == rc).mean() + (prev[2] == ic).mean()) / 2)
        return m

    def dec(self, r):
        _, rc, vc, ic = decisions(r, self.E.inc); return (rc, vc, ic)


def prot_set():
    return Gen(4243, Names(100, lexicon())).train_sentences(600, ["A", "B"])


def ext_set():
    """300 extrapolation-type sentences: training frames, multipliers 6-9, call depth 5, training-pool
    names from offset 2000 (dev G uses the held pool), generator seed 77,000."""
    names = Names(100, lexicon()); names.i["train"] = 2000
    g = suite.SuiteGen(77_000, names, "dev", 0, None); out = []
    while len(out) < 300:
        for kind in ("simple6", "comp5"):
            out += [s for s, _ in g.episode(kind, "train")]
    return out[:300]


def save(name, obj):
    pickle.dump(obj, open(os.path.join(TMP, name), "wb"), protocol=4)


def load(name):
    return pickle.load(open(os.path.join(TMP, name), "rb"))


def cpu():
    return time.process_time()


# ---- b0 ----------------------------------------------------------------------------------
def b0():
    t0 = cpu()
    st = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st.digest(); r0 = st.theta
    F, Mx = Flat(r0), Meas(r0); prot = prot_set()
    R = {"parent_digest": d0, "eval_tokens_per_measurement_approx": Mx.eval_tokens, "cpu": {}, "passes": {}}
    R["parent"] = Mx(r0); print("parent", R["parent"], flush=True)
    ts = cpu(); U0, s0 = sketch(r0, F, prot, K, seed=0); U0 = U0.astype(np.float32)
    R["cpu"]["sketch_parent"] = round(cpu() - ts, 1); R["passes"]["sketch_parent"] = K * toks(prot)
    R["spectrum_parent"] = [float(x) for x in s0[[0, 3, 7, 15, 31, 63, 127, 255, 383]]]
    ts = cpu(); P0 = probes(r0, F, prot, seed=900)
    R["cpu"]["probes_parent"] = round(cpu() - ts, 1); R["passes"]["probes_parent"] = NPROBE * toks(prot)
    R["capture_parent"] = {k: capture(U0[:, :k], P0) for k in (4, 8, 16, 32, 64, 128, 384)}
    print("capture", R["capture_parent"], flush=True)
    # rank sweep + ordinary reference (b1 intervention: D, seed 720)
    ts = cpu(); R["rank_sweep"] = {}
    r, nt = train(r0, F, ("pair",), 720); R["rank_sweep"]["ordinary"] = Mx(r); R["train_tokens_per_intervention_D"] = nt
    for k in (4, 8, 16, 32, 64, 128, 384):
        r, _ = train(r0, F, ("pair",), 720, dense(U0[:, :k])); R["rank_sweep"][f"k{k}"] = Mx(r)
        print("rank", k, R["rank_sweep"][f"k{k}"]["episodes"], R["rank_sweep"][f"k{k}"]["D_ratio_novel"],
              R["rank_sweep"][f"k{k}"]["incumbent_unchanged"], flush=True)
    # sparse basis: 10% largest entries per column, re-orthonormalized
    Us = U0.copy(); thr = np.quantile(np.abs(Us), 0.9, axis=0); Us[np.abs(Us) < thr] = 0
    Qs = np.linalg.qr(Us.astype(np.float64))[0].astype(np.float32)
    r, _ = train(r0, F, ("pair",), 720, dense(Qs))
    R["sparse384"] = {"nnz_fraction": float((Us != 0).mean()), "overlap_with_dense": overlap(Qs, U0), "metrics": Mx(r)}
    print("sparse", R["sparse384"]["metrics"]["episodes"], flush=True)
    # block-local bases (arm G)
    Bl, ranks = blocks(F, U0, s0); R["block_ranks"] = dict(zip(F.keys, ranks))
    R["cpu"]["rank_sweep_sparse"] = round(cpu() - ts, 1)
    # G protection test
    ext = ext_set(); ts = cpu()
    Ux, _ = sketch(r0, F, prot + ext, K, seed=1)
    R["cpu"]["sketch_ext"] = round(cpu() - ts, 1); R["passes"]["sketch_ext"] = K * toks(prot + ext)
    r, _ = train(r0, F, ("pair",), 720, dense(Ux.astype(np.float32)))
    R["G_protect"] = {"ext_sentences": len(ext), "overlap_with_U0": overlap(Ux.astype(np.float32), U0), "metrics": Mx(r)}
    print("G_protect", R["G_protect"]["metrics"]["episodes"], R["G_protect"]["metrics"]["G_by_kind"], flush=True)
    # initial arm states
    arms = {a: {"r": r0, "stopped": False, "cost": {"discovery_passes": 0, "maintenance_passes": 0,
                                                     "verification_passes": 0, "train_tokens": 0, "eval_tokens": 0}}
            for a in ARMS}
    for a in "BCDEG":
        arms[a]["cost"]["discovery_passes"] = K * toks(prot)      # each lifecycle pays for its own U_0
    arms["D"]["cap_ref"] = R["capture_parent"][384]
    save("arms.pkl", {a: {k: v for k, v in x.items()} for a, x in arms.items()})
    save("U0.pkl", (U0, s0)); save("UC.pkl", (U0, s0)); save("UD.pkl", (U0, s0)); save("UE.pkl", (U0, s0))
    save("blocks.pkl", Bl); save("P0.pkl", P0)
    assert state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0
    R["cpu"]["total"] = round(cpu() - t0, 1)
    json.dump(R, open(os.path.join(OUT, "b0.json"), "w"), indent=1, default=float)
    print("b0 done", R["cpu"], flush=True)


# ---- boundaries 1..4 -----------------------------------------------------------------------
def boundary(t):
    t0 = cpu()
    st = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st.digest(); r0 = st.theta
    F, Mx, prot = Flat(r0), Meas(r0), prot_set(); pt = toks(prot)
    arms = load("arms.pkl"); U0, s0 = load("U0.pkl"); obj, terms, seed = SCHEDULE[t]
    R = {"boundary": t, "intervention": obj, "seed": seed, "arms": {}, "geometry": {}, "cpu": {}}
    UC, sC = load("UC.pkl"); UD, sD = load("UD.pkl"); UE, sE = load("UE.pkl")
    # protection maintenance at the start of the boundary (t = 1 uses the parent sketch for all)
    if t > 1:
        ts = cpu()
        if not arms["C"]["stopped"]:
            Un, sn = sketch(arms["C"]["r"], F, prot, K, seed=t); Un = Un.astype(np.float32)
            R["geometry"]["C_overlap_prev"] = overlap(Un, UC); R["geometry"]["C_overlap_U0"] = overlap(Un, U0)
            R["geometry"]["C_spectrum"] = [float(x) for x in sn[[0, 3, 7, 15, 31, 63, 127, 255, 383]]]
            UC, sC = Un, sn; arms["C"]["cost"]["maintenance_passes"] += K * pt
        R["cpu"]["C_recompute"] = round(cpu() - ts, 1); ts = cpu()
        if not arms["D"]["stopped"]:
            P = probes(arms["D"]["r"], F, prot, seed=950 + t); arms["D"]["cost"]["maintenance_passes"] += NPROBE * pt
            c = capture(UD, P); rec = c < TAU * arms["D"]["cap_ref"]
            R["geometry"]["D_capture"] = c; R["geometry"]["D_recomputed"] = bool(rec)
            if rec:
                UD, sD = sketch(arms["D"]["r"], F, prot, K, seed=100 + t); UD = UD.astype(np.float32)
                arms["D"]["cost"]["maintenance_passes"] += K * pt; arms["D"]["cap_ref"] = capture(UD, P)
        R["cpu"]["D_adaptive"] = round(cpu() - ts, 1); ts = cpu()
        if not arms["E"]["stopped"]:
            Ynew = np.zeros((sum(F.sizes), NINC), np.float32); rng = np.random.default_rng(500 + t)
            (rl, vl, il), _ = arms["E"]["r"].forward(prot)
            for j in range(NINC):
                cot = (rng.standard_normal(rl.shape), rng.standard_normal(vl.shape), rng.standard_normal(il.shape))
                c_ = copy.deepcopy(arms["E"]["r"]); c_.step(prot, lr=0.0, cot=cot); Ynew[:, j] = F.vec(c_._last_grads)
            UEn, sE = fd_merge(UE, sE, Ynew)
            R["geometry"]["E_overlap_prev"] = overlap(UEn, UE); UE = UEn
            arms["E"]["cost"]["maintenance_passes"] += NINC * pt
        R["cpu"]["E_incremental"] = round(cpu() - ts, 1)
    # diagnostic probes (verification): protection quality of U_0 and of the current basis, arms B and C
    ts = cpu()
    for a, Ucur in (("B", U0), ("C", UC), ("E", UE)):
        if arms[a]["stopped"]:
            continue
        P = load("P0.pkl") if t == 1 else probes(arms[a]["r"], F, prot, seed=900 + 10 * t)
        if t > 1:
            arms[a]["cost"]["verification_passes"] += NPROBE * pt
        R["geometry"][f"{a}_capture_U0_start"] = capture(U0, P); R["geometry"][f"{a}_capture_current_start"] = capture(Ucur, P)
    if t > 1:
        R["geometry"]["E_vs_C_overlap"] = overlap(UE, UC)
    R["cpu"]["diagnostic_probes"] = round(cpu() - ts, 1)
    # the intervention, per arm
    rng = np.random.default_rng(7000 + t)
    Qrand = np.linalg.qr(rng.standard_normal((sum(F.sizes), K)))[0].astype(np.float32)
    projs = {"A": None, "B": dense(U0), "C": dense(UC), "D": dense(UD), "E": dense(UE), "F": dense(Qrand),
             "G": blockproj(load("blocks.pkl"))}
    for a in ARMS:
        x = arms[a]
        if x["stopped"]:
            R["arms"][a] = {"stopped": True}; continue
        ts = cpu(); prev = x.get("dec"); th0 = F.vec(x["r"].p)
        r, nt = train(x["r"], F, terms, seed, projs[a])
        th = F.vec(r.p); x["cost"]["train_tokens"] += nt
        if not np.all(np.isfinite(th)):
            x["stopped"] = True; R["arms"][a] = {"stopped": True, "reason": "non-finite"}; continue
        m = Mx(r, prev); x["cost"]["eval_tokens"] += Mx.eval_tokens
        x["r"], x["dec"] = r, Mx.dec(r)
        if m["incumbent_unchanged"] < 0.90:
            x["stopped"] = True; m["stopped_after"] = "incumbent_unchanged < 0.90"
        m["step_norm"] = float(np.linalg.norm(th - th0))
        m["cpu_s"] = round(cpu() - ts, 1); m["cost_to_date"] = dict(x["cost"])
        R["arms"][a] = m
        print(t, a, m["episodes"], m["G_by_kind"], m["D_ratio_novel"], round(m["incumbent_unchanged"], 5), flush=True)
    save("arms.pkl", arms); save("UC.pkl", (UC, sC)); save("UD.pkl", (UD, sD)); save("UE.pkl", (UE, sE))
    if t == 4:   # end-of-trajectory protection quality
        for a, Ucur in (("B", U0), ("C", UC), ("E", UE)):
            if not arms[a]["stopped"]:
                P = probes(arms[a]["r"], F, prot, seed=990)
                R["geometry"][f"{a}_capture_U0_end"] = capture(U0, P); R["geometry"][f"{a}_capture_current_end"] = capture(Ucur, P)
        R["geometry"]["C_overlap_U0_end"] = overlap(sketch(arms["C"]["r"], F, prot, K, seed=99)[0].astype(np.float32), U0) \
            if not arms["C"]["stopped"] else None
    assert state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0
    R["cpu"]["total"] = round(cpu() - t0, 1)
    json.dump(R, open(os.path.join(OUT, f"b{t}.json"), "w"), indent=1, default=float)
    print("boundary", t, "done", R["cpu"], flush=True)


if __name__ == "__main__":
    t = int(sys.argv[1])
    b0() if t == 0 else boundary(t)
