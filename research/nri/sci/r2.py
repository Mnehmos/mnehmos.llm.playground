"""R2 (doc 63): developmental consequence prediction across trained (T), programmed (P), hybrid (H) and released
hybrid (H->T) networks of identical architecture (TinyTyped d=64, 4 heads, MLP 256, 69,831 parameters).

    python -m sci.r2 build              # H and H->T learners (checkpoints with optimizer state) + manifest
    python -m sci.r2 validate           # construction validation (doc 63 §63.6); no outcomes
    python -m sci.r2 run --workers 3    # 24 learners x 48 actions -> runs/r2/actions/<learner>.json
    python -m sci.r2 analyse            # predictors p1-p6, q1, h1; per-learner rho and regret -> runs/r2/analysis.json
"""
from __future__ import annotations

import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_dimensional as D  # noqa: E402
from nri.model import TinyTyped  # noqa: E402
from sci import construct as C  # noqa: E402
from sci import robust as RB  # noqa: E402

OUT = ROOT / "runs/r2"
P = C.P
ZOO = [(g, s) for s in (304, 307, 310, 311) for g in ("mass_only", "acc_only", "neither")]
RADII = (0.02, 0.1)
OBJ = ("o1", "o2")
STEPS = 20


def setup():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    L = C.domain(); b = C.T.build(L)
    tok, y = b.tokens, b.y
    un = C.unseen_mask(L)
    g = np.random.default_rng(6300)
    fam = np.flatnonzero(~un.numpy()); uns = np.flatnonzero(un.numpy())
    perm = g.permutation(fam)
    panels = dict(train=perm[:512], cal=perm[512:1024], exam=np.concatenate([perm[1024:1536], g.permutation(uns)[:512]]))
    panels = {k: torch.tensor(v) for k, v in panels.items()}
    return tok, y, un, panels


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fwd(m, tok):
    return m(tok, torch.zeros_like(tok))


# ------------------------------------------------------------------ learners
def programmed():
    out = {}
    for name, b in (("C", C.build_C), ("L", C.build_L)):
        m, _ = b()
        out[f"P_{name}"] = m
        bal = RB.rebalance(m); out[f"P_{name}_R1"] = RB.scale_gain(bal, RB.minimal_gain(bal))
    return out


def build_hybrids():
    tok, y, un, panels = setup()
    fam = torch.nonzero(~un).flatten()
    OUT.mkdir(parents=True, exist_ok=True); man = {}
    for seed in (6301, 6302, 6303, 6304):
        src, _ = C.build_C()
        m = deepcopy(src)
        torch.manual_seed(seed)
        fresh = TinyTyped("mass_only", d=64, n_heads=4, d_mlp=256, **C.MODEL_KW)
        with torch.no_grad():
            for n in ("W_in", "W_out", "W_U"):
                getattr(m, n).load_state_dict(getattr(fresh, n).state_dict())
        frozen = [p for n, p in m.named_parameters() if n.split(".")[0] in ("E_c", "E_t", "E_p", "attn1", "attn2", "aux")]
        for p in frozen: p.requires_grad_(False)
        train = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(train, lr=2e-3, weight_decay=0.01)
        g = torch.Generator().manual_seed(seed)
        for step in range(2000):
            i = fam[torch.randint(0, len(fam), (512,), generator=g)]
            loss = F.cross_entropy(fwd(m, tok[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), steps=2000), OUT / f"H_{seed}.pt")
        man[f"H_{seed}"] = sha_file(OUT / f"H_{seed}.pt")
        for p in m.parameters(): p.requires_grad_(True)
        opt2 = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        for step in range(500):
            i = fam[torch.randint(0, len(fam), (512,), generator=g)]
            loss = F.cross_entropy(fwd(m, tok[i]), y[i]); opt2.zero_grad(); loss.backward(); opt2.step()
        torch.save(dict(model=m.state_dict(), opt=opt2.state_dict(), steps=2500), OUT / f"HT_{seed}.pt")
        man[f"HT_{seed}"] = sha_file(OUT / f"HT_{seed}.pt")
        print("built", seed, flush=True)
    (OUT / "hybrid_manifest.json").write_text(json.dumps(man, indent=1))


def learners():
    out = {}
    for g, s in ZOO:
        m, _ = D.load(ROOT / f"runs/zoo_swap/{g}_s{s}"); out[f"T_{g}_{s}"] = m
    out.update(programmed())
    for kind in ("H", "HT"):
        for seed in (6301, 6302, 6303, 6304):
            m = TinyTyped("mass_only", d=64, n_heads=4, d_mlp=256, **C.MODEL_KW)
            m.load_state_dict(torch.load(OUT / f"{kind}_{seed}.pt", weights_only=False)["model"]); out[f"{kind}_{seed}"] = m
    for m in out.values():
        m.eval()
        for p in m.parameters(): p.requires_grad_(True)
    return out


# ------------------------------------------------------------------ parameter groups
def groups(m):
    d, dh = m.d, m.d // 4
    G = {}
    for L in (1, 2):
        a = getattr(m, f"attn{L}")
        for h in range(4):
            rows = torch.cat([torch.arange(k * d + h * dh, k * d + (h + 1) * dh) for k in range(3)])
            mk = {}
            w = torch.zeros_like(a.qkv.weight, dtype=torch.bool); w[rows] = True; mk[f"attn{L}.qkv.weight"] = w
            bb = torch.zeros_like(a.qkv.bias, dtype=torch.bool); bb[rows] = True; mk[f"attn{L}.qkv.bias"] = bb
            o = torch.zeros_like(a.o.weight, dtype=torch.bool); o[:, h * dh:(h + 1) * dh] = True; mk[f"attn{L}.o.weight"] = o
            G[f"L{L}H{h}"] = mk
    full = lambda names: {n: torch.ones_like(p, dtype=torch.bool) for n, p in m.named_parameters() if n in names}
    G["mlp_in"] = full({"W_in.weight", "W_in.bias"})
    G["mlp_out"] = full({"W_out.weight", "W_out.bias"})
    G["embed"] = full({"E_c.weight", "E_t.weight", "E_p.weight"})
    G["unembed"] = full({"W_U.weight"})
    return G


def objective_loss(m, tok, y, idx, obj):
    lg = fwd(m, tok[idx])
    if obj == "o1":
        return F.cross_entropy(lg, y[idx])
    return F.cross_entropy(lg, (y[idx] + 1) % P)


def grad_vec(m, loss, mk):
    names = list(mk)
    params = dict(m.named_parameters())
    gs = torch.autograd.grad(loss, [params[n] for n in names], allow_unused=True)
    return {n: (g if g is not None else torch.zeros_like(params[n])) * mk[n] for n, g in zip(names, gs)}


def dot(a, b): return float(sum((a[k] * b[k]).sum() for k in a))
def norm(a): return dot(a, a) ** 0.5


@torch.no_grad()
def acc(m, tok, y, idx, shift=0):
    return float((fwd(m, tok[idx]).argmax(-1) == (y[idx] + shift) % P).float().mean())


@torch.no_grad()
def ce(m, tok, y, idx, obj):
    return float(objective_loss(m, tok, y, idx, obj))


def run_learner(name):
    tok, y, un, pn = setup()
    m = learners()[name]
    out = OUT / "actions" / f"{name}.json"
    if out.exists():
        return name
    state0 = deepcopy(m.state_dict())
    params = dict(m.named_parameters())
    G = groups(m)
    base = dict(exam_new=acc(m, tok, y, pn["exam"], 1), exam_old=acc(m, tok, y, pn["exam"]),
                cal_new=acc(m, tok, y, pn["cal"], 1), cal_old=acc(m, tok, y, pn["cal"]),
                ce={f"{p}_{o}": ce(m, tok, y, pn[p], o) for p in ("train", "cal", "exam") for o in OBJ})
    rows = []
    t0 = time.time()
    for gname, mk in G.items():
        gnorm = sum(float(params[n][mk[n]].norm() ** 2) for n in mk) ** 0.5
        for obj in OBJ:
            m.load_state_dict(state0)
            g_tr = grad_vec(m, objective_loss(m, tok, y, pn["train"], obj), mk)
            # calibration surrogate gradients: consequence objective J (o2: new+old; o1: old)
            g_cal_old = grad_vec(m, objective_loss(m, tok, y, pn["cal"], "o1"), mk)
            g_cal_new = grad_vec(m, objective_loss(m, tok, y, pn["cal"], "o2"), mk)
            g_cal = {k: g_cal_old[k] + (g_cal_new[k] if obj == "o2" else 0) for k in mk}
            ntr = norm(g_tr)
            for r in RADII:
                m.load_state_dict(state0)
                total = r * gnorm
                step = total / STEPS
                disp = {n: torch.zeros_like(params[n]) for n in mk}
                for k in range(STEPS):
                    g = grad_vec(m, objective_loss(m, tok, y, pn["train"], obj), mk)
                    gn = norm(g)
                    if gn == 0 or step == 0:
                        break
                    with torch.no_grad():
                        for n in mk:
                            d_ = -g[n] / gn * step; params[n].add_(d_); disp[n] += d_
                first = {n: -g_tr[n] / ntr * total for n in mk} if ntr > 0 else {n: torch.zeros_like(params[n]) for n in mk}
                row = dict(group=gname, objective=obj, radius=r, group_norm=gnorm,
                           group_size=int(sum(int(mk[n].sum()) for n in mk)),
                           p1=-dot(g_cal, first), p2=-dot(g_cal, disp),
                           g_train_norm=ntr, g_cal_norm=norm(g_cal),
                           cos_train_cal=dot(g_tr, g_cal) / max(ntr * norm(g_cal), 1e-30),
                           exam_new=acc(m, tok, y, pn["exam"], 1), exam_old=acc(m, tok, y, pn["exam"]),
                           cal_new=acc(m, tok, y, pn["cal"], 1), cal_old=acc(m, tok, y, pn["cal"]),
                           ce={f"{p}_{o}": ce(m, tok, y, pn[p], o) for p in ("train", "cal", "exam") for o in OBJ})
                rows.append(row)
    m.load_state_dict(state0)
    restored = all(torch.equal(v, state0[k]) for k, v in m.state_dict().items())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(learner=name, base=base, restored_bitwise=restored, seconds=time.time() - t0, rows=rows)))
    return name


def validate():
    tok, y, un, pn = setup()
    sets = {k: set(v.tolist()) for k, v in pn.items()}
    assert not (sets["train"] & sets["cal"]) and not (sets["train"] & sets["exam"]) and not (sets["cal"] & sets["exam"])
    Ls = learners(); rep = {}
    full = torch.arange(len(y))
    for k, m in Ls.items():
        rep[k] = dict(full_acc=acc(m, tok, y, full), familiar=acc(m, tok, y, torch.nonzero(~un).flatten()),
                      unseen=acc(m, tok, y, torch.nonzero(un).flatten()), params=sum(p.numel() for p in m.parameters()))
        G = groups(m); covered = {n for mk in G.values() for n in mk}
        rep[k]["group_tensors_covered"] = sorted(covered)
    rep["zoo_hashes"] = {f"{g}_{s}": sha_file(ROOT / f"runs/zoo_swap/{g}_s{s}/model.pt") for g, s in ZOO}
    rep["panel_sizes"] = {k: len(v) for k, v in pn.items()}
    (OUT / "validation.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        if isinstance(v, dict) and "full_acc" in v:
            print(k, {a: round(b, 4) for a, b in v.items() if isinstance(b, float)})



# ------------------------------------------------------------------ analysis (doc 63 §63.5, §63.7)
from scipy.stats import rankdata, spearmanr  # noqa: E402

GROUPS = [f"L{L}H{h}" for L in (1, 2) for h in range(4)] + ["mlp_in", "mlp_out", "embed", "unembed"]
TYPE = lambda n: n.split("_")[0]


def table(rec):
    b = rec["base"]; R = []
    for r in rec["rows"]:
        o2 = r["objective"] == "o2"
        dJ = (r["exam_old"] - b["exam_old"]) + ((r["exam_new"] - b["exam_new"]) if o2 else 0)
        p3 = (r["cal_old"] - b["cal_old"]) + ((r["cal_new"] - b["cal_new"]) if o2 else 0)
        dce_cal = (b["ce"]["cal_o1"] - r["ce"]["cal_o1"]) + ((b["ce"]["cal_o2"] - r["ce"]["cal_o2"]) if o2 else 0)
        R.append(dict(r, dJ=dJ, p3=p3, dce_cal=dce_cal))
    return R


def feats(R):
    cols = [[x[k] for x in R] for k in ("p1", "p2", "p3", "g_train_norm", "g_cal_norm", "cos_train_cal")]
    F_ = [rankdata(c) / len(c) for c in cols]
    F_ += [[1.0 if x["group"] == g else 0.0 for x in R] for g in GROUPS]
    F_ += [[x["radius"] / 0.1 for x in R], [1.0 if x["objective"] == "o2" else 0.0 for x in R]]
    return torch.tensor(np.array(F_).T, dtype=torch.float32)


def fit(Xs, ys, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(2000):
        loss = F.mse_loss(net(Xs).squeeze(-1), ys); opt.zero_grad(); loss.backward(); opt.step()
    return net


def rho(a, b):
    v = spearmanr(a, b).statistic
    return 0.0 if v != v else float(v)


def regret(pred, act):
    act = np.asarray(act); return float(act.max() - act[int(np.argmax(pred))])


def analyse():
    recs = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "actions").glob("*.json"))}
    T_ = {n: table(r) for n, r in recs.items()}
    rng = np.random.default_rng(6399)
    res = {"per_learner": {}, "restored_bitwise": {n: r["restored_bitwise"] for n, r in recs.items()}}
    for n, R in T_.items():
        act = [x["dJ"] for x in R]
        preds = dict(p1=[x["p1"] for x in R], p2=[x["p2"] for x in R], p3=[x["p3"] for x in R],
                     p4=[x["group_size"] for x in R], p5=[x["radius"] for x in R], p6=list(rng.random(len(R))))
        small = [x for x in R if x["radius"] == 0.02]
        res["per_learner"][n] = dict(
            type=TYPE(n), base=recs[n]["base"],
            rho={k: rho(v, act) for k, v in preds.items()},
            rho_by_objective={o: {k: rho([v[i] for i, x in enumerate(R) if x["objective"] == o],
                                          [act[i] for i, x in enumerate(R) if x["objective"] == o]) for k, v in preds.items()}
                              for o in OBJ},
            regret={k: regret(v, act) for k, v in preds.items()},
            within_panel_taylor={k: rho([x[k] for x in small], [x["dce_cal"] for x in small]) for k in ("p1", "p2")},
            n_null_actions=sum(1 for x in R if x["group_norm"] == 0),
            act_range=[min(act), max(act)])
    # learned (q1) and hybrid (h1) predictors: rank targets within learner
    names = sorted(T_)
    X = {n: feats(T_[n]) for n in names}
    Y = {n: torch.tensor(rankdata([x["dJ"] for x in T_[n]]) / 48, dtype=torch.float32) for n in names}
    P3r = {n: torch.tensor(rankdata([x["p3"] for x in T_[n]]) / 48, dtype=torch.float32) for n in names}
    def evaluate(train_names, test_names, kind):
        Xs = torch.cat([X[n] for n in train_names]); ys = torch.cat([Y[n] - (P3r[n] if kind == "h1" else 0) for n in train_names])
        net = fit(Xs, ys)
        out = {}
        with torch.no_grad():
            for t in test_names:
                pr = net(X[t]).squeeze(-1) + (P3r[t] if kind == "h1" else 0)
                act = [x["dJ"] for x in T_[t]]
                out[t] = dict(rho=rho(pr.numpy(), act), regret=regret(pr.numpy(), act))
        return out
    types = sorted({TYPE(n) for n in names})
    res["learned"] = {}
    for kind in ("q1", "h1"):
        loo = {}
        for t in names:
            same = [n for n in names if TYPE(n) == TYPE(t) and n != t]
            loo.update(evaluate(same, [t], kind))
        cross = {}
        for a in types:
            for b in types:
                if a == b: continue
                r = evaluate([n for n in names if TYPE(n) == a], [n for n in names if TYPE(n) == b], kind)
                cross[f"{a}->{b}"] = r
        res["learned"][kind] = dict(loo=loo, cross=cross)
    # summaries by type (median over learners)
    summ = {}
    for t in types:
        L_ = [v for v in res["per_learner"].values() if v["type"] == t]
        summ[t] = dict(n=len(L_), median_rho={k: float(np.median([v["rho"][k] for v in L_])) for k in ("p1", "p2", "p3", "p4", "p5", "p6")},
                       median_within_taylor={k: float(np.median([v["within_panel_taylor"][k] for v in L_])) for k in ("p1", "p2")},
                       median_rho_o1={k: float(np.median([v["rho_by_objective"]["o1"][k] for v in L_])) for k in ("p1", "p2", "p3")},
                       median_rho_o2={k: float(np.median([v["rho_by_objective"]["o2"][k] for v in L_])) for k in ("p1", "p2", "p3")},
                       q1_loo=float(np.median([res["learned"]["q1"]["loo"][n]["rho"] for n in names if TYPE(n) == t])),
                       h1_loo=float(np.median([res["learned"]["h1"]["loo"][n]["rho"] for n in names if TYPE(n) == t])))
    res["summary"] = summ
    res["cross_type_median_rho"] = {k: {kk: float(np.median([x["rho"] for x in vv.values()])) for kk, vv in v["cross"].items()}
                                     for k, v in res["learned"].items()}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    for t, v in summ.items(): print(t, json.dumps(v))
    print("cross", json.dumps(res["cross_type_median_rho"]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build_hybrids()
    elif cmd == "validate":
        validate()
    elif cmd == "analyse":
        analyse()
    elif cmd == "run":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        names = [f"T_{g}_{s}" for g, s in ZOO] + ["P_C", "P_C_R1", "P_L", "P_L_R1"] + \
                [f"{k}_{s}" for k in ("H", "HT") for s in (6301, 6302, 6303, 6304)]
        with ProcessPoolExecutor(w) as ex:
            for n in ex.map(run_learner, names):
                print("done", n, flush=True)
