"""Universal-03 Experiment C (doc 67 §67.5): corrected R2b. Functionally matched interventions with separate output
interfaces (old F on W_U, new G on V), on the 18 actual Universal-02 learners.

Each action is a fixed direction (new-task descent, joint descent, old-task ascent, random) restricted to one of 13
parameter groups (8 heads, MLP in, MLP out, embeddings, W_U, V), with a magnitude chosen so that ONE of five
displacement measures hits a fixed target: absolute parameter norm, relative parameter norm, output displacement,
internal representational displacement, computational-dependency displacement. Plus nonintervention.

    python -m sci.u3_match run --workers 3   -> runs/u3/match/<learner>.json
    python -m sci.u3_match analyse          -> runs/u3/match_analysis.json
"""
from __future__ import annotations

import json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sci import u2 as U2  # noqa: E402
from sci import u3 as U3  # noqa: E402
from sci import r2 as R2  # noqa: E402

OUT = ROOT / "runs/u3/match"
P = U2.P
TARGET = dict(abs=1.0, rel=0.05, out=0.5, hid=0.05, dep=0.2)
METRICS = list(TARGET)
DIRS = ["new", "joint", "destroy", "random"]
SEED = 6750


def groups_with_V(m, dev):
    G = R2.groups(m)
    return G


def run_one(name):
    out = OUT / f"{name}.json"
    if out.exists(): return name
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    tok, y, gnew, can, un, pn, L = U3.setup()
    m, _ = U2.load_learner(name); dev = U2.Dev(m, U2.SEED)
    # give V a minimally trained state so that new-task actions on other groups have a meaningful readout:
    # V = least-squares solution on D_new features (analytical, 0 updates; Universal-02 head_ls)
    with torch.no_grad():
        _, r = dev.parts(tok[pn["new"]]); dev.V.copy_(U2.lstsq_map(r, F.one_hot(gnew[pn["new"]], P).float()))
    params = dict(m.named_parameters()); params["V"] = dev.V
    G = R2.groups(m); G["V"] = {"V": torch.ones_like(dev.V, dtype=torch.bool)}
    th0 = {n: p.detach().clone() for n, p in params.items()}
    cost = dict(fwd=0, bwd=0, hvp=0, match_evals=0)
    buf, cal = pn["buf"], pn["cal"]; outp = torch.cat([pn["mon_f"], pn["mon_u"]])
    tr = pn["new"][:512]

    def logits(idx, abl=None):
        h, r = dev.parts(tok[idx], abl); return m.W_U(r), r @ dev.V.T, h

    with torch.no_grad():
        Zo0, Zn0, h0 = logits(buf); pred0_buf = Zo0.argmax(-1)
        prof0 = U3.ablation_profile(dev, tok, buf[:64], pred0_buf[:64])
        base = {}
        for nm, idx in (("cal", cal), ("out", outp)):
            Zo, Zn, _ = logits(idx)
            base[nm] = dict(old=float((Zo.argmax(-1) == y[idx]).float().mean()), new=float((Zn.argmax(-1) == gnew[idx]).float().mean()))

    def loss_of(kind, idx):
        Zo, Zn, _ = logits(idx)
        if kind == "new": return F.cross_entropy(Zn, gnew[idx])
        if kind == "joint": return F.cross_entropy(Zn, gnew[idx]) + F.cross_entropy(Zo, y[idx])
        if kind == "old": return F.cross_entropy(Zo, y[idx])
        if kind == "cal": return F.cross_entropy(Zn, gnew[idx]) + F.cross_entropy(Zo, y[idx])

    def grad(kind, idx):
        ps = list(params.values()); gs = torch.autograd.grad(loss_of(kind, idx), ps, allow_unused=True)
        cost["bwd"] += len(idx)
        return {n: (g if g is not None else torch.zeros_like(p)) for (n, p), g in zip(params.items(), gs)}

    g_new, g_joint, g_old = grad("new", tr), grad("joint", tr), grad("old", tr)
    g_cal = grad("cal", cal)

    def direction(gname, kind):
        mk = G[gname]
        if kind == "random":
            gen = torch.Generator().manual_seed(SEED + 17 * list(G).index(gname))   # stable across processes
            d = {n: torch.randn(params[n].shape, generator=gen) * mk[n] for n in mk}
        else:
            src = {"new": g_new, "joint": g_joint, "destroy": g_old}[kind]
            sgn = 1.0 if kind == "destroy" else -1.0
            d = {n: sgn * src[n] * mk[n] for n in mk}
        nrm = sum(float(v.norm() ** 2) for v in d.values()) ** 0.5
        if nrm == 0: return None
        return {n: v / nrm for n, v in d.items()}

    @torch.no_grad()
    def apply(d, a):
        for n, v in d.items(): params[n].add_(a * v)

    @torch.no_grad()
    def unapply(d, a):
        for n, v in d.items(): params[n].copy_(th0[n])

    @torch.no_grad()
    def metric(kind, d, a):
        apply(d, a); cost["match_evals"] += 1
        if kind == "out":
            Zo, Zn, _ = logits(buf); v = float(torch.cat([Zo - Zo0, Zn - Zn0], 1).pow(2).mean().sqrt()); cost["fwd"] += 256
        elif kind == "hid":
            _, _, h = logits(buf); v = float((h - h0).norm() / h0.norm()); cost["fwd"] += 256
        elif kind == "dep":
            v = float(np.abs(U3.ablation_profile(dev, tok, buf[:64], pred0_buf[:64]) - prof0).sum()); cost["fwd"] += 9 * 64
        unapply(d, a)
        return v

    def match(kind, gname, d):
        gnorm = sum(float(th0[n][G[gname][n]].norm() ** 2) for n in G[gname]) ** 0.5
        if kind == "abs": return TARGET["abs"], 0
        if kind == "rel": return (TARGET["rel"] * gnorm if gnorm > 0 else None), 0
        tgt = TARGET[kind]; lo, hi = 0.0, max(1e-3, 0.01 * max(gnorm, 1.0)); ev = 0
        while metric(kind, d, hi) < tgt:
            ev += 1; hi *= 4
            if hi > 1e4 * max(gnorm, 1.0) or ev > 20: return None, ev
        for _ in range(14):
            mid = 0.5 * (lo + hi); ev += 1
            if metric(kind, d, mid) < tgt: lo = mid
            else: hi = mid
        return hi, ev

    def hvp(dv):
        ps = list(params.values()); names = list(params)
        gs = torch.autograd.grad(loss_of("cal", cal), ps, create_graph=True, allow_unused=True)
        gv = sum((g * dv[n]).sum() for n, g in zip(names, gs) if g is not None and n in dv)
        Hv = torch.autograd.grad(gv, ps, allow_unused=True); cost["hvp"] += 1
        return sum(float((h * dv[n]).sum()) for n, h in zip(names, Hv) if h is not None and n in dv)

    actions = []
    t0 = time.time()
    with torch.no_grad():
        Zo, Zn, _ = logits(outp)
    actions.append(dict(group="none", dir="noop", metric="none", alpha=0.0, matched=True,
                        d_new=0.0, d_old=0.0, p1=0.0, p2=0.0, p3=0.0, rel_norm=0.0, evals=0))
    for gname in G:
        for kind in DIRS:
            d = direction(gname, kind)
            if d is None:
                actions.append(dict(group=gname, dir=kind, metric="all", matched=False, reason="zero direction")); continue
            for mt in METRICS:
                a, ev = match(mt, gname, d)
                if a is None or a == 0:
                    actions.append(dict(group=gname, dir=kind, metric=mt, matched=False, reason="target unreachable", evals=ev)); continue
                dv = {n: a * v for n, v in d.items()}
                p1 = -sum(float((g_cal[n] * dv[n]).sum()) for n in dv)
                p2 = p1 - 0.5 * hvp(dv)
                with torch.no_grad():
                    apply(d, a)
                    Zc, Znc, _ = logits(cal); Zx, Znx, _ = logits(outp); cost["fwd"] += len(cal) + len(outp)
                    p3 = (float((Zc.argmax(-1) == y[cal]).float().mean()) - base["cal"]["old"]) + \
                         (float((Znc.argmax(-1) == gnew[cal]).float().mean()) - base["cal"]["new"])
                    dn = float((Znx.argmax(-1) == gnew[outp]).float().mean()) - base["out"]["new"]
                    do = float((Zx.argmax(-1) == y[outp]).float().mean()) - base["out"]["old"]
                    unapply(d, a)
                gnorm = sum(float(th0[n][G[gname][n]].norm() ** 2) for n in G[gname]) ** 0.5
                actions.append(dict(group=gname, dir=kind, metric=mt, alpha=a, matched=True, d_new=dn, d_old=do,
                                    p1=p1, p2=p2, p3=p3, rel_norm=a / max(gnorm, 1e-12), evals=ev))
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(learner=name, base=base, cost=cost, seconds=time.time() - t0, actions=actions)))
    return name


# ------------------------------------------------------------------ analysis
def analyse():
    from scipy.stats import spearmanr
    recs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    TY = lambda n: n.split("_")[0]
    rows = {n: [a for a in r["actions"] if a.get("matched")] for n, r in recs.items()}
    grp = sorted({a["group"] for r in rows.values() for a in r})

    def feats(a):
        f = [a["p1"], a["p2"], math.log(a["alpha"] + 1e-12), math.log(a["rel_norm"] + 1e-12)]
        f += [1.0 if a["metric"] == mt else 0.0 for mt in METRICS + ["none"]]
        f += [1.0 if a["dir"] == d else 0.0 for d in DIRS + ["noop"]]
        f += [1.0 if a["group"] == g else 0.0 for g in grp]
        return f

    # learned predictors, leave-one-learner-out (q1 trained; h1 = p2 + learned residual)
    learned = {"q1": {}, "h1": {}}
    for held in rows:
        X = np.array([feats(a) for n, r in rows.items() if n != held for a in r]); yv = np.array([a["d_new"] + a["d_old"] for n, r in rows.items() if n != held for a in r])
        p2v = np.array([a["p2"] for n, r in rows.items() if n != held for a in r])
        Xh = np.array([feats(a) for a in rows[held]])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        for kind in ("q1", "h1"):
            torch.manual_seed(SEED)
            net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
            tgt = torch.tensor(yv - (np.tanh(p2v) if kind == "h1" else 0), dtype=torch.float32)
            for _ in range(800):
                loss = F.mse_loss(net(Xt).squeeze(-1), tgt); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                ph = net(torch.tensor((Xh - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
            if kind == "h1": ph = ph + np.tanh(np.array([a["p2"] for a in rows[held]]))
            learned[kind][held] = ph.tolist()
    preds = ["p1", "p2", "p3", "q1", "h1"]
    per = {}
    for n, r in rows.items():
        per[n] = {}
        for mt in METRICS:
            idx = [i for i, a in enumerate(r) if a["metric"] in (mt, "none")]
            if len(idx) < 5: continue
            act = np.array([r[i]["d_new"] + r[i]["d_old"] for i in idx]); an = np.array([r[i]["d_new"] for i in idx]); ao = np.array([r[i]["d_old"] for i in idx])
            res = dict(n=len(idx), n_beneficial=int((act > 0).sum()), n_harmful=int((act < 0).sum()),
                       best=float(act.max()), noop_rank=int((act > 0).sum()))
            for p in preds:
                v = np.array([r[i][p] for i in idx]) if p in ("p1", "p2", "p3") else np.array(learned[p][n])[idx]
                rho = spearmanr(v, act).correlation if v.std() > 0 and act.std() > 0 else 0.0
                ch = int(np.argmax(v))
                res[p] = dict(rho=float(0 if np.isnan(rho) else rho), regret=float(act.max() - act[ch]), chosen_beneficial=bool(act[ch] > 0),
                              rho_new=float(np.nan_to_num(spearmanr(v, an).correlation)) if an.std() > 0 and v.std() > 0 else 0.0,
                              rho_old=float(np.nan_to_num(spearmanr(v, ao).correlation)) if ao.std() > 0 and v.std() > 0 else 0.0)
            per[n][mt] = res
    summ = {}
    for t in ("T", "P", "H", "HT"):
        for mt in METRICS:
            L_ = [per[n][mt] for n in per if TY(n) == t and mt in per[n]]
            if not L_: continue
            summ[f"{t}|{mt}"] = {p: dict(rho=float(np.median([x[p]["rho"] for x in L_])), regret=float(np.median([x[p]["regret"] for x in L_])),
                                         beneficial=sum(x[p]["chosen_beneficial"] for x in L_), n=len(L_)) for p in preds}
            summ[f"{t}|{mt}"]["n_beneficial_actions_median"] = float(np.median([x["n_beneficial"] for x in L_]))
    # matching feasibility and analytic certificate (V-group actions cannot change old outputs)
    unmatched = {mt: sum(1 for r in recs.values() for a in r["actions"] if a.get("metric") == mt and not a.get("matched")) for mt in METRICS}
    vcert = [a["d_old"] for r in rows.values() for a in r if a["group"] == "V"]
    cost = {n: r["cost"] for n, r in recs.items()}
    res = dict(per_learner=per, summary=summ, unmatched=unmatched, V_group_max_abs_d_old=float(np.max(np.abs(vcert))) if vcert else None,
               cost=cost)
    (ROOT / "runs/u3/match_analysis.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(w) as ex:
            for n in ex.map(run_one, U3.LEARNERS): print("match", n, flush=True)
    elif cmd == "analyse":
        torch.set_num_threads(1)
        r = analyse(); print(json.dumps(r["summary"], indent=0)[:3000]); print(r["unmatched"], r["V_group_max_abs_d_old"])
