"""CIE Universal-10, Stage 1 (doc 69): constructive developmental supervision on the 18 actual Universal-02/03
transformer learners (original checkpoints and optimizer states).

The supervisor constructs updates inside the (observed) kernel of the incumbent computation's Jacobian
(Universal-04 §1: a first-order preserving descent direction exists iff the new-loss gradient has a nonzero projection
onto ker DF), repairs nonlinear drift by a Gauss-Newton retraction toward the original outputs, previews the result,
and chooses its own observations. Diagnosis (feasibility margin, accessibility, reclaimable capacity, observation
leakage, curvature) is computed before any intervention.

Examination is over the COMPLETE finite domain (9,126 prompts): exact incumbent identity, split observed/unobserved;
new-task accuracy on every familiar prompt outside the new-task training pool and every unseen-rendering prompt.

    python -m sci.u10 prepare | diagnose --workers 3 | run --workers 3 | analyse
"""
from __future__ import annotations

import hashlib, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, jacrev, vmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sci import u2 as U2  # noqa: E402
from sci import u3 as U3  # noqa: E402

P = U2.P
OUT = ROOT / "runs/u10"
LEARNERS = U2.LEARNERS
SEED = 6900
K = 1000
BATCH = 256
LR = 1e-3
REFRESH = 25
AGREE, EPS_KL = 0.995, 0.02
ARMS = ["unres", "head", "expand", "reclaim", "replay", "prevent", "cproj_buf", "cproj_broad", "cproj_design",
        "cproj_active", "cproj_relax", "cproj_nogate"]
ARMS_1B = ["distill_dom", "distill_dom_gate"]
ARMS_FIX = ["reclaim_fixed"]   # correction of `reclaim` (doc 70 §70.7): native weights excluded from the optimizer   # Stage 1b (doc 69 §69.7), registered after partial Stage 1 results


# ------------------------------------------------------------------ panels and observation sets
def setup():
    tok, y, gnew, can, un, pn, L = U3.setup()
    N = len(y)
    newpool = set(pn["new"].tolist())
    fam_exam = torch.tensor([i for i in torch.nonzero(~un).flatten().tolist() if i not in newpool])
    uns_all = torch.nonzero(un).flatten()
    g = torch.Generator().manual_seed(6900)   # examination/observation panels fixed across seed replications
    # unlabeled query pool for observation selection: any prompt outside the new-task pool (inputs only; the supervisor
    # observes the ORIGINAL network's outputs, never labels)
    pool = torch.tensor([i for i in range(N) if i not in newpool])
    pool = pool[torch.randperm(len(pool), generator=g)]
    obs = {}
    obs["buf"] = pn["buf"][:64]
    fam_pool = pool[~un[pool]]; uns_pool = pool[un[pool]]
    obs["broad"] = torch.cat([pn["buf"][:32], uns_pool[:32]])
    # designed: one prompt per rendering cell (mass unit x acc unit x force unit x order = 54), half unseen-value where
    # the cell admits one, then 10 more by seeded draw
    cells = {}
    for i in pool.tolist():
        key = (int(L["mu"][i]), int(L["au"][i]), int(L["fu"][i]), int(L["order"][i]), bool(un[i]))
        cells.setdefault(key, i)
    keys = sorted(cells)
    des = [cells[k] for k in keys if not k[4]][:54]
    des += [cells[k] for k in keys if k[4]][:10]
    obs["design"] = torch.tensor(des[:64])
    obs["active_init"] = obs["broad"][:]
    obs["candidates"] = pool[:512]
    chain_starts = fam_exam[torch.randperm(len(fam_exam), generator=g)[:256]]
    return tok, y, gnew, can, un, pn, L, dict(fam_exam=fam_exam, uns_all=uns_all, obs=obs, chain_starts=chain_starts)


# ------------------------------------------------------------------ Jacobian machinery
def jac_old(m, tok, idx, chunk=32):
    params = {n: p.detach() for n, p in m.named_parameters()}

    def f(pr, t):
        return functional_call(m, pr, (t[None], torch.zeros_like(t[None])))[0]
    rows = []
    for s in range(0, len(idx), chunk):
        J = vmap(jacrev(f), in_dims=(None, 0))(params, tok[idx[s:s + chunk]])
        rows.append(torch.cat([J[n].reshape(J[n].shape[0] * P, -1) for n in params], 1))
    return torch.cat(rows, 0), list(params)


class Diverged(Exception):
    pass


class Kernel:
    """Cached J (rows = old logits at observed prompts) with ridge-regularised Gram solves."""
    def __init__(self, m, tok, idx):
        self.J, self.names = jac_old(m, tok, idx)
        if not torch.isfinite(self.J).all():
            raise Diverged("non-finite Jacobian")
        G = (self.J.double() @ self.J.double().T)
        lam = 1e-6 * float(G.diagonal().mean()) + 1e-12
        for _ in range(6):   # jitter escalation for ill-conditioned Gram matrices (recorded as lam)
            Lc, info = torch.linalg.cholesky_ex(G + lam * torch.eye(G.shape[0], dtype=G.dtype))
            if int(info) == 0: break
            lam *= 100
        else:
            raise Diverged("Gram not positive definite")
        self.L, self.lam = Lc, lam
        self.shapes = [p.shape for p in m.parameters()]

    def flat(self, d):
        return torch.cat([d[n].reshape(-1) for n in self.names])

    def unflat(self, v):
        out, o = {}, 0
        for n, s in zip(self.names, self.shapes):
            k = int(np.prod(s)); out[n] = v[o:o + k].reshape(s); o += k
        return out

    def solve(self, b):
        return torch.cholesky_solve(b.double()[:, None], self.L)[:, 0].float()

    def project(self, d):
        v = self.flat(d); return self.unflat(v - self.J.T @ self.solve(self.J @ v))

    def correction(self, r):
        return self.unflat(-(self.J.T @ self.solve(r.reshape(-1))))

    def leak(self, d):
        v = self.flat(d); return float((self.J @ v).norm())


# ------------------------------------------------------------------ diagnosis (before any intervention)
def diagnose_one(name):
    out = OUT / "diag" / f"{name}.json"
    if out.exists(): return name
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    tok, y, gnew, can, un, pn, L, X = setup()
    m, _ = U2.load_learner(name); dev = U2.Dev(m, U2.SEED)
    t0 = time.time(); res = {}
    with torch.no_grad():
        _, r = dev.parts(tok[pn["new"]])
        half = len(pn["new"]) // 2
        W = U2.lstsq_map(r[:half], F.one_hot(gnew[pn["new"][:half]], P).float())
        res["d1_readout_access"] = float(((r[half:] @ W.T).argmax(-1) == gnew[pn["new"][half:]]).float().mean())
        h = m.resid_pre_mlp(tok, torch.zeros_like(tok)); z = F.relu(m.W_in(h))
        res["d3_dead_units"] = int((z.max(0).values == 0).sum())
        res["h_rank_domain"] = int(torch.linalg.matrix_rank(h.double()))
    res["t_cheap"] = time.time() - t0
    # feasibility margin: projected new-task gradient onto ker J (broad observations)
    t1 = time.time()
    ker = Kernel(m, tok, X["obs"]["broad"])
    dev.V.data.copy_(W)          # a readout so the gradient through the learner is informative
    loss = F.cross_entropy(dev.parts(tok[pn["new"][:512]])[1] @ dev.V.T, gnew[pn["new"][:512]])
    gs = torch.autograd.grad(loss, list(m.parameters()), allow_unused=True)
    g = {n: (gg if gg is not None else torch.zeros_like(p)) for (n, p), gg in zip(m.named_parameters(), gs)}
    pg = ker.project(g); gn = ker.flat(g).norm(); pgn = ker.flat(pg).norm()
    res["d2_feasibility_margin"] = float(pgn / max(gn, 1e-30))
    res["d2_directional_descent"] = float((ker.flat(pg) * ker.flat(g)).sum() / max(gn * pgn, 1e-30))
    # observation leakage: kernel from half the observations, first-order change on the other half / on the domain
    o = X["obs"]["broad"]; k1 = Kernel(m, tok, o[::2])
    pg1 = k1.project(g)
    Jo2, _ = jac_old(m, tok, o[1::2])
    res["d4_leak_heldout_obs"] = float((Jo2 @ k1.flat(pg1)).norm() / max((Jo2 @ k1.flat(g)).norm(), 1e-30))
    Jdom, _ = jac_old(m, tok, X["chain_starts"][:64])
    res["d4_leak_domain"] = float((Jdom @ ker.flat(pg)).norm() / max((Jdom @ ker.flat(g)).norm(), 1e-30))
    # curvature along the projected direction (old-output KL Hessian, at t0 the Gauss-Newton term)
    ps = list(m.parameters()); names = [n for n, _ in m.named_parameters()]
    with torch.no_grad(): Z0 = m(tok[o], torch.zeros_like(tok[o]))
    Z = m(tok[o], torch.zeros_like(tok[o])); kl = U3.kl_t0(Z, Z0)
    gk = torch.autograd.grad(kl, ps, create_graph=True, allow_unused=True)
    u = {n: v / max(float(ker.flat(pg).norm()), 1e-30) for n, v in pg.items()}
    gv = sum((a * u[n]).sum() for n, a in zip(names, gk) if a is not None)
    Hv = torch.autograd.grad(gv, ps, allow_unused=True)
    res["d5_curvature_projected"] = float(sum((a * u[n]).sum() for n, a in zip(names, Hv) if a is not None))
    res["t_jacobian"] = time.time() - t1
    res["J_rows"] = int(ker.J.shape[0]) + int(k1.J.shape[0]) + int(Jo2.shape[0]) + int(Jdom.shape[0])
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res))
    return name


# ------------------------------------------------------------------ development
def run_one(job):
    name, arm = job
    out = OUT / "runs" / f"{name}__{arm}.json"
    if out.exists(): return job
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    tok, y, gnew, can, un, pn, L, X = setup()
    m, hist = U2.load_learner(name); dev = U2.Dev(m, U2.SEED if SEED == 6900 else SEED)
    N = len(y); domain = torch.arange(N)
    with torch.no_grad():
        Z0dom = m(tok, torch.zeros_like(tok)); pred0 = Z0dom.argmax(-1)
    params0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    cost = dict(updates=0, accepted=0, rejected=0, learner_fwd=0, learner_bwd=0, preview_fwd=0, jac_rows=0,
                jac_refresh=0, proj=0, retract=0, obs_queries=0, commits=0, reverts=0, extra_params=P * m.d, sup_seconds=0.0)
    observed = set()
    # structure
    if arm in ("head", "expand", "reclaim", "reclaim_fixed"):
        for p in m.parameters(): p.requires_grad_(False)
    dead = []
    if arm == "expand":
        dev.add_units(U2.N_NEW_UNITS, SEED); cost["extra_params"] += U2.N_NEW_UNITS * (2 * m.d + 1)
    if arm == "reclaim_fixed":
        # certified-dead native units (zero on the complete domain) stay dead and untouched; their slots are reused by a
        # same-size block whose outputs are projected into null(W_U). Native weights are not in the optimizer at all.
        with torch.no_grad():
            h = m.resid_pre_mlp(tok, torch.zeros_like(tok)); z = F.relu(m.W_in(h))
            dead = torch.nonzero(z.max(0).values == 0).flatten().tolist()
        if dead: dev.add_units(len(dead), SEED)
    if arm == "reclaim":
        with torch.no_grad():
            h = m.resid_pre_mlp(tok, torch.zeros_like(tok)); z = F.relu(m.W_in(h))
            dead = torch.nonzero(z.max(0).values == 0).flatten().tolist()
            gq = torch.Generator().manual_seed(SEED)
            for j in dead:
                m.W_in.weight[j] = torch.randn(m.d, generator=gq) / math.sqrt(m.d); m.W_in.bias[j] = 0.0
                m.W_out.weight[:, j] = 0.0
        m.W_in.weight.requires_grad_(True); m.W_in.bias.requires_grad_(True); m.W_out.weight.requires_grad_(True)
        dmask = torch.zeros(m.d_mlp, dtype=torch.bool); dmask[dead] = True
    opt = U3.make_opt(dev, hist)
    obs_kind = {"cproj_buf": "buf", "cproj_broad": "broad", "cproj_design": "design", "cproj_active": "active_init",
                "cproj_relax": "broad", "cproj_nogate": "broad"}.get(arm)
    O = X["obs"][obs_kind].clone() if obs_kind else pn["buf"]
    observed |= set(O.tolist())
    with torch.no_grad():
        ZO0 = Z0dom[O]
    ker = None
    g = torch.Generator().manual_seed(SEED)
    log, steps = [], []
    commit = None

    def zero_masked_grads():
        if arm == "reclaim":
            with torch.no_grad():
                m.W_in.weight.grad[~dmask] = 0; m.W_in.bias.grad[~dmask] = 0; m.W_out.weight.grad[:, ~dmask] = 0

    @torch.no_grad()
    def null_project_writes():
        Wu = m.W_U.weight; Pn = torch.eye(m.d) - torch.linalg.pinv(Wu) @ Wu
        if dev.W_out2 is not None: dev.W_out2.copy_(Pn @ dev.W_out2)
        if arm == "reclaim" and dead: m.W_out.weight[:, dead] = Pn @ m.W_out.weight[:, dead]

    @torch.no_grad()
    def gate(idx, Z0ref):
        Z = m(tok[idx], torch.zeros_like(tok[idx])); cost["preview_fwd"] += len(idx)
        return float((Z.argmax(-1) == Z0ref.argmax(-1)).float().mean()), float(U3.kl_t0(Z, Z0ref)), Z

    @torch.no_grad()
    def monitor(t):
        Z = m(tok, torch.zeros_like(tok)); pr = Z.argmax(-1)
        _, r = dev.parts(tok[X["fam_exam"]]); _, ru = dev.parts(tok[X["uns_all"]])
        return dict(t=t, old_identity_domain=float((pr == pred0).float().mean()),
                    old_identity_fam=float((pr[~un] == pred0[~un]).float().mean()), old_identity_uns=float((pr[un] == pred0[un]).float().mean()),
                    new_fam=float(((r @ dev.V.T).argmax(-1) == gnew[X["fam_exam"]]).float().mean()),
                    new_uns=float(((ru @ dev.V.T).argmax(-1) == gnew[X["uns_all"]]).float().mean()),
                    W_dist=float(sum(float((p - params0[n]).norm() ** 2) for n, p in m.named_parameters()) ** 0.5 /
                                 sum(float(v.norm() ** 2) for v in params0.values()) ** 0.5), n_obs=len(O))

    log.append(monitor(0))
    gated = arm.startswith("cproj") or arm in ("prevent", "distill_dom_gate")
    gate_dom = torch.randperm(N, generator=torch.Generator().manual_seed(SEED + 5))[:256]
    if arm == "distill_dom_gate": observed |= set(gate_dom.tolist())
    t_start = time.time()
    diverged = None
    for t in range(1, K + 1):
      try:
        i = pn["new"][torch.randint(0, len(pn["new"]), (BATCH,), generator=g)]
        _, r = dev.parts(tok[i]); loss = F.cross_entropy(r @ dev.V.T, gnew[i])
        if arm == "replay":
            Zb = m(tok[pn["buf"]], torch.zeros_like(tok[pn["buf"]])); loss = loss + F.cross_entropy(Zb, y[pn["buf"]])
            cost["learner_fwd"] += 256; cost["learner_bwd"] += 256
        if arm.startswith("distill_dom"):
            # self-distillation over the complete finite domain: a fresh 256-prompt sample each update, original outputs only
            di = torch.randint(0, N, (256,), generator=g)
            Zd = m(tok[di], torch.zeros_like(tok[di])); loss = loss + U3.kl_t0(Zd, Z0dom[di])
            cost["learner_fwd"] += 256; cost["learner_bwd"] += 256; cost["obs_queries"] += 256
            observed |= set(di.tolist())
        cost["learner_fwd"] += BATCH; cost["learner_bwd"] += BATCH
        opt.zero_grad(); loss.backward(); zero_masked_grads()
        if not gated:
            opt.step(); null_project_writes(); cost["updates"] += 1
            steps.append(dict(t=t, dec="step"))
        else:
            ts = time.time()
            snap = U3.snapshot(m, opt); Vb = dev.V.detach().clone()
            opt.step()
            delta = {n: (p.detach() - snap[0][n]) for n, p in m.named_parameters()}
            Vs = dev.V.detach() - Vb
            with torch.no_grad():
                for n, p in m.named_parameters(): p.copy_(snap[0][n])
            if arm.startswith("cproj") and (ker is None or t % REFRESH == 1):
                if arm == "cproj_active" and ker is not None:
                    with torch.no_grad():   # query unlabeled candidates; add the 8 most deviating from the original outputs
                        C = X["obs"]["candidates"]; Zc = m(tok[C], torch.zeros_like(tok[C])); cost["obs_queries"] += len(C)
                        dev_c = (F.log_softmax(Z0dom[C], -1).exp() * (F.log_softmax(Z0dom[C], -1) - F.log_softmax(Zc, -1))).sum(-1)
                        inO = torch.tensor([int(c) in observed for c in C.tolist()])
                        dev_c[inO] = -1
                        add = C[torch.argsort(dev_c, descending=True)[:8]]
                    if len(O) < 128:
                        O = torch.cat([O, add]); observed |= set(add.tolist()); ZO0 = Z0dom[O]
                ker = Kernel(m, tok, O); cost["jac_rows"] += ker.J.shape[0]; cost["jac_refresh"] += 1
            accepted = None; dec = "reject"
            if arm in ("prevent", "distill_dom_gate"):
                gidx = pn["buf"] if arm == "prevent" else gate_dom
                for sc in (1.0, 0.5, 0.25, 0.125):
                    c = {n: d_ * sc for n, d_ in delta.items()}
                    with torch.no_grad():
                        for n, p in m.named_parameters(): p.add_(c[n])
                    a_, k_, _ = gate(gidx, Z0dom[gidx])
                    with torch.no_grad():
                        for n, p in m.named_parameters(): p.sub_(c[n])
                    if a_ >= AGREE and k_ <= EPS_KL: accepted = c; dec = f"raw:{sc}"; break
            else:
                pd = ker.project(delta); cost["proj"] += 1
                with torch.no_grad():
                    Zc = m(tok[O], torch.zeros_like(tok[O])); cost["preview_fwd"] += len(O)
                corr = ker.correction(Zc - ZO0); cost["retract"] += 1
                agree_min = 0.90 if arm == "cproj_relax" else AGREE
                kl_max = 0.5 if arm == "cproj_relax" else EPS_KL
                for sc in (1.0, 0.5, 0.25, 0.125, 0.0):
                    c = {n: pd[n] * sc + corr[n] for n in pd}
                    if arm == "cproj_nogate":
                        accepted = c; dec = "nogate"; break
                    with torch.no_grad():
                        for n, p in m.named_parameters(): p.add_(c[n])
                    a_, k_, _ = gate(O, ZO0)
                    with torch.no_grad():
                        for n, p in m.named_parameters(): p.sub_(c[n])
                    if a_ >= agree_min and k_ <= kl_max: accepted = c; dec = f"proj:{sc}"; break
            cost["sup_seconds"] += time.time() - ts
            if accepted is None:
                U3.restore(m, opt, snap); cost["rejected"] += 1
                with torch.no_grad(): dev.V.copy_(Vb + Vs)
                steps.append(dict(t=t, dec="reject"))
            else:
                with torch.no_grad():
                    for n, p in m.named_parameters(): p.add_(accepted[n])
                cost["accepted"] += 1; cost["updates"] += 1
                steps.append(dict(t=t, dec=dec, norm=float(sum(float(v.norm() ** 2) for v in accepted.values()) ** 0.5)))
            # nonmonotone branch: commit only at checkpoints that pass the strict gate after repair; otherwise revert
            if arm == "cproj_relax" and t % REFRESH == 0:
                for _ in range(5):
                    with torch.no_grad():
                        Zc = m(tok[O], torch.zeros_like(tok[O])); cost["preview_fwd"] += len(O)
                        corr = ker.correction(Zc - ZO0); cost["retract"] += 1
                        for n, p in m.named_parameters(): p.add_(corr[n])
                a_, k_, _ = gate(O, ZO0)
                if a_ >= AGREE and k_ <= EPS_KL:
                    commit = (U3.snapshot(m, opt), dev.V.detach().clone()); cost["commits"] += 1
                    steps[-1]["commit"] = True
                elif commit is not None:
                    U3.restore(m, opt, commit[0]); cost["reverts"] += 1; steps[-1]["revert"] = True
                else:
                    U3.restore(m, opt, (params0, opt.state_dict())); cost["reverts"] += 1; steps[-1]["revert0"] = True
        if t <= 20 or t % 25 == 0:
            log.append(monitor(t))
        if not all(torch.isfinite(p).all() for p in m.parameters()):
            raise Diverged("non-finite parameters")
      except Diverged as e:
        diverged = dict(t=t, reason=str(e)); break
    if arm == "cproj_relax":   # the committed learner is the last commit (or the parent)
        if commit is not None: U3.restore(m, opt, commit[0])
        else:
            with torch.no_grad():
                for n, p in m.named_parameters(): p.copy_(params0[n])
    wall = time.time() - t_start
    # ---- complete-domain examination
    with torch.no_grad():
        Z = m(tok, torch.zeros_like(tok)); pr = Z.argmax(-1)
        obs_mask = torch.zeros(N, dtype=torch.bool); obs_mask[list(observed)] = True
        _, r = dev.parts(tok[X["fam_exam"]]); _, ru = dev.parts(tok[X["uns_all"]])
        ex = dict(
            old_identity_domain=float((pr == pred0).float().mean()),
            old_identity_observed=float((pr[obs_mask] == pred0[obs_mask]).float().mean()),
            old_identity_unobserved=float((pr[~obs_mask] == pred0[~obs_mask]).float().mean()),
            old_identity_unobserved_uns=float((pr[~obs_mask & un] == pred0[~obs_mask & un]).float().mean()),
            n_changed_domain=int((pr != pred0).sum()),
            old_acc_fam=float((pr[~un] == y[~un]).float().mean()), old_acc_uns=float((pr[un] == y[un]).float().mean()),
            base_acc_fam=float((pred0[~un] == y[~un]).float().mean()), base_acc_uns=float((pred0[un] == y[un]).float().mean()),
            logit_maxdiff=float((Z - Z0dom).abs().max()),
            new_fam=float(((r @ dev.V.T).argmax(-1) == gnew[X["fam_exam"]]).float().mean()),
            new_uns=float(((ru @ dev.V.T).argmax(-1) == gnew[X["uns_all"]]).float().mean()),
            W_dist=log[-1]["W_dist"] if K else 0.0, n_obs=len(observed), dead_units=len(dead))
        pc, tc = U3.chains(lambda ix: m(tok[ix], torch.zeros_like(tok[ix])).argmax(-1), L, X["chain_starts"])
        ex["chain_exact"] = float((pc == tc).all(1).float().mean())
        pc0, _ = U3.chains(lambda ix: Z0dom[ix].argmax(-1), L, X["chain_starts"])
        ex["chain_exact_base"] = float((pc0 == tc).all(1).float().mean())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(learner=name, arm=arm, cost=cost, wall=wall, exam=ex, log=log, diverged=diverged,
                                   decisions={k: sum(1 for s in steps if s["dec"].split(":")[0] == k) for k in {s["dec"].split(":")[0] for s in steps}})))
    return job


def prepare():
    tok, y, gnew, can, un, pn, L, X = setup()
    man = dict(domain=len(y), fam_exam=len(X["fam_exam"]), uns_exam=len(X["uns_all"]),
               obs={k: v.tolist() for k, v in X["obs"].items() if k != "candidates"},
               candidates_sha256=hashlib.sha256(json.dumps(X["obs"]["candidates"].tolist()).encode()).hexdigest(),
               chain_starts_sha256=hashlib.sha256(json.dumps(X["chain_starts"].tolist()).encode()).hexdigest(),
               u2_manifest_sha256=hashlib.sha256((ROOT / "runs/u2/manifest.json").read_bytes()).hexdigest(),
               n_runs=len(LEARNERS) * len(ARMS))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print({k: (v if not isinstance(v, dict) else {kk: len(vv) for kk, vv in v.items()}) for k, v in man.items()})


if __name__ == "__main__":
    if "--seed" in sys.argv:
        SEED = int(sys.argv[sys.argv.index("--seed") + 1]); OUT = OUT.parent / f"u10_seed{SEED}"
    cmd = sys.argv[1]; w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    torch.set_num_threads(1)
    if cmd == "prepare": prepare()
    elif cmd == "diagnose":
        with ProcessPoolExecutor(w) as ex:
            for n in ex.map(diagnose_one, LEARNERS): print("diag", n, flush=True)
    elif cmd == "run":
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        arms_ = ARMS_1B if "--stage1b" in sys.argv else ARMS_FIX if "--fix" in sys.argv else ARMS
        if "--seed" in sys.argv:   # Stage 1b-R seed replication: separate output directory, distill_dom only
            SEED = int(sys.argv[sys.argv.index("--seed") + 1]); OUT = OUT.parent / f"u10_seed{SEED}"; arms_ = ["distill_dom"]
        jobs = [(n, a) for a in arms_ for n in LEARNERS if only is None or a in only]
        with ProcessPoolExecutor(w) as ex:
            for j in ex.map(run_one, jobs): print("run", *j, flush=True)
