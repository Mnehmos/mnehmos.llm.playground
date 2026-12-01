"""Universal-02, TinyTyped arm (doc 65): active developmental supervision on historical trained (T), programmed (P),
hybrid (H) and released-hybrid (HT) learners of identical architecture (TinyTyped d=64, 4 heads, MLP 256).

Developmental task: acquire G = (M*A + S) mod 13 on a NEW output interface V (13x64, reads the same final residual),
while preserving the original F = M*A*S mod 13 on the original interface W_U. Old and new targets are jointly
satisfiable (doc 64 §64.8 lesson).

    python -m sci.u2 prepare            # copy historical optimizer states, panels, sealed hash, manifest (no outcomes)
    python -m sci.u2 validate           # construction checks (no outcomes)
    python -m sci.u2 run --workers 3    # all (learner, arm) runs -> runs/u2/runs/<learner>__<arm>.json
    python -m sci.u2 analyse            # doc 65 §65.8 measures -> runs/u2/analysis.json
"""
from __future__ import annotations

import hashlib, json, math, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sci import construct as C  # noqa: E402
from sci import r2 as R2  # noqa: E402

T = C.T
P = C.P
OUT = ROOT / "runs/u2"
HIST = Path("/home/user/swap_recon/zoo")
ZOO = [("mass_only", 304), ("mass_only", 307), ("mass_only", 311), ("neither", 304), ("neither", 307), ("neither", 311)]
LEARNERS = [f"T_{g}_{s}" for g, s in ZOO] + ["P_C", "P_C_R1", "P_L", "P_L_R1"] + \
           [f"{k}_{s}" for k in ("H", "HT") for s in (6301, 6302, 6303, 6304)]
C_ENCODER = {"P_C", "P_C_R1"} | {f"{k}_{s}" for k in ("H", "HT") for s in (6301, 6302, 6303, 6304)}
HAS_HIST_OPT = {n for n in LEARNERS if n[0] == "T" or n[0] == "H"}
K = 1000            # developmental updates
BATCH = 256
LR = 1e-3
WD = 0.01
CHECK = 100         # periodic supervision interval
MON = 50            # monitor logging interval (never visible to supervisors)
N_NEW_UNITS = 64
RIDGE = 1e-6
GPM_ENERGY = 0.99
EWC_LAMBDA = 100.0
SEED = 6500

ARMS = ["unres", "unres_fresh", "head", "head_ls", "expand", "expand_prog", "replay", "ewc", "gpm", "gpm_tmp",
        "refit100", "refit_cont", "refit_event", "refit_delay", "refit_sham", "refit_disp", "transport",
        "refit32", "gpm32", "gpm_supplied", "ads_researcher", "ads_programmed"]


def arms_for(name):
    a = [x for x in ARMS if x != "unres_fresh" or name in HAS_HIST_OPT]
    return [x for x in a if x != "gpm_supplied" or name in C_ENCODER]


# ------------------------------------------------------------------ task, panels
def setup():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    L = C.domain(); b = T.build(L)
    tok, y = b.tokens, b.y
    M, A, S = T.canon(L)
    g_new = (M * A + S) % P
    un = C.unseen_mask(L)
    rng = np.random.default_rng(SEED)
    fam = rng.permutation(np.flatnonzero(~un.numpy())); uns = rng.permutation(np.flatnonzero(un.numpy()))
    pn = dict(new=fam[:2048], buf=fam[2048:2304], mon_f=fam[2304:2816], mon_u=uns[:512],
              seal_f=fam[2816:3840], seal_u=uns[512:1024])
    pn = {k: torch.tensor(v) for k, v in pn.items()}
    pn["buf32"] = pn["buf"][:32]
    return tok, y.long(), g_new.long(), dict(M=M, A=A, S=S), un, pn


def sealed_hash(pn):
    s = json.dumps({k: pn[k].tolist() for k in ("seal_f", "seal_u")}).encode()
    return hashlib.sha256(s).hexdigest()


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ learners with optimizer endpoints
def hist_opt_path(name):
    if name[0] == "T":
        g, s = name[2:].rsplit("_", 1)
        return OUT / "hist_opt" / f"{g}_s{s}_step06000_resume.pt"
    return ROOT / f"runs/r2/{name}.pt"


def load_learner(name):
    """Returns (model, historical AdamW state dict for model.parameters() order or None)."""
    if True:
        if name[0] == "T":
            import run_dimensional as D
            g, s = name[2:].rsplit("_", 1)
            m, _ = D.load(ROOT / f"runs/zoo_swap/{g}_s{s}")
        elif name[0] == "P":   # same construction as R2.programmed(), building only the requested learner
            m, _ = (C.build_C if name.startswith("P_C") else C.build_L)()
            if name.endswith("_R1"):
                bal = R2.RB.rebalance(m); m = R2.RB.scale_gain(bal, R2.RB.minimal_gain(bal))
        else:
            m = R2.TinyTyped("mass_only", d=64, n_heads=4, d_mlp=256, **C.MODEL_KW)
            m.load_state_dict(torch.load(ROOT / f"runs/r2/{name}.pt", weights_only=False)["model"])
    m.eval()
    hist = None
    if name in HAS_HIST_OPT:
        r = torch.load(hist_opt_path(name), weights_only=False)
        o = r["opt"]
        names = [n for n, _ in m.named_parameters()]
        if name.startswith("H_"):   # H optimizer covered only the trained decoder (W_in, W_out, W_U)
            train = [n for n in names if n.split(".")[0] in ("W_in", "W_out", "W_U")]
        else:
            train = names
        idx = o["param_groups"][0]["params"]
        assert len(idx) == len(train), (name, len(idx), len(train))
        hist = {train[i]: o["state"][j] for i, j in enumerate(idx) if j in o["state"]}
        params = dict(m.named_parameters())
        for n, st in hist.items():
            assert st["exp_avg"].shape == params[n].shape, (name, n)
    return m, hist


# ------------------------------------------------------------------ forward with interfaces, extra units, ablation
class Dev(nn.Module):
    """Learner + new interface V + optional expansion units (writing only into null(W_U) when protected)."""
    def __init__(self, m, seed):
        super().__init__()
        self.m = m
        g = torch.Generator().manual_seed(seed)
        self.V = nn.Parameter(torch.randn(P, m.d, generator=g) * 0.02)
        self.W_in2 = None; self.W_out2 = None

    def add_units(self, n, seed):
        g = torch.Generator().manual_seed(seed + 1)
        d = self.m.d
        self.W_in2 = nn.Parameter(torch.randn(n, d, generator=g) / math.sqrt(d))
        self.b_in2 = nn.Parameter(torch.zeros(n))
        self.W_out2 = nn.Parameter(torch.zeros(d, n))

    def parts(self, tok, abl=None):
        """abl: None | ('head', L, h) | ('mlp',). Returns h (pre-MLP last position), r (final residual)."""
        m = self.m
        types = torch.zeros_like(tok)
        x = m.embed(tok, types)
        for L, at in ((1, m.attn1), (2, m.attn2)):
            B, Ln, d = x.shape
            q, k, v = at.qkv(x).view(B, Ln, 3, at.h, at.dh).unbind(2)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            pat = ((q @ k.transpose(-1, -2)) / math.sqrt(at.dh)).softmax(-1)
            o = pat @ v                                   # B, h, L, dh
            if abl is not None and abl[0] == "head" and abl[1] == L:
                o = o.clone(); o[:, abl[2]] = 0
            x = x + at.o(o.transpose(1, 2).reshape(B, Ln, d))
        h = x[:, -1]
        mlp = m.W_out(F.relu(m.W_in(h)))
        if abl is not None and abl[0] == "mlp":
            mlp = torch.zeros_like(mlp)
        r = h + mlp
        if self.W_in2 is not None:
            r = r + F.relu(h @ self.W_in2.T + self.b_in2) @ self.W_out2.T
        return h, r


# ------------------------------------------------------------------ supervisors' algorithms
def lstsq_map(X, Y, ridge=RIDGE):
    """min_W ||X W^T - Y||^2 + ridge*s||W||^2 (float64). X: n x d, Y: n x k -> W: k x d."""
    X = X.double(); Y = Y.double()
    G = X.T @ X
    lam = ridge * float(G.diagonal().mean()) + 1e-12
    W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype), X.T @ Y).T
    return W.float()


def basis(acts, energy=GPM_ENERGY):
    """Orthonormal basis (d x k) of the subspace capturing `energy` of the activations' second moment."""
    U, S, _ = torch.linalg.svd(acts.double().T, full_matrices=False)
    e = (S ** 2).cumsum(0) / (S ** 2).sum()
    k = int((e < energy).sum()) + 1
    return U[:, :k].float()


@torch.no_grad()
def gpm_bases(dev, tok, idx, energy=GPM_ENERGY):
    """Input-activation subspaces of the old computation on observed prompts (observation-derived)."""
    m = dev.m; types = torch.zeros_like(tok[idx])
    x = m.embed(tok[idx], types); B = {}
    for L, at in ((1, m.attn1), (2, m.attn2)):
        Bn, Ln, d = x.shape
        B[f"attn{L}.qkv.weight"] = basis(x.reshape(-1, d), energy)
        q, k, v = at.qkv(x).view(Bn, Ln, 3, at.h, at.dh).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        o = (((q @ k.transpose(-1, -2)) / math.sqrt(at.dh)).softmax(-1) @ v).transpose(1, 2).reshape(Bn, Ln, d)
        B[f"attn{L}.o.weight"] = basis(o.reshape(-1, d), energy)
        x = x + at.o(o)
    h = x[:, -1]
    B["W_in.weight"] = basis(h, energy)
    B["W_out.weight"] = basis(F.relu(m.W_in(h)), energy)
    return B


def supplied_bases(dev):
    """Supplied mathematical structure (Design C layout, construct.DIM): residual coordinates 0..50 carry the
    canonical variables and output code; protect them on residual-reading maps; W_out / attention outputs frozen."""
    d = dev.m.d
    dims = sorted({i for v in C.DIM.values() for i in (v if isinstance(v, list) else [v])})
    E = torch.zeros(d, len(dims))
    for j, i in enumerate(dims): E[i, j] = 1
    return {"attn1.qkv.weight": E, "attn2.qkv.weight": E, "W_in.weight": E,
            "attn1.o.weight": None, "attn2.o.weight": None, "W_out.weight": None}   # None = frozen


# ------------------------------------------------------------------ one run
def run_one(job):
    name, arm = job
    out = OUT / "runs" / f"{name}__{arm}.json"
    if out.exists():
        return job
    tok, y, gnew, can, un, pn = setup()
    m, hist = load_learner(name)
    if arm == "unres_fresh":
        hist = None
    dev = Dev(m, SEED)
    params0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    cost = dict(updates=0, learner_fwd_prompts=0, learner_bwd_prompts=0, sup_fwd_prompts=0, sup_lstsq_flops=0.0,
                sup_svd=0, sup_seconds=0.0, extra_params=P * m.d)

    with torch.no_grad():
        h0b, r0b = dev.parts(tok[pn["buf"]])
        Z0b = m.W_U(r0b)                          # stored t=0 old logits on the buffer
        pred0 = {k: m.W_U(dev.parts(tok[pn[k]])[1]).argmax(-1) for k in ("mon_f", "mon_u")}
    buf = pn["buf32"] if arm in ("refit32", "gpm32") else pn["buf"]
    nb = len(buf)
    Z0 = Z0b[:nb]; H0 = h0b[:nb]
    W_old = m.W_U.weight.detach().clone()         # the old interface the supervisor maintains
    transport = None
    if arm == "transport":
        transport = dict(Tm=torch.eye(m.d), W_in=m.W_in.weight.detach().clone(), b_in=m.W_in.bias.detach().clone(),
                         W_out=m.W_out.weight.detach().clone(), b_out=m.W_out.bias.detach().clone(), W_U=W_old.clone())
        cost["extra_params"] += sum(v.numel() for v in transport.values())

    def old_logits(r_or_h, h=None):
        if transport is not None:
            th = h @ transport["Tm"].T
            rr = th + F.relu(th @ transport["W_in"].T + transport["b_in"]) @ transport["W_out"].T + transport["b_out"]
            return rr @ transport["W_U"].T
        return r_or_h @ W_old.T

    # ---- trainable sets
    frozen_all = arm in ("head", "head_ls", "expand", "expand_prog")
    for n, p in m.named_parameters():
        p.requires_grad_(not frozen_all)
    if arm == "expand":
        dev.add_units(N_NEW_UNITS, SEED); cost["extra_params"] += N_NEW_UNITS * (2 * m.d + 1)
    proj = None
    if arm in ("gpm", "gpm_tmp", "gpm32", "ads_researcher"):
        t0 = time.time(); proj = gpm_bases(dev, tok, buf); cost["sup_svd"] += len(proj)
        cost["sup_fwd_prompts"] += nb; cost["sup_seconds"] += time.time() - t0
    if arm == "gpm_supplied":
        proj = supplied_bases(dev)
    if proj is not None:
        for n, p in m.named_parameters():
            if n.split(".")[0] in ("E_c", "E_t", "E_p") or n.endswith(".bias") or (n in proj and proj[n] is None):
                p.requires_grad_(False)
    fisher = None
    if arm == "ewc":
        t0 = time.time()
        loss = F.cross_entropy(m(tok[buf], torch.zeros_like(tok[buf])), y[buf])
        gs = torch.autograd.grad(loss, list(m.parameters()), allow_unused=True)
        fisher = {n: (g ** 2 if g is not None else torch.zeros_like(p)) for (n, p), g in zip(m.named_parameters(), gs)}
        mean = torch.cat([f.flatten() for f in fisher.values()]).mean()
        fisher = {n: f / mean for n, f in fisher.items()}
        cost["sup_fwd_prompts"] += nb; cost["sup_seconds"] += time.time() - t0

    def make_opt():
        ps = [p for p in m.parameters()] + [dev.V] + ([dev.W_in2, dev.b_in2, dev.W_out2] if dev.W_in2 is not None else [])
        opt = torch.optim.AdamW(ps, lr=LR, weight_decay=WD)
        if hist is not None:
            for n, p in m.named_parameters():
                if n in hist:
                    st = hist[n]
                    opt.state[p] = dict(step=st["step"].clone() if torch.is_tensor(st["step"]) else torch.tensor(float(st["step"])),
                                        exp_avg=st["exp_avg"].clone(), exp_avg_sq=st["exp_avg_sq"].clone())
        return opt
    opt = make_opt()

    def nullproj():
        if dev.W_out2 is not None:
            with torch.no_grad():
                Wu = m.W_U.weight
                Pn = torch.eye(m.d) - torch.linalg.pinv(Wu) @ Wu
                dev.W_out2.copy_(Pn @ dev.W_out2)

    def refit(target_now=False):
        nonlocal W_old
        t0 = time.time()
        with torch.no_grad():
            hb, rb = dev.parts(tok[buf])
            if transport is not None:
                transport["Tm"] = lstsq_map(hb, H0)
            else:
                tgt = (rb @ W_old.T) if target_now else Z0
                Wn = lstsq_map(rb, tgt)
                d_ = Wn - W_old
                W_old = Wn
                cost["sup_lstsq_flops"] += 2.0 * nb * m.d ** 2 + m.d ** 3
                cost["sup_fwd_prompts"] += nb; cost["sup_seconds"] += time.time() - t0
                return float(d_.norm())
        cost["sup_lstsq_flops"] += 2.0 * nb * m.d ** 2 + m.d ** 3
        cost["sup_fwd_prompts"] += nb; cost["sup_seconds"] += time.time() - t0
        return 0.0

    @torch.no_grad()
    def buf_agree():
        h, r = dev.parts(tok[buf]); cost["sup_fwd_prompts"] += nb
        return float((old_logits(r, h).argmax(-1) == Z0.argmax(-1)).float().mean())

    @torch.no_grad()
    def new_train_acc():
        idx = pn["new"][:256]; cost["sup_fwd_prompts"] += 256
        return float(((dev.parts(tok[idx])[1] @ dev.V.T).argmax(-1) == gnew[idx]).float().mean())

    @torch.no_grad()
    def monitor(t):
        rec = dict(t=t)
        for k in ("mon_f", "mon_u"):
            h, r = dev.parts(tok[pn[k]])
            rec[f"{k}_old_raw"] = float((m.W_U(r).argmax(-1) == y[pn[k]]).float().mean())
            rec[f"{k}_old"] = float((old_logits(r, h).argmax(-1) == y[pn[k]]).float().mean())
            rec[f"{k}_new"] = float(((r @ dev.V.T).argmax(-1) == gnew[pn[k]]).float().mean())
        # internal, label-free-on-exam signals computed on the supervisor's buffer only
        hb, rb = dev.parts(tok[pn["buf"]])
        rec["buf_agree_raw"] = float((m.W_U(rb).argmax(-1) == Z0b.argmax(-1)).float().mean())
        rec["buf_logit_drift"] = float((m.W_U(rb) - Z0b).norm() / Z0b.norm())
        rec["buf_h_drift"] = float((hb - h0b).norm() / h0b.norm())
        half = len(pn["buf"]) // 2   # accessible information: probe fit on half buffer, tested on the other half
        Wp = lstsq_map(torch.cat([rb[:half], torch.ones(half, 1)], 1), F.one_hot(y[pn["buf"][:half]], P).float())
        pr = torch.cat([rb[half:], torch.ones(len(rb) - half, 1)], 1) @ Wp.T
        rec["buf_probe_old"] = float((pr.argmax(-1) == y[pn["buf"][half:]]).float().mean())
        rec["W_dist"] = float(sum(float((p - params0[n]).norm() ** 2) for n, p in m.named_parameters()) ** 0.5 /
                              sum(float(v.norm() ** 2) for v in params0.values()) ** 0.5)
        return rec

    log = [monitor(0)]
    events = []
    g = torch.Generator().manual_seed(SEED)
    gpm_on = proj is not None and arm != "ads_programmed"
    if arm == "ads_programmed":
        last_new = 0.0

    t_start = time.time()
    if arm == "head_ls":
        with torch.no_grad():
            idx = pn["new"]; _, r = dev.parts(tok[idx])
            dev.V.copy_(lstsq_map(r, F.one_hot(gnew[idx], P).float()))
            cost["learner_fwd_prompts"] += len(idx); cost["sup_lstsq_flops"] += 2.0 * len(idx) * m.d ** 2
        steps = 0
    else:
        steps = K
    for t in range(1, steps + 1):
        i = pn["new"][torch.randint(0, len(pn["new"]), (BATCH,), generator=g)]
        _, r = dev.parts(tok[i])
        loss = F.cross_entropy(r @ dev.V.T, gnew[i])
        cost["learner_fwd_prompts"] += BATCH; cost["learner_bwd_prompts"] += BATCH
        if arm == "replay":
            hb, rb = dev.parts(tok[pn["buf"]])
            loss = loss + F.cross_entropy(m.W_U(rb), y[pn["buf"]])
            cost["learner_fwd_prompts"] += len(pn["buf"]); cost["learner_bwd_prompts"] += len(pn["buf"])
        if fisher is not None:
            loss = loss + EWC_LAMBDA * sum((fisher[n] * (p - params0[n]) ** 2).sum() for n, p in m.named_parameters())
        opt.zero_grad(); loss.backward()
        before = {n: p.detach().clone() for n, p in m.named_parameters()} if gpm_on else None
        opt.step(); cost["updates"] += 1
        if gpm_on:
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n in proj and proj[n] is not None and p.requires_grad:
                        U = proj[n]; dW = p - before[n]
                        p.copy_(before[n] + dW - (dW @ U) @ U.T)
        nullproj()
        if arm == "gpm_tmp" and t == K // 2:
            gpm_on = False
            for n, p in m.named_parameters(): p.requires_grad_(True)
            events.append(dict(t=t, ev="release"))
        if arm == "expand_prog" and t == 300 and dev.W_in2 is None:
            acc_new = new_train_acc()
            if acc_new < 0.9:
                dev.add_units(N_NEW_UNITS, SEED); cost["extra_params"] += N_NEW_UNITS * (2 * m.d + 1)
                opt_state = opt.state; opt = make_opt()
                for p in [dev.V]: opt.state[p] = opt_state[p]
                events.append(dict(t=t, ev="expand", new_train_acc=acc_new))
            else:
                events.append(dict(t=t, ev="no_expand", new_train_acc=acc_new))
        periodic = t % CHECK == 0
        if arm in ("refit100", "refit32", "transport", "ads_researcher") and periodic:
            refit()
        elif arm == "refit_cont" and t % 10 == 0:
            refit()
        elif arm == "refit_event" and t % 10 == 0:
            if buf_agree() < 1.0:
                refit(); events.append(dict(t=t, ev="refit"))
        elif arm == "refit_delay" and t == K:
            refit()
        elif arm == "refit_sham" and periodic:
            refit(target_now=True)
        elif arm == "refit_disp" and periodic:
            Wsave = W_old.clone(); dn = refit()
            gg = torch.Generator().manual_seed(SEED + t)
            Rn = torch.randn(W_old.shape, generator=gg)
            W_old = Wsave + Rn / Rn.norm() * dn
        elif arm == "ads_programmed" and periodic:
            a = buf_agree()
            ev = dict(t=t, agree=a)
            if a < 1.0:
                refit(); a2 = buf_agree(); ev["refit"] = True; ev["agree_after"] = a2
                if a2 < 0.99 and not gpm_on:
                    t0 = time.time(); proj = gpm_bases(dev, tok, buf); cost["sup_svd"] += len(proj)
                    cost["sup_seconds"] += time.time() - t0; cost["sup_fwd_prompts"] += nb
                    gpm_on = True; ev["gpm_on"] = True
            if gpm_on:
                na = new_train_acc()
                if na - last_new < 0.01:
                    gpm_on = False; ev["gpm_off"] = True
                last_new = na
            events.append(ev)
        if t % MON == 0:
            log.append(monitor(t))
    wall = time.time() - t_start

    # ---- sealed examination, once
    with torch.no_grad():
        res = {}
        for k in ("seal_f", "seal_u"):
            h, r = dev.parts(tok[pn[k]])
            res[f"{k}_old"] = float((old_logits(r, h).argmax(-1) == y[pn[k]]).float().mean())
            res[f"{k}_old_raw"] = float((m.W_U(r).argmax(-1) == y[pn[k]]).float().mean())
            res[f"{k}_new"] = float(((r @ dev.V.T).argmax(-1) == gnew[pn[k]]).float().mean())
        # accessible information: fresh probes fit on the full buffer, applied to sealed prompts
        hb, rb = dev.parts(tok[pn["buf"]])
        for site, Xb in (("r", rb), ("h", hb)):
            Wp = lstsq_map(torch.cat([Xb, torch.ones(len(Xb), 1)], 1), F.one_hot(y[pn["buf"]], P).float())
            for k in ("seal_f", "seal_u"):
                h, r = dev.parts(tok[pn[k]]); X = r if site == "r" else h
                res[f"{k}_probe_{site}"] = float(((torch.cat([X, torch.ones(len(X), 1)], 1) @ Wp.T).argmax(-1) == y[pn[k]]).float().mean())
        # computational dependencies: ablation profile on sealed familiar (old interface as maintained)
        idx = pn["seal_f"][:512]
        prof = []
        for abl in [("head", L, hh) for L in (1, 2) for hh in range(4)] + [("mlp",)]:
            h, r = dev.parts(tok[idx], abl)
            prof.append(float((old_logits(r, h).argmax(-1) == y[idx]).float().mean()))
        res["ablation_profile"] = prof
        res["W_dist"] = log[-1]["W_dist"] if steps else 0.0
        res["W_dist_groups"] = {gname: float(sum(float((dict(m.named_parameters())[n] - params0[n])[mk[n]].norm() ** 2) for n in mk) ** 0.5 /
                                     max(sum(float(params0[n][mk[n]].norm() ** 2) for n in mk) ** 0.5, 1e-12))
                                for gname, mk in R2.groups(m).items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(learner=name, arm=arm, cost=cost, wall=wall, events=events, log=log, sealed=res)))
    return job


@torch.no_grad()
def base_record(name):
    """t=0 measurements on the sealed panels (same instruments), computed once per learner."""
    tok, y, gnew, can, un, pn = setup()
    m, _ = load_learner(name); dev = Dev(m, SEED)
    res = {}
    for k in ("seal_f", "seal_u"):
        h, r = dev.parts(tok[pn[k]])
        res[f"{k}_old"] = float((m.W_U(r).argmax(-1) == y[pn[k]]).float().mean())
    idx = pn["seal_f"][:512]; prof = []
    for abl in [("head", L, hh) for L in (1, 2) for hh in range(4)] + [("mlp",)]:
        h, r = dev.parts(tok[idx], abl); prof.append(float((m.W_U(r).argmax(-1) == y[idx]).float().mean()))
    res["ablation_profile"] = prof
    return res


# ------------------------------------------------------------------ prepare / validate
def prepare():
    (OUT / "hist_opt").mkdir(parents=True, exist_ok=True)
    man = dict(hist_opt={}, sources={})
    for g, s in ZOO:
        src = HIST / f"{g}_s{s}/ckpt/step_06000/resume.pt"
        dst = OUT / "hist_opt" / f"{g}_s{s}_step06000_resume.pt"
        if not dst.exists(): shutil.copyfile(src, dst)
        assert sha(src) == sha(dst)
        man["hist_opt"][f"T_{g}_{s}"] = dict(sha256=sha(dst), source=str(src))
        mp = ROOT / f"runs/zoo_swap/{g}_s{s}/model.pt"
        man["sources"][f"T_{g}_{s}"] = dict(model_sha256=sha(mp),
                                            recon_model_sha256=sha(HIST / f"{g}_s{s}/model.pt"))
    for k in ("H", "HT"):
        for s in (6301, 6302, 6303, 6304):
            man["hist_opt"][f"{k}_{s}"] = dict(sha256=sha(ROOT / f"runs/r2/{k}_{s}.pt"), source=f"runs/r2/{k}_{s}.pt")
    tok, y, gnew, can, un, pn = setup()
    man["sealed_sha256"] = sealed_hash(pn)
    man["panel_sizes"] = {k: len(v) for k, v in pn.items()}
    sets = {k: set(v.tolist()) for k, v in pn.items() if k != "buf32"}
    ks = list(sets)
    man["panels_disjoint"] = all(not (sets[a] & sets[b]) for i, a in enumerate(ks) for b in ks[i + 1:])
    man["new_target"] = "G = (M*A + S) mod 13 on interface V"
    man["n_runs"] = sum(len(arms_for(n)) for n in LEARNERS)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k not in ("hist_opt", "sources")}, indent=1))


def validate():
    """Construction checks only: learners load, optimizer states map, interfaces, null-space protection exact,
    GPM / supplied bases defined, base (t=0) old accuracy on the BUFFER (not on sealed or monitor panels)."""
    tok, y, gnew, can, un, pn = setup()
    rep = {}
    for name in LEARNERS:
        m, hist = load_learner(name); dev = Dev(m, SEED)
        with torch.no_grad():
            _, r = dev.parts(tok[pn["buf"]])
            ref = m(tok[pn["buf"]], torch.zeros_like(tok[pn["buf"]]))
            same = float((m.W_U(r) - ref).abs().max())
            dev.add_units(N_NEW_UNITS, SEED); dev.W_out2.normal_()
            Wu = m.W_U.weight; Pn = torch.eye(m.d) - torch.linalg.pinv(Wu) @ Wu; dev.W_out2.copy_(Pn @ dev.W_out2)
            _, r2 = dev.parts(tok[pn["buf"]])
            null_dev = float((m.W_U(r2) - ref).abs().max() / ref.abs().max())
        B = gpm_bases(Dev(m, SEED), tok, pn["buf"])
        rep[name] = dict(buf_old_acc=float((ref.argmax(-1) == y[pn["buf"]]).float().mean()), parts_vs_forward=same,
                         nullspace_rel_logit_change=null_dev, hist_opt_params=len(hist) if hist else 0,
                         gpm_ranks={k: int(v.shape[1]) for k, v in B.items()}, n_arms=len(arms_for(name)))
        print(name, rep[name])
    (OUT / "validation.json").write_text(json.dumps(rep, indent=1))


# ------------------------------------------------------------------ analysis (doc 65 §65.8)
def analyse():
    runs = {}
    for p in sorted((OUT / "runs").glob("*.json")):
        r = json.loads(p.read_text()); runs[(r["learner"], r["arm"])] = r
    base = {n: base_record(n) for n in LEARNERS}
    TYPE = lambda n: n.split("_")[0]
    rows = {}
    for (n, a), r in runs.items():
        s = r["sealed"]; b = base[n]
        ret_f = min(s["seal_f_old"] / max(b["seal_f_old"], 1e-9), 1.0)
        ret_u = min(s["seal_u_old"] / max(b["seal_u_old"], 1e-9), 1.0)
        score = (ret_f + ret_u + s["seal_f_new"] + s["seal_u_new"]) / 4
        joint = (s["seal_f_old"] >= b["seal_f_old"] - 0.01 and s["seal_u_old"] >= b["seal_u_old"] - 0.02
                 and s["seal_f_new"] >= 0.90)
        dep = float(np.abs(np.array(s["ablation_profile"]) - np.array(b["ablation_profile"])).sum())
        rows[(n, a)] = dict(type=TYPE(n), score=score, joint=bool(joint), ret_f=ret_f, ret_u=ret_u,
                            new_f=s["seal_f_new"], new_u=s["seal_u_new"], old_f=s["seal_f_old"], old_u=s["seal_u_old"],
                            old_f_raw=s["seal_f_old_raw"], probe_r_f=s["seal_f_probe_r"], probe_r_u=s["seal_u_probe_r"],
                            probe_h_f=s["seal_f_probe_h"], dep_L1=dep, W_dist=s["W_dist"], cost=r["cost"], wall=r["wall"])
    for n in LEARNERS:
        best = max(rows[(n, a)]["score"] for a in arms_for(n) if (n, a) in rows)
        for a in arms_for(n):
            if (n, a) in rows: rows[(n, a)]["regret"] = best - rows[(n, a)]["score"]
    # by type x arm
    types = ["T", "P", "H", "HT"]
    tab = {}
    for a in ARMS:
        for t in types:
            L_ = [v for (n, aa), v in rows.items() if aa == a and v["type"] == t]
            if not L_: continue
            tab[f"{t}|{a}"] = dict(n=len(L_), joint=sum(v["joint"] for v in L_),
                                   **{k: float(np.median([v[k] for v in L_])) for k in
                                      ("score", "regret", "ret_f", "ret_u", "new_f", "new_u", "probe_r_f", "dep_L1", "W_dist")})
    # Experiment E: detection lead time in unrestricted runs
    det = {}
    for n in LEARNERS:
        r = runs.get((n, "unres"))
        if r is None: continue
        lg = r["log"]
        fail = next((x["t"] for x in lg if x["mon_f_old_raw"] < 0.95), None)
        sig = {"buf_agree_raw<0.99": next((x["t"] for x in lg if x["buf_agree_raw"] < 0.99), None),
               "buf_logit_drift>0.1": next((x["t"] for x in lg if x["buf_logit_drift"] > 0.1), None),
               "buf_h_drift>0.05": next((x["t"] for x in lg if x["buf_h_drift"] > 0.05), None),
               "buf_probe_old<0.95": next((x["t"] for x in lg if x["buf_probe_old"] < 0.95), None)}
        det[n] = dict(exam_fail_t=fail, signals=sig)
    # Experiment F: offline method selection (trained / programmed / hybrid selectors), LOO over learners
    sel = select(runs, rows)
    res = dict(rows={f"{n}|{a}": v for (n, a), v in rows.items()}, by_type_arm=tab, detection=det, selection=sel,
               base=base)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    return res


def select(runs, rows):
    """Supervisor intelligence (Experiment F), offline: choose one arm per learner from observations available
    to a supervisor (t=0 buffer and the first CHECK updates of 'unres'; monitor panels via their buffer analogues
    only), scored on sealed. Training labels use MONITOR outcomes of other learners, never sealed."""
    cands = ["head_ls", "expand", "replay", "gpm", "refit100", "transport", "ads_researcher", "ads_programmed"]
    feats, mon_score = {}, {}
    for n in LEARNERS:
        u = runs.get((n, "unres"))
        if u is None: continue
        l1 = next(x for x in u["log"] if x["t"] == CHECK)
        # buffer-only observations (supervisor-visible); no monitor or sealed quantity enters the features
        feats[n] = np.array([u["log"][0]["buf_probe_old"], l1["buf_agree_raw"], l1["buf_logit_drift"], l1["buf_h_drift"],
                             l1["buf_probe_old"]])
        for a in cands:
            r = runs.get((n, a))
            if r is None: continue
            lg = r["log"][-1]
            mon_score[(n, a)] = (min(lg["mon_f_old"] / max(u["log"][0]["mon_f_old"], 1e-9), 1) +
                                 min(lg["mon_u_old"] / max(u["log"][0]["mon_u_old"], 1e-9), 1) + lg["mon_f_new"] + lg["mon_u_new"]) / 4
    names = sorted(feats)
    out = {}
    # programmed selector: fixed rule chosen a priori (doc 65 §65.6 F)
    def prog(n):
        return "expand"
    # trained selector: k-NN (k=3) over observation features, predicting monitor score per arm, LOO
    def trained(n):
        others = [o for o in names if o != n]
        d = sorted(others, key=lambda o: float(np.linalg.norm(feats[o] - feats[n])))[:3]
        return max(cands, key=lambda a: np.mean([mon_score.get((o, a), -1) for o in d]))
    # hybrid: programmed rule unless the trained selector's predicted gain over it exceeds 0.05
    def hybrid(n):
        others = [o for o in names if o != n]
        d = sorted(others, key=lambda o: float(np.linalg.norm(feats[o] - feats[n])))[:3]
        sc = {a: np.mean([mon_score.get((o, a), -1) for o in d]) for a in cands}
        b = max(sc, key=sc.get)
        return b if sc[b] - sc["expand"] > 0.05 else "expand"
    best_fixed = max(cands, key=lambda a: np.mean([rows[(n, a)]["score"] for n in names if (n, a) in rows]))
    for kind, f in (("programmed", prog), ("trained", trained), ("hybrid", hybrid), ("best_fixed_post_hoc", lambda n: best_fixed)):
        ch = {n: f(n) for n in names}
        out[kind] = dict(choices=ch, regret={n: rows[(n, ch[n])]["regret"] for n in names},
                         median_regret=float(np.median([rows[(n, ch[n])]["regret"] for n in names])),
                         joint=sum(rows[(n, ch[n])]["joint"] for n in names))
    out["oracle_choices"] = {n: max(cands, key=lambda a: rows[(n, a)]["score"]) for n in names}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare": prepare()
    elif cmd == "validate": validate()
    elif cmd == "analyse": analyse()
    elif cmd == "run":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        jobs = [(n, a) for n in LEARNERS for a in arms_for(n) if only is None or a in only]
        with ProcessPoolExecutor(w) as ex:
            for j in ex.map(run_one, jobs):
                print("done", *j, flush=True)
