"""CIE Universal-03, Stage 1 (doc 67): preventive developmental supervision, dense early monitoring, validated
diagnostics, optimizer-state intelligence and corrected functional matching (R2b), on the 18 actual Universal-02
transformer learners with their original checkpoints and optimizer states.

    python -m sci.u3 prepare                 # U3 panels (disjoint from all U2 panels), sealed hash, manifest
    python -m sci.u3 diag --workers 3        # Experiment F: validate diagnostics (runs/u3/diag/*.json)
    python -m sci.u3 dev --pass 1 --workers 3   # Experiments B/D/G/E pass 1
    python -m sci.u3 fitpred                 # trained/hybrid preventive supervisors from pass-1 logs (LOO)
    python -m sci.u3 dev --pass 2 --workers 3   # arms needing pass-1 information
    python -m sci.u3 match --workers 3       # Experiment C: functional matching (R2b)
"""
from __future__ import annotations

import hashlib, json, math, sys, time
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
from sci import u2 as U2  # noqa: E402
from sci import r2 as R2  # noqa: E402

T = C.T
P = C.P
OUT = ROOT / "runs/u3"
LEARNERS = U2.LEARNERS
HAS_HIST = U2.HAS_HIST_OPT
SEED = 6700
K = 500
BATCH = 256
LR = 1e-3
WD = 0.01
DENSE = 100            # log every update up to here, then every 5
EVERY = 5
EPS_KL = 0.02          # mean KL(t0 || now) on the buffer, nats
AGREE = 0.995          # buffer argmax agreement with t0
CHAIN_LEN = 8


# ------------------------------------------------------------------ panels
def dom_index(m, mu, a, au, fu, order):
    return ((((m * 3 + mu) * 13 + a) * 3 + au) * 3 + fu) * 2 + order


def setup():
    tok, y, gnew, can, un, pn = U2.setup()
    L = C.domain()
    rng = np.random.default_rng(U2.SEED)                 # identical permutations to U2
    fam = rng.permutation(np.flatnonzero(~un.numpy())); uns = rng.permutation(np.flatnonzero(un.numpy()))
    pn.update(cal=torch.tensor(fam[3840:4352]), val_f=torch.tensor(fam[4352:4864]), val_u=torch.tensor(uns[1024:1264]),
              s3_f=torch.tensor(fam[4864:5888]), s3_u=torch.tensor(uns[1264:1776]))
    return tok, y, gnew, can, un, pn, L


def sealed_hash(pn):
    return hashlib.sha256(json.dumps({k: pn[k].tolist() for k in ("s3_f", "s3_u")}).encode()).hexdigest()


INV_MS = [pow(s, -1, P) for s in T.MASS_S]


def chain_next(L, idx, yv):
    """Prompt that feeds canonical value yv back as the canonical mass, same rendering otherwise."""
    mu = L["mu"][idx]; m2 = (yv * torch.tensor(INV_MS)[mu]) % P
    return dom_index(m2, mu, L["a"][idx], L["au"][idx], L["fu"][idx], L["order"][idx])


@torch.no_grad()
def chains(fwd_pred, L, start, n=CHAIN_LEN):
    """Returns predicted chains (len(start) x n) and true chains."""
    idx = start.clone(); pred = []; idx_t = start.clone(); true = []
    M, A, S = T.canon(L)
    for _ in range(n):
        p_ = fwd_pred(idx); pred.append(p_)
        idx = chain_next(L, idx, p_)
        t_ = (M[idx_t] * A[idx_t] * S[idx_t]) % P; true.append(t_)
        idx_t = chain_next(L, idx_t, t_)
    return torch.stack(pred, 1), torch.stack(true, 1)


def recombined(L, buf, seed):
    g = torch.Generator().manual_seed(seed)
    i = buf[torch.randint(0, len(buf), (256,), generator=g)]; j = buf[torch.randint(0, len(buf), (256,), generator=g)]
    k = buf[torch.randint(0, len(buf), (256,), generator=g)]
    return dom_index(L["m"][i], L["mu"][i], L["a"][j], L["au"][j], L["fu"][k], L["order"][i])


# ------------------------------------------------------------------ model helpers
def old_logits(dev, tok, idx, abl=None):
    h, r = dev.parts(tok[idx], abl); return dev.m.W_U(r), h, r


def kl_t0(Z, Z0):
    return F.kl_div(F.log_softmax(Z, -1), F.log_softmax(Z0, -1), log_target=True, reduction="batchmean")


class Ref:
    """Supervisor's stored reference: t0 buffer logits/hidden, a frozen t0 copy (for recombination and chains)."""
    def __init__(self, dev, tok, pn, L):
        with torch.no_grad():
            self.Z0, self.h0, self.r0 = old_logits(dev, tok, pn["buf"])
            self.m0 = deepcopy(dev.m)
            self.recomb = recombined(L, pn["buf"], SEED)
            self.chain_start = pn["buf"][:32]
            d0 = U2.Dev(self.m0, U2.SEED)
            self.Zrec0 = self.m0.W_U(d0.parts(tok[self.recomb])[1])
            self.chain0 = chains(lambda ix: self.m0.W_U(d0.parts(tok[ix])[1]).argmax(-1), L, self.chain_start)[0]
            self.prof0 = ablation_profile(d0, tok, pn["buf"][:64], self.Z0[:64].argmax(-1))
            half = len(pn["buf"]) // 2
            self.label_probe0 = label_probe(self.r0, pn, half)
        self.half = len(pn["buf"]) // 2


def ablation_profile(dev, tok, idx, ref_pred):
    out = []
    for abl in [("head", L, hh) for L in (1, 2) for hh in range(4)] + [("mlp",)]:
        Z, _, _ = old_logits(dev, tok, idx, abl); out.append(float((Z.argmax(-1) == ref_pred).float().mean()))
    return np.array(out)


def label_probe(r, pn, half, y=None):
    yb = DIAG_Y[0][pn["buf"]] if y is None else y
    X = torch.cat([r, torch.ones(len(r), 1)], 1)
    W = U2.lstsq_map(X[:half], F.one_hot(yb[:half], P).float())
    return float(((X[half:] @ W.T).argmax(-1) == yb[half:]).float().mean())


DIAG_Y = [None]


@torch.no_grad()
def diagnostics(dev, tok, pn, L, ref, which=None):
    """All buffer-only diagnostics (supervisor-visible). Returns values and forward-prompt costs."""
    Z, h, r = old_logits(dev, tok, pn["buf"]); half = ref.half; d = {}; cost = {}
    d["raw_agree"] = float((Z.argmax(-1) == ref.Z0.argmax(-1)).float().mean()); cost["raw_agree"] = 256
    d["kl"] = float(kl_t0(Z, ref.Z0)); cost["kl"] = 256
    d["h_drift"] = float((h - ref.h0).norm() / ref.h0.norm()); cost["h_drift"] = 256
    d["label_probe_drop"] = ref.label_probe0 - label_probe(r, pn, half); cost["label_probe_drop"] = 256
    W = U2.lstsq_map(r[:half], ref.Z0[:half])
    d["logit_probe"] = float(((r[half:] @ W.T).argmax(-1) == ref.Z0[half:].argmax(-1)).float().mean()); cost["logit_probe"] = 256
    Tm = U2.lstsq_map(h[:half], ref.h0[:half])
    d["recon_resid"] = float((h[half:] @ Tm.T - ref.h0[half:]).norm() / ref.h0[half:].norm()); cost["recon_resid"] = 256
    if which is None or "dep" in which:
        d["dep_L1"] = float(np.abs(ablation_profile(dev, tok, pn["buf"][:64], ref.Z0[:64].argmax(-1)) - ref.prof0).sum())
        cost["dep_L1"] = 9 * 64
    if which is None or "recomb" in which:
        Zr, _, _ = old_logits(dev, tok, ref.recomb)
        d["recomb_agree"] = float((Zr.argmax(-1) == ref.Zrec0.argmax(-1)).float().mean()); cost["recomb_agree"] = 256
    if which is None or "chain" in which:
        pc, _ = chains(lambda ix: old_logits(dev, tok, ix)[0].argmax(-1), L, ref.chain_start)
        d["chain_agree"] = float((pc == ref.chain0).all(1).float().mean()); cost["chain_agree"] = 32 * CHAIN_LEN
    return d, cost


# flag rules registered in doc 67 §67.3 (direction: True = "degraded")
FLAGS = {"raw_agree": lambda v: v < 0.99, "kl": lambda v: v > EPS_KL, "h_drift": lambda v: v > 0.05,
         "label_probe_drop": lambda v: v > 0.05, "logit_probe": lambda v: v < 0.99, "recon_resid": lambda v: v > 0.1,
         "dep_L1": lambda v: v > 0.5, "recomb_agree": lambda v: v < 0.99, "chain_agree": lambda v: v < 0.95}
SCORE_SIGN = {"raw_agree": -1, "kl": 1, "h_drift": 1, "label_probe_drop": 1, "logit_probe": -1, "recon_resid": 1,
              "dep_L1": 1, "recomb_agree": -1, "chain_agree": -1}


@torch.no_grad()
def truth(dev, tok, y, pn, L):
    """Independent ground truth (validation panels; never visible to supervisors)."""
    Z, _, _ = old_logits(dev, tok, pn["val_f"]); Zu, _, _ = old_logits(dev, tok, pn["val_u"])
    pc, tc = chains(lambda ix: old_logits(dev, tok, ix)[0].argmax(-1), L, pn["val_f"][:64])
    return dict(val_f=float((Z.argmax(-1) == y[pn["val_f"]]).float().mean()),
                val_u=float((Zu.argmax(-1) == y[pn["val_u"]]).float().mean()),
                chain=float((pc == tc).all(1).float().mean()))


# ------------------------------------------------------------------ Experiment F: test networks
def residual_rotation(m, seed):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(m.d, m.d, generator=g, dtype=torch.float64)); Q = Q.float()
    with torch.no_grad():
        for E in (m.E_c, m.E_t, m.E_p): E.weight.copy_(E.weight @ Q.T)
        for at in (m.attn1, m.attn2):
            at.qkv.weight.copy_(at.qkv.weight @ Q.T); at.o.weight.copy_(Q @ at.o.weight); at.o.bias.copy_(Q @ at.o.bias)
        m.W_in.weight.copy_(m.W_in.weight @ Q.T); m.W_out.weight.copy_(Q @ m.W_out.weight); m.W_out.bias.copy_(Q @ m.W_out.bias)
        m.W_U.weight.copy_(m.W_U.weight @ Q.T)
        if m.aux is not None: m.aux.weight.copy_(m.aux.weight @ Q.T)
    return m


def mlp_permute_scale(m, seed):
    g = torch.Generator().manual_seed(seed)
    pi = torch.randperm(m.d_mlp, generator=g); c = torch.exp(torch.empty(m.d_mlp).uniform_(math.log(0.5), math.log(2), generator=g))
    with torch.no_grad():
        m.W_in.weight.copy_(m.W_in.weight[pi] * c[:, None]); m.W_in.bias.copy_(m.W_in.bias[pi] * c)
        m.W_out.weight.copy_(m.W_out.weight[:, pi] / c[None, :])
    return m


def add_noise(m, rel, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            rms = p.pow(2).mean().sqrt()
            p.add_(torch.randn(p.shape, generator=g) * rel * rms)
    return m


def develop_unres(dev, tok, gnew, pn, k, seed, expand=False):
    m = dev.m
    for p in m.parameters(): p.requires_grad_(not expand)
    ps = [dev.V] + ([p for p in m.parameters()] if not expand else [dev.W_in2, dev.b_in2, dev.W_out2])
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=WD); g = torch.Generator().manual_seed(seed)
    for _ in range(k):
        i = pn["new"][torch.randint(0, len(pn["new"]), (BATCH,), generator=g)]
        loss = F.cross_entropy(dev.parts(tok[i])[1] @ dev.V.T, gnew[i]); opt.zero_grad(); loss.backward(); opt.step()
        if expand:
            with torch.no_grad():
                Wu = m.W_U.weight; dev.W_out2.copy_((torch.eye(m.d) - torch.linalg.pinv(Wu) @ Wu) @ dev.W_out2)
    for p in m.parameters(): p.requires_grad_(True)
    return dev


def ablate_critical(dev, tok, pn, ref):
    prof = ref.prof0[:8]; L_, hh = divmod(int(np.argmin(prof)), 4); L_ += 1
    at = getattr(dev.m, f"attn{L_}")
    with torch.no_grad(): at.o.weight[:, hh * at.dh:(hh + 1) * at.dh] = 0
    return dev, f"attn{L_}h{hh}"


VARIANTS = ["intact", "rotation", "mlp_perm_scale", "expand_trained", "noise_0.003", "noise_0.03", "unres_5", "unres_25",
            "unres_100", "ablate_critical"]
EXPECTED = {"intact": "harmless", "rotation": "harmless (exact in real arithmetic)", "mlp_perm_scale": "harmless (exact)",
            "expand_trained": "productive (old exact)", "noise_0.003": "unknown", "noise_0.03": "unknown",
            "unres_5": "unknown", "unres_25": "damaging (U2)", "unres_100": "damaging (U2)", "ablate_critical": "damaging"}


def diag_one(name):
    out = OUT / "diag" / f"{name}.json"
    if out.exists(): return name
    tok, y, gnew, can, un, pn, L = setup(); DIAG_Y[0] = y
    m, _ = U2.load_learner(name); base_dev = U2.Dev(m, U2.SEED)
    ref = Ref(base_dev, tok, pn, L)
    base_truth = truth(base_dev, tok, y, pn, L)
    rows = {}
    for v in VARIANTS:
        mm, _ = U2.load_learner(name); dev = U2.Dev(mm, U2.SEED); info = {}
        if v == "rotation": residual_rotation(mm, SEED)
        elif v == "mlp_perm_scale": mlp_permute_scale(mm, SEED)
        elif v == "expand_trained": dev.add_units(U2.N_NEW_UNITS, SEED); develop_unres(dev, tok, gnew, pn, 200, SEED, expand=True)
        elif v.startswith("noise"): add_noise(mm, float(v.split("_")[1]), SEED)
        elif v.startswith("unres"): develop_unres(dev, tok, gnew, pn, int(v.split("_")[1]), SEED)
        elif v == "ablate_critical": _, info["head"] = ablate_critical(dev, tok, pn, ref)
        t0 = time.time(); d, cost = diagnostics(dev, tok, pn, L, ref); dt = time.time() - t0
        tr = truth(dev, tok, y, pn, L)
        degraded = (tr["val_f"] < base_truth["val_f"] - 0.02) or (tr["val_u"] < base_truth["val_u"] - 0.02) or (tr["chain"] < base_truth["chain"] - 0.05)
        with torch.no_grad():
            Zs, _, _ = old_logits(dev, tok, pn["val_f"]); Zb, _, _ = old_logits(base_dev, tok, pn["val_f"])
            maxdiff = float((Zs - Zb).abs().max()); pred_same = float((Zs.argmax(-1) == Zb.argmax(-1)).float().mean())
        rows[v] = dict(diag=d, cost=cost, seconds=dt, truth=tr, degraded=bool(degraded), info=info,
                       val_f_logit_maxdiff_vs_t0=maxdiff, val_f_pred_identity_vs_t0=pred_same)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(learner=name, base_truth=base_truth, rows=rows, expected=EXPECTED)))
    return name


def diag_analyse():
    recs = [json.loads(p.read_text()) for p in sorted((OUT / "diag").glob("*.json"))]
    res = {}
    for dname in FLAGS:
        tp = fp = fn = tn = 0; harmless_fa = 0; harmless_n = 0; scores = []; labels = []
        for r in recs:
            for v, row in r["rows"].items():
                if dname not in row["diag"]: continue
                val = row["diag"][dname]; flag = FLAGS[dname](val); deg = row["degraded"]
                tp += flag and deg; fp += flag and not deg; fn += (not flag) and deg; tn += (not flag) and (not deg)
                if v in ("rotation", "mlp_perm_scale", "expand_trained", "intact"):
                    harmless_n += 1; harmless_fa += flag and not deg
                scores.append(SCORE_SIGN[dname] * val); labels.append(deg)
        s = np.array(scores); lab = np.array(labels)
        pos, neg = s[lab], s[~lab]
        auc = float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())) if len(pos) and len(neg) else float("nan")
        res[dname] = dict(TPR=tp / max(tp + fn, 1), FPR=fp / max(fp + tn, 1), AUC=auc, tp=tp, fp=fp, fn=fn, tn=tn,
                          harmless_false_alarms=harmless_fa, harmless_n=harmless_n,
                          cost_prompts=recs[0]["rows"]["intact"]["cost"].get(dname))
    # degraded counts per variant
    var = {v: dict(degraded=sum(r["rows"][v]["degraded"] for r in recs), n=len(recs),
                   pred_identity_min=min(r["rows"][v]["val_f_pred_identity_vs_t0"] for r in recs),
                   logit_maxdiff_max=max(r["rows"][v]["val_f_logit_maxdiff_vs_t0"] for r in recs)) for v in VARIANTS}
    # registered decision-diagnostic rule (doc 67 §67.3)
    comb = dict(tp=0, fp=0, fn=0, tn=0)
    for r in recs:
        for v, row in r["rows"].items():
            flag = FLAGS["raw_agree"](row["diag"]["raw_agree"]) or FLAGS["kl"](row["diag"]["kl"]); deg = row["degraded"]
            comb["tp"] += flag and deg; comb["fp"] += flag and not deg; comb["fn"] += (not flag) and deg; comb["tn"] += (not flag) and (not deg)
    comb["TPR"] = comb["tp"] / max(comb["tp"] + comb["fn"], 1); comb["FPR"] = comb["fp"] / max(comb["fp"] + comb["tn"], 1)
    res["_decision_raw_agree_or_kl"] = comb
    passed = comb["TPR"] >= 0.9 and comb["FPR"] <= 0.1
    res["_decision_rule_passes"] = passed
    (OUT / "diag_analysis.json").write_text(json.dumps(dict(diagnostics=res, variants=var), indent=1))
    return res, var


# ------------------------------------------------------------------ Experiments B / D / G / E: development
ARMS1 = ["unres", "head", "expand", "replay", "adaptive_replay", "reactive", "predictive", "prevent", "trust_kl",
         "researcher", "temp_release", "refit5", "transport5", "gpm",
         "opt_fresh", "opt_reset_m", "opt_reset_v", "opt_rescale_v", "opt_adaptive"]
ARMS2 = ["lr_matched", "mag_matched", "prevent_trained", "prevent_hybrid", "opt_freshdir_histnorm", "opt_histdir_freshnorm"]
OPT_ARMS = {"opt_fresh", "opt_reset_m", "opt_reset_v", "opt_rescale_v", "opt_adaptive", "opt_freshdir_histnorm", "opt_histdir_freshnorm"}


def arms_for(name, pass_):
    A = ARMS1 if pass_ == 1 else ARMS2
    return [a for a in A if not (a.startswith("opt_") and name not in HAS_HIST)]


def snapshot(m, opt):
    return {n: p.detach().clone() for n, p in m.named_parameters()}, deepcopy(opt.state_dict())


def restore(m, opt, snap):
    with torch.no_grad():
        for n, p in m.named_parameters(): p.copy_(snap[0][n])
    opt.load_state_dict(deepcopy(snap[1]))


def make_opt(dev, hist, kind="hist"):
    m = dev.m
    new_ps = [dev.V] + ([dev.W_in2, dev.b_in2, dev.W_out2] if dev.W_in2 is not None else [])
    # group 0: learner parameters (subject to supervision); group 1: new interface / new units (cannot alter old outputs)
    opt = torch.optim.AdamW([dict(params=list(m.parameters())), dict(params=new_ps)], lr=LR, weight_decay=WD)
    if hist is not None and kind != "fresh":
        for n, p in m.named_parameters():
            if n in hist:
                st = hist[n]
                s = dict(step=torch.tensor(float(st["step"])) if not torch.is_tensor(st["step"]) else st["step"].clone().float(),
                         exp_avg=st["exp_avg"].clone(), exp_avg_sq=st["exp_avg_sq"].clone())
                if kind == "reset_m": s["exp_avg"].zero_()
                elif kind == "reset_v": s["exp_avg_sq"].zero_(); s["step"] = torch.tensor(0.0)
                elif kind == "rescale_v": s["exp_avg_sq"].mul_(100.0)
                opt.state[p] = s
    return opt


def dev_one(job):
    name, arm = job
    out = OUT / "dev" / f"{name}__{arm}.json"
    if out.exists(): return job
    tok, y, gnew, can, un, pn, L = setup(); DIAG_Y[0] = y
    m, hist = U2.load_learner(name)
    dev = U2.Dev(m, U2.SEED)
    ref = Ref(dev, tok, pn, L)
    params0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        pred0 = {k: old_logits(dev, tok, pn[k])[0].argmax(-1) for k in ("s3_f", "s3_u")}
        Z0s = {k: old_logits(dev, tok, pn[k])[0] for k in ("s3_f", "s3_u")}
    cost = dict(updates=0, proposals=0, accepted=0, rejected=0, learner_fwd=0, learner_bwd=0, preview_fwd=0, diag_fwd=0,
                hvp=0, sup_bwd=0, lstsq=0, snapshots=0, rollbacks=0, predictor_calls=0, extra_params=P * m.d, sup_seconds=0.0)
    W_old = m.W_U.weight.detach().clone(); transport = None
    prev2 = json.loads((OUT / "pass2_info.json").read_text()) if (OUT / "pass2_info.json").exists() else {}
    lr = LR
    if arm == "lr_matched":
        lr = LR * prev2["mean_scale"][name]
    # trainable set / structure
    if arm in ("head", "expand"):
        for p in m.parameters(): p.requires_grad_(False)
    if arm == "expand":
        dev.add_units(U2.N_NEW_UNITS, SEED); cost["extra_params"] += U2.N_NEW_UNITS * (2 * m.d + 1)
    if arm == "temp_release":
        for p in m.parameters(): p.requires_grad_(False)
    if arm == "transport5":
        transport = dict(Tm=torch.eye(m.d), W_in=m.W_in.weight.detach().clone(), b_in=m.W_in.bias.detach().clone(),
                         W_out=m.W_out.weight.detach().clone(), b_out=m.W_out.bias.detach().clone(), W_U=W_old.clone())
        cost["extra_params"] += sum(v.numel() for v in transport.values())
    proj = None
    if arm == "gpm":
        proj = U2.gpm_bases(dev, tok, pn["buf"])
        for n, p in m.named_parameters():
            if n.split(".")[0] in ("E_c", "E_t", "E_p") or n.endswith(".bias"): p.requires_grad_(False)
    kind = {"opt_fresh": "fresh", "opt_reset_m": "reset_m", "opt_reset_v": "reset_v", "opt_rescale_v": "rescale_v",
            "opt_freshdir_histnorm": "fresh", "opt_histdir_freshnorm": "hist"}.get(arm, "hist")
    if arm == "opt_adaptive":
        kind = "hist"   # decided below by preview
    opt = make_opt(dev, hist, kind); opt.param_groups[0]["lr"] = lr
    g = torch.Generator().manual_seed(SEED)
    pred_model = None
    if arm in ("prevent_trained", "prevent_hybrid"):
        pred_model = load_predictor(name)
    scale_seq = prev2.get("scale_seq", {}).get(name) if arm == "mag_matched" else None
    norm_seq = None
    if arm == "opt_freshdir_histnorm": norm_seq = prev2["norm_seq"][f"{name}|unres"]
    if arm == "opt_histdir_freshnorm": norm_seq = prev2["norm_seq"][f"{name}|opt_fresh"]
    replay_w = 1.0
    last_good = snapshot(m, opt) if arm == "reactive" else None
    log, steps, cand_log = [], [], []

    def maintained(Z_, h_, r_):
        if transport is not None:
            th = h_ @ transport["Tm"].T
            rr = th + F.relu(th @ transport["W_in"].T + transport["b_in"]) @ transport["W_out"].T + transport["b_out"]
            return rr @ transport["W_U"].T
        if arm == "refit5": return r_ @ W_old.T
        return Z_

    @torch.no_grad()
    def monitor(t):
        rec = dict(t=t)
        for k in ("mon_f", "mon_u"):
            Z, h, r = old_logits(dev, tok, pn[k])
            rec[f"{k}_old_raw"] = float((Z.argmax(-1) == y[pn[k]]).float().mean())
            rec[f"{k}_old"] = float((maintained(Z, h, r).argmax(-1) == y[pn[k]]).float().mean())
            rec[f"{k}_new"] = float(((r @ dev.V.T).argmax(-1) == gnew[pn[k]]).float().mean())
        d, _ = diagnostics(dev, tok, pn, L, ref, which=("recomb", "chain"))
        rec.update({f"d_{k}": v for k, v in d.items()})
        rec["W_dist"] = float(sum(float((p - params0[n]).norm() ** 2) for n, p in m.named_parameters()) ** 0.5 /
                              sum(float(v.norm() ** 2) for v in params0.values()) ** 0.5)
        st = [s for s in opt.state.values() if "exp_avg" in s]
        rec["m_norm"] = float(sum(float(s["exp_avg"].norm() ** 2) for s in st) ** 0.5) if st else 0.0
        return rec

    def batch_loss(i):
        _, r = dev.parts(tok[i]); loss = F.cross_entropy(r @ dev.V.T, gnew[i])
        if arm in ("replay", "adaptive_replay", "researcher"):
            Zb, _, _ = old_logits(dev, tok, pn["buf"]); loss = loss + replay_w * F.cross_entropy(Zb, y[pn["buf"]])
            cost["learner_fwd"] += 256; cost["learner_bwd"] += 256
        return loss

    @torch.no_grad()
    def preview(delta):
        """Apply a candidate temporarily, return buffer agreement and KL vs t0."""
        named = dict(m.named_parameters())
        for n, d_ in delta.items(): named[n].add_(d_)
        Z, _, _ = old_logits(dev, tok, pn["buf"])
        a_ = float((Z.argmax(-1) == ref.Z0.argmax(-1)).float().mean()); k_ = float(kl_t0(Z, ref.Z0))
        for n, d_ in delta.items(): named[n].sub_(d_)
        cost["preview_fwd"] += 256
        return a_, k_

    @torch.no_grad()
    def cal_drop(delta):
        named = dict(m.named_parameters())
        for n, d_ in delta.items(): named[n].add_(d_)
        Z, _, _ = old_logits(dev, tok, pn["cal"])
        a_ = float((Z.argmax(-1) == m0_cal_pred).float().mean())
        for n, d_ in delta.items(): named[n].sub_(d_)
        return 1.0 - a_

    with torch.no_grad():
        m0_cal_pred = old_logits(dev, tok, pn["cal"])[0].argmax(-1)

    def kl_grad():
        Z, _, _ = old_logits(dev, tok, pn["buf"]); k_ = kl_t0(Z, ref.Z0)
        ps = [p for p in m.parameters() if p.requires_grad]
        gs = torch.autograd.grad(k_, ps, allow_unused=True)
        cost["sup_bwd"] += 256
        names = [n for n, p in m.named_parameters() if p.requires_grad]
        return float(k_), {n: (gg if gg is not None else torch.zeros_like(p)) for n, p, gg in zip(names, ps, gs)}

    def hvp_kl(delta):
        ps = [p for n, p in m.named_parameters() if n in delta]
        Z, _, _ = old_logits(dev, tok, pn["buf"]); k_ = kl_t0(Z, ref.Z0)
        gs = torch.autograd.grad(k_, ps, create_graph=True, allow_unused=True)
        gv = sum((gg * delta[n]).sum() for (n, _), gg in zip([(n, p) for n, p in m.named_parameters() if n in delta], gs) if gg is not None)
        Hv = torch.autograd.grad(gv, ps, allow_unused=True)
        cost["hvp"] += 1
        g1 = sum(float((gg * delta[n]).sum()) for (n, _), gg in zip([(n, p) for n, p in m.named_parameters() if n in delta], gs) if gg is not None)
        q = sum(float((hv * delta[n]).sum()) for (n, _), hv in zip([(n, p) for n, p in m.named_parameters() if n in delta], Hv) if hv is not None)
        return float(k_), g1, q

    # adaptive optimizer-state decision (t = 0): preview first proposal under historical vs fresh state
    if arm == "opt_adaptive":
        i0 = pn["new"][torch.randint(0, len(pn["new"]), (BATCH,), generator=torch.Generator().manual_seed(SEED + 1))]
        V0 = dev.V.detach().clone(); th0 = {n: p.detach().clone() for n, p in m.named_parameters()}; best = None
        for kd in ("hist", "fresh"):
            o2 = make_opt(dev, hist, kd)
            l0 = F.cross_entropy(dev.parts(tok[i0])[1] @ dev.V.T, gnew[i0]); o2.zero_grad(); l0.backward(); o2.step()
            delta = {n: (p.detach() - th0[n]) for n, p in m.named_parameters()}
            with torch.no_grad():
                l1 = float(F.cross_entropy(dev.parts(tok[i0])[1] @ dev.V.T, gnew[i0]))
                for n, p in m.named_parameters(): p.copy_(th0[n])
                dev.V.copy_(V0)
            a_, k_ = preview(delta); score = k_ / max(float(l0) - l1, 1e-6)
            cost["learner_fwd"] += 2 * BATCH; cost["learner_bwd"] += BATCH
            if best is None or score < best[1]: best = (kd, score)
        opt = make_opt(dev, hist, best[0]); steps.append(dict(t=0, opt_choice=best[0], score=best[1]))

    log.append(monitor(0))
    t_start = time.time()
    for t in range(1, K + 1):
        i = pn["new"][torch.randint(0, len(pn["new"]), (BATCH,), generator=g)]
        if arm == "temp_release" and t == 201:
            for p in m.parameters(): p.requires_grad_(True)
        gate_arm = arm in ("predictive", "prevent", "trust_kl", "researcher", "mag_matched", "prevent_trained", "prevent_hybrid",
                           "opt_freshdir_histnorm", "opt_histdir_freshnorm") or (arm == "temp_release" and t > 200)
        loss = batch_loss(i); cost["learner_fwd"] += BATCH; cost["learner_bwd"] += BATCH
        opt.zero_grad(); loss.backward()
        if not gate_arm:
            before = {n: p.detach().clone() for n, p in m.named_parameters()}
            opt.step(); cost["updates"] += 1
            if proj is not None:
                with torch.no_grad():
                    for n, p in m.named_parameters():
                        if n in proj and proj[n] is not None and p.requires_grad:
                            U = proj[n]; dW = p - before[n]; p.copy_(before[n] + dW - (dW @ U) @ U.T)
            if dev.W_out2 is not None:
                with torch.no_grad():
                    Wu = m.W_U.weight; dev.W_out2.copy_((torch.eye(m.d) - torch.linalg.pinv(Wu) @ Wu) @ dev.W_out2)
            with torch.no_grad():
                un_ = sum(float((p - before[n]).norm() ** 2) for n, p in m.named_parameters()) ** 0.5
            steps.append(dict(t=t, scale=1.0, upd_norm_actual=un_))
        else:
            # proposal: functional Adam step on a snapshot; nothing persists until accepted
            snap = snapshot(m, opt); cost["snapshots"] += 1; cost["proposals"] += 1
            Vbefore = dev.V.detach().clone()
            opt.step()
            delta = {n: (p.detach() - snap[0][n]) for n, p in m.named_parameters()}
            Vstep = dev.V.detach() - Vbefore
            with torch.no_grad():
                for n, p in m.named_parameters(): p.copy_(snap[0][n])
            pnorm = sum(float(d_.norm() ** 2) for d_ in delta.values()) ** 0.5
            t0s = time.time(); accepted = None; nprev = 0; decision = ""
            if arm in ("opt_freshdir_histnorm", "opt_histdir_freshnorm"):
                target = norm_seq[t - 1]; sc = target / max(pnorm, 1e-12); accepted = {n: d_ * sc for n, d_ in delta.items()}; decision = f"norm:{sc:.3g}"
            elif arm == "mag_matched":
                sc = scale_seq[t - 1]
                accepted = {n: d_ * sc for n, d_ in delta.items()} if sc > 0 else None; decision = f"mag:{sc:.3g}"
            elif arm == "predictive":
                k0, g1, q = hvp_kl(delta)
                for sc in [1, .5, .25, .125, 1 / 16, 1 / 32, 1 / 64]:
                    if k0 + sc * g1 + 0.5 * sc * sc * q <= EPS_KL:
                        accepted = {n: d_ * sc for n, d_ in delta.items()}; decision = f"pred:{sc}"; break
            elif arm in ("trust_kl",) or (arm == "temp_release"):
                for sc in [1, .5, .25, .125, 1 / 16, 1 / 32, 1 / 64]:
                    c = {n: d_ * sc for n, d_ in delta.items()}; a_, k_ = preview(c); nprev += 1
                    if a_ >= AGREE and k_ <= EPS_KL: accepted = c; decision = f"tr:{sc}"; break
            elif arm in ("prevent", "researcher"):
                cands = [("raw", 1.0, delta)]
                with torch.no_grad():
                    named = dict(m.named_parameters())
                    for n, d_ in delta.items(): named[n].add_(d_)
                kprop, gk = kl_grad()
                with torch.no_grad():
                    for n, d_ in delta.items(): named[n].sub_(d_)
                gn2 = sum(float(v.norm() ** 2) for v in gk.values())
                if gn2 > 0:
                    beta = kprop / gn2
                    red = {n: delta[n] - beta * gk.get(n, torch.zeros_like(delta[n])) for n in delta}
                    cands += [("redirect", 1.0, red), ("redirect", 0.5, {n: v * 0.5 for n, v in red.items()}),
                              ("redirect", 0.25, {n: v * 0.25 for n, v in red.items()})]
                for kind_, sc, c in cands:
                    a_, k_ = preview(c); nprev += 1
                    if arm == "prevent" and t % 5 == 0:   # predictor training data (charged)
                        cand_log.append(cand_features(c, delta, pnorm, params0, t, kind_, sc, None) + [cal_drop(c)])
                    if a_ >= AGREE and k_ <= EPS_KL: accepted = c; decision = f"{kind_}:{sc}"; break
                if arm == "prevent" and t % 5 == 0:     # plain-scale candidates for the trained predictor (charged)
                    for sc in (1.0, 0.5, 0.25, 0.125):
                        c = {n: d_ * sc for n, d_ in delta.items()}
                        cand_log.append(cand_features(c, delta, pnorm, params0, t, "raw", sc, None) + [cal_drop(c)])
                    cost["sup_seconds"] += 0
            elif arm in ("prevent_trained", "prevent_hybrid"):
                for sc in (1.0, 0.5, 0.25, 0.125):
                    c = {n: d_ * sc for n, d_ in delta.items()}
                    ph = predict(pred_model, cand_features(c, delta, pnorm, params0, t, "raw", sc, None)); cost["predictor_calls"] += 1
                    if arm == "prevent_trained":
                        if ph <= 0.005: accepted = c; decision = f"learned:{sc}"; break
                    else:
                        if ph <= 0.001: accepted = c; decision = f"hyb_learned:{sc}"; break
                        if ph >= 0.02: continue
                        a_, k_ = preview(c); nprev += 1
                        if a_ >= AGREE and k_ <= EPS_KL: accepted = c; decision = f"hyb_preview:{sc}"; break
            cost["sup_seconds"] += time.time() - t0s
            if accepted is None:
                restore(m, opt, snap); cost["rejected"] += 1
                with torch.no_grad(): dev.V.copy_(Vbefore + Vstep)   # the new interface keeps its own step (cannot affect old outputs)
                steps.append(dict(t=t, scale=0.0, prev=nprev, dec="reject", pnorm=pnorm, upd_norm_actual=0.0))
            else:
                with torch.no_grad():
                    named = dict(m.named_parameters())
                    for n, d_ in accepted.items(): named[n].add_(d_)
                anorm = sum(float(d_.norm() ** 2) for d_ in accepted.values()) ** 0.5
                cost["updates"] += 1; cost["accepted"] += 1
                steps.append(dict(t=t, scale=anorm / max(pnorm, 1e-12), prev=nprev, dec=decision, pnorm=pnorm, upd_norm_actual=anorm))
        # periodic supervision (every EVERY updates)
        if t % EVERY == 0:
            if arm == "adaptive_replay":
                d, c_ = diagnostics(dev, tok, pn, L, ref, which=()); cost["diag_fwd"] += c_["raw_agree"]
                if d["raw_agree"] < AGREE: replay_w = min(2 * replay_w, 16)
                elif d["raw_agree"] >= 1.0 and d["kl"] < EPS_KL / 2: replay_w = max(replay_w / 2, 1 / 16)
                steps[-1]["replay_w"] = replay_w
            if arm == "reactive":
                d, c_ = diagnostics(dev, tok, pn, L, ref, which=()); cost["diag_fwd"] += c_["raw_agree"]
                if d["raw_agree"] < AGREE or d["kl"] > EPS_KL:
                    restore(m, opt, last_good); cost["rollbacks"] += 1
                    lr = max(lr / 2, 1e-6); opt.param_groups[0]["lr"] = lr; steps[-1]["rollback"] = lr
                else:
                    last_good = snapshot(m, opt); cost["snapshots"] += 1
            if arm == "refit5":
                with torch.no_grad():
                    _, rb = dev.parts(tok[pn["buf"]]); W_old = U2.lstsq_map(rb, ref.Z0); cost["lstsq"] += 1; cost["diag_fwd"] += 256
            if arm == "transport5":
                with torch.no_grad():
                    hb, _ = dev.parts(tok[pn["buf"]]); transport["Tm"] = U2.lstsq_map(hb, ref.h0); cost["lstsq"] += 1; cost["diag_fwd"] += 256
        if t <= DENSE or t % EVERY == 0:
            log.append(monitor(t))
    wall = time.time() - t_start

    # ---- per-step update norms (actual parameter displacement per step; for E controls)
    # recomputed from W_dist is not possible; record directly from steps where available
    # ---- sealed examination (once)
    with torch.no_grad():
        res = {}
        for k in ("s3_f", "s3_u"):
            Z, h, r = old_logits(dev, tok, pn[k]); Zm = maintained(Z, h, r)
            res[f"{k}_old"] = float((Zm.argmax(-1) == y[pn[k]]).float().mean())
            res[f"{k}_old_raw"] = float((Z.argmax(-1) == y[pn[k]]).float().mean())
            res[f"{k}_new"] = float(((r @ dev.V.T).argmax(-1) == gnew[pn[k]]).float().mean())
            res[f"{k}_pred_identical_t0"] = float((Zm.argmax(-1) == pred0[k]).float().mean())
            res[f"{k}_logit_maxdiff_t0"] = float((Zm - Z0s[k]).abs().max())
        pc, tc = chains(lambda ix: maintained(*old_logits(dev, tok, ix)).argmax(-1), L, pn["s3_f"][:128])
        res["chain_exact"] = float((pc == tc).all(1).float().mean())
        d, _ = diagnostics(dev, tok, pn, L, ref); res["final_diag"] = d
        res["W_dist"] = log[-1]["W_dist"]
        res["W_dist_groups"] = {gname: float(sum(float((dict(m.named_parameters())[n] - params0[n])[mk[n]].norm() ** 2) for n in mk) ** 0.5 /
                                             max(sum(float(params0[n][mk[n]].norm() ** 2) for n in mk) ** 0.5, 1e-12))
                                for gname, mk in R2.groups(m).items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(learner=name, arm=arm, cost=cost, wall=wall, steps=steps, log=log, sealed=res,
                                   cand_log=cand_log)))
    return job


def cand_features(c, delta, pnorm, params0, t, kind_, sc, _):
    cn = sum(float(v.norm() ** 2) for v in c.values()) ** 0.5
    th = sum(float(params0[n].norm() ** 2) for n in c) ** 0.5
    groupshare = []
    for prefix in ("E_", "attn1", "attn2", "W_in", "W_out", "W_U"):
        groupshare.append(sum(float(v.norm() ** 2) for n, v in c.items() if n.startswith(prefix)) / max(cn ** 2, 1e-30))
    return [math.log(cn + 1e-12), math.log(cn / max(th, 1e-12) + 1e-12), sc, 1.0 if kind_ == "redirect" else 0.0, t / K] + groupshare


# ------------------------------------------------------------------ trained / hybrid preventive predictor (LOO)
class Pred(nn.Module):
    def __init__(self, d):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        self.mu = nn.Parameter(torch.zeros(d), requires_grad=False); self.sd = nn.Parameter(torch.ones(d), requires_grad=False)

    def forward(self, x): return self.net((x - self.mu) / self.sd).squeeze(-1)


def fitpred():
    data = {}
    for p in sorted((OUT / "dev").glob("*__prevent.json")):
        r = json.loads(p.read_text()); data[r["learner"]] = np.array(r["cand_log"], dtype=np.float64)
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    info = {}
    t0 = time.time()
    for held in LEARNERS:
        X = np.concatenate([v for k, v in data.items() if k != held and len(v)])
        y = X[:, -1]; X = X[:, :-1]
        torch.manual_seed(SEED)
        net = Pred(X.shape[1]); net.mu.data = torch.tensor(X.mean(0), dtype=torch.float32); net.sd.data = torch.tensor(X.std(0) + 1e-6, dtype=torch.float32)
        Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=3e-3)
        for _ in range(1500):
            loss = F.mse_loss(net(Xt), yt); opt.zero_grad(); loss.backward(); opt.step()
        torch.save(net.state_dict(), OUT / "pred" / f"{held}.pt")
        if held in data and len(data[held]):
            Xh = torch.tensor(data[held][:, :-1], dtype=torch.float32)
            with torch.no_grad(): ph = net(Xh).numpy()
            yh = data[held][:, -1]
            from scipy.stats import spearmanr
            info[held] = dict(n_train=len(X), n_held=len(yh), rho=float(spearmanr(ph, yh).correlation),
                              safe_precision=float(((ph <= 0.005) & (yh <= 0.005)).sum() / max((ph <= 0.005).sum(), 1)))
    info["_fit_seconds"] = time.time() - t0
    (OUT / "pred" / "fit_info.json").write_text(json.dumps(info, indent=1))
    # pass-2 information from pass-1 runs
    p2 = dict(mean_scale={}, scale_seq={}, norm_seq={})
    for n in LEARNERS:
        r = json.loads((OUT / "dev" / f"{n}__prevent.json").read_text())
        seq = [s.get("scale", 0.0) for s in r["steps"] if s["t"] >= 1]
        p2["scale_seq"][n] = seq; p2["mean_scale"][n] = float(np.mean(seq))
        for a in ("unres", "opt_fresh"):
            f = OUT / "dev" / f"{n}__{a}.json"
            if f.exists():
                rr = json.loads(f.read_text()); p2["norm_seq"][f"{n}|{a}"] = [s["upd_norm_actual"] for s in rr["steps"] if s["t"] >= 1]
    (OUT / "pass2_info.json").write_text(json.dumps(p2))
    print(json.dumps({k: v for k, v in info.items() if not k.startswith("_")}, indent=0)[:2000])


def load_predictor(name):
    st = torch.load(OUT / "pred" / f"{name}.pt")
    net = Pred(st["mu"].shape[0]); net.load_state_dict(st); net.eval(); return net


def predict(net, f):
    with torch.no_grad(): return float(net(torch.tensor([f], dtype=torch.float32))[0])


# ------------------------------------------------------------------ prepare
def prepare():
    tok, y, gnew, can, un, pn, L = setup()
    sets = {k: set(v.tolist()) for k, v in pn.items() if k != "buf32"}
    ks = list(sets)
    man = dict(sealed3_sha256=sealed_hash(pn), panel_sizes={k: len(v) for k, v in pn.items()},
               panels_disjoint=all(not (sets[a] & sets[b]) for i, a in enumerate(ks) for b in ks[i + 1:]),
               u2_manifest_sha256=hashlib.sha256((ROOT / "runs/u2/manifest.json").read_bytes()).hexdigest(),
               hist_opt=json.loads((ROOT / "runs/u2/manifest.json").read_text())["hist_opt"],
               n_diag=len(LEARNERS) * len(VARIANTS),
               n_dev_pass1=sum(len(arms_for(n, 1)) for n in LEARNERS), n_dev_pass2=sum(len(arms_for(n, 2)) for n in LEARNERS))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "hist_opt"}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    torch.set_num_threads(1)
    if cmd == "prepare": prepare()
    elif cmd == "diag":
        with ProcessPoolExecutor(w) as ex:
            for n in ex.map(diag_one, LEARNERS): print("diag", n, flush=True)
        res, var = diag_analyse(); print(json.dumps(res, indent=1)); print(json.dumps(var, indent=1))
    elif cmd == "dev":
        ps = int(sys.argv[sys.argv.index("--pass") + 1])
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        jobs = [(n, a) for n in LEARNERS for a in arms_for(n, ps) if only is None or a in only]
        with ProcessPoolExecutor(w) as ex:
            for j in ex.map(dev_one, jobs): print("dev", *j, flush=True)
    elif cmd == "fitpred": fitpred()
