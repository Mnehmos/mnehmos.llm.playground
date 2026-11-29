"""Universal-10 Stage 2 (doc 69 §69.8): persistent developmental lineages.

One primary lineage (actual T_mass_only_307 with its historical AdamW state) and two secondary lineages (H_6301, P_C)
acquire a curriculum of new mathematical functions, each on its own interface, in sequence. At every stage, isolated
comparison BRANCHES are developed from the committed state; a registered commit rule using only training/development
data chooses one (or abstains). The committed learner, its optimizer state and the lineage record are saved with hashes.
Every stage is examined on the complete domain (old function identity, identity of every earlier acquired function,
new-task accuracy on familiar prompts outside the training pool and on all unseen renderings, chains).

    python -m sci.u10_persist run [--lineage T_mass_only_307]
"""
from __future__ import annotations

import hashlib, json, math, sys, time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sci import u2 as U2  # noqa: E402
from sci import u3 as U3  # noqa: E402
from sci import u10 as U10  # noqa: E402

P = U2.P
OUT = ROOT / "runs/u10/persist"
LINEAGES = ["T_mass_only_307", "H_6301", "P_C"]
TASKS = {"G1": lambda M, A, S: (M * A + S) % P, "G2": lambda M, A, S: (M + A * S) % P,
         "G3": lambda M, A, S: (M * S + A) % P, "G4": lambda M, A, S: ((M - A) * S) % P}
BRANCHES = ["head", "distill", "reclaim", "expand"]          # order = registered economic preference (no growth first)
K = 1000
SEED = 6950


class Learner(nn.Module):
    """Native learner + acquired interfaces + acquired unit blocks (each block: W_in2, b_in2, W_out2)."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.heads = nn.ParameterList(); self.blocks = []; self.used_slots = set()

    def resid(self, tok):
        m = self.m; h = m.resid_pre_mlp(tok, torch.zeros_like(tok))
        r = h + m.W_out(F.relu(m.W_in(h)))
        for (Wi, bi, Wo) in self.blocks: r = r + F.relu(h @ Wi.T + bi) @ Wo.T
        return h, r

    def outputs(self, tok):
        h, r = self.resid(tok)
        return [self.m.W_U(r)] + [r @ V.T for V in self.heads], r


def readout_matrix(L):
    return torch.cat([L.m.W_U.weight] + [V.detach() for V in L.heads], 0)


@torch.no_grad()
def all_outputs(L, tok, idx=None):
    t = tok if idx is None else tok[idx]
    outs = []
    for s in range(0, len(t), 2048):
        o, _ = L.outputs(t[s:s + 2048]); outs.append(o)
    return [torch.cat([o[k] for o in outs]) for k in range(len(outs[0]))]


def develop(L0, opt_state0, hist, branch, tok, target, train_idx, Zref, seed):
    """One isolated branch from the committed state. Returns (learner, opt_state, cost)."""
    L = deepcopy(L0); m = L.m
    g = torch.Generator().manual_seed(seed)
    V = nn.Parameter(torch.randn(P, m.d, generator=g) * 0.02); L.heads.append(V)
    N = tok.shape[0]
    cost = dict(updates=0, fwd=0, bwd=0, obs_queries=0, extra_params=P * m.d)
    for p in m.parameters(): p.requires_grad_(branch == "distill")
    for blk in L.blocks:
        for p in blk: p.requires_grad_(False)
    train_ps = [V]
    dead = []
    if branch == "expand":
        Wi = nn.Parameter(torch.randn(64, m.d, generator=g) / math.sqrt(m.d)); bi = nn.Parameter(torch.zeros(64)); Wo = nn.Parameter(torch.zeros(m.d, 64))
        L.blocks.append((Wi, bi, Wo)); train_ps += [Wi, bi, Wo]; cost["extra_params"] += 64 * (2 * m.d + 1)
    if branch == "reclaim":
        with torch.no_grad():
            h = m.resid_pre_mlp(tok, torch.zeros_like(tok)); z = F.relu(m.W_in(h))
            dead = [j for j in torch.nonzero(z.max(0).values == 0).flatten().tolist() if j not in L.used_slots]
        L.used_slots |= set(dead)
        if dead:
            Wi = nn.Parameter(torch.randn(len(dead), m.d, generator=g) / math.sqrt(m.d)); bi = nn.Parameter(torch.zeros(len(dead)))
            Wo = nn.Parameter(torch.zeros(m.d, len(dead)))
            with torch.no_grad():   # free the dead native units (exactly zero on the domain) and reuse their slots
                m.W_in.weight[dead] = 0; m.W_in.bias[dead] = -1.0; m.W_out.weight[:, dead] = 0
            L.blocks.append((Wi, bi, Wo)); train_ps += [Wi, bi, Wo]
    native = [p for p in m.parameters() if p.requires_grad]
    groups = [dict(params=native)] if native else []
    groups.append(dict(params=train_ps))
    opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=0.01)
    if branch == "distill" and opt_state0 is not None:
        # continue the committed learner's optimizer moments for native parameters
        for (n, p) in m.named_parameters():
            if n in opt_state0: opt.state[p] = deepcopy(opt_state0[n])
    R = readout_matrix(L)[:-P]   # all PREVIOUS readouts (old W_U and earlier acquired heads)
    for t in range(K):
        i = train_idx[torch.randint(0, len(train_idx), (256,), generator=g)]
        outs, _ = L.outputs(tok[i]); loss = F.cross_entropy(outs[-1], target[i])
        cost["fwd"] += 256; cost["bwd"] += 256
        if branch == "distill":
            di = torch.randint(0, N, (256,), generator=g)
            od, _ = L.outputs(tok[di])
            loss = loss + sum(U3.kl_t0(od[k], Zref[k][di]) for k in range(len(Zref)))
            cost["fwd"] += 256; cost["bwd"] += 256; cost["obs_queries"] += 256
        opt.zero_grad(); loss.backward(); opt.step(); cost["updates"] += 1
        if branch in ("expand", "reclaim") and L.blocks and (branch == "expand" or dead):
            with torch.no_grad():
                Wo = L.blocks[-1][2]; Pn = torch.eye(m.d) - torch.linalg.pinv(R) @ R; Wo.copy_(Pn @ Wo)
    for p in m.parameters(): p.requires_grad_(True)
    st = {n: deepcopy(opt.state[p]) for n, p in m.named_parameters() if p in opt.state} if branch == "distill" else opt_state0
    cost["null_dim"] = int(m.d - torch.linalg.matrix_rank(R.double())) if branch in ("expand", "reclaim") else None
    cost["dead_used"] = len(dead)
    return L, st, cost


def exam(L, tok, y, targets, ref_preds, X, un, L_):
    outs = all_outputs(L, tok); res = {}
    for k, o in enumerate(outs[:-1]):
        res[f"identity_{k}"] = float((o.argmax(-1) == ref_preds[k]).float().mean())
    tgt = targets[-1]; o = outs[-1].argmax(-1)
    res["new_fam"] = float((o[X["fam_exam"]] == tgt[X["fam_exam"]]).float().mean())
    res["new_uns"] = float((o[X["uns_all"]] == tgt[X["uns_all"]]).float().mean())
    pc, tc = U3.chains(lambda ix: all_outputs(L, tok, ix)[0].argmax(-1), L_, X["chain_starts"])
    res["chain_exact"] = float((pc == tc).all(1).float().mean())
    return res


def sha_state(L):
    h = hashlib.sha256()
    for p in list(L.m.parameters()) + list(L.heads) + [q for b in L.blocks for q in b]:
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def run_lineage(name):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    tok, y, gnew, can, un, pn, L_, X = U10.setup()
    M, A, S = can["M"], can["A"], can["S"]
    m, hist = U2.load_learner(name); m.eval()
    L = Learner(m)
    opt_state = {n: dict(step=torch.tensor(float(v["step"])) if not torch.is_tensor(v["step"]) else v["step"].clone().float(),
                         exp_avg=v["exp_avg"].clone(), exp_avg_sq=v["exp_avg_sq"].clone()) for n, v in hist.items()} if hist else None
    base_preds = [all_outputs(L, tok)[0].argmax(-1)]
    targets = [y]
    pool = pn["new"]; train_idx, dev_idx = pool[:1536], pool[1536:]
    lineage = dict(learner=name, parent_sha=sha_state(L), stages=[])
    # parent accessibility of every curriculum task (for the experience-improves-acquisition comparison)
    with torch.no_grad():
        _, r0 = L.outputs(tok[train_idx]); _, r0d = L.outputs(tok[dev_idx])
        lineage["parent_access"] = {}
        for tn, ff in TASKS.items():
            tt = ff(M, A, S).long(); W0 = U2.lstsq_map(r0, F.one_hot(tt[train_idx], P).float())
            lineage["parent_access"][tn] = float(((r0d @ W0.T).argmax(-1) == tt[dev_idx]).float().mean())
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    for si, (tname, f) in enumerate(TASKS.items()):
        tgt = f(M, A, S).long()
        Zref = all_outputs(L, tok)               # committed outputs on every existing interface (incl. original W_U)
        ref_preds = [z.argmax(-1) for z in Zref]
        # accessibility diagnosis of the new task BEFORE any development (readout-only least squares on current features)
        with torch.no_grad():
            _, r = L.outputs(tok[train_idx]); W = U2.lstsq_map(r, F.one_hot(tgt[train_idx], P).float())
            _, rd = L.outputs(tok[dev_idx]); access = float(((rd @ W.T).argmax(-1) == tgt[dev_idx]).float().mean())
        branches = {}
        for b in BRANCHES:
            t0 = time.time()
            Lb, stb, cb = develop(L, opt_state, hist, b, tok, tgt, train_idx, Zref, SEED + 10 * si + BRANCHES.index(b))
            outs = all_outputs(Lb, tok)
            pres = min(float((outs[k].argmax(-1) == ref_preds[k]).float().mean()) for k in range(len(ref_preds)))   # supervisor-visible: outputs only
            devacc = float((outs[-1][dev_idx].argmax(-1) == tgt[dev_idx]).float().mean())
            branches[b] = dict(L=Lb, st=stb, cost=cb, seconds=time.time() - t0, preservation=pres, dev=devacc)
        # registered commit rule: first branch in economic order with preservation == 1.0 and dev >= 0.90;
        # else the branch with preservation == 1.0 and the highest dev accuracy if it beats readout-only by >= 0.05; else abstain (head)
        qual = [b for b in BRANCHES if branches[b]["preservation"] == 1.0 and branches[b]["dev"] >= 0.90]
        if qual: chosen, why = qual[0], "qualified"
        else:
            safe = [b for b in BRANCHES if branches[b]["preservation"] == 1.0]
            best = max(safe, key=lambda b: branches[b]["dev"]) if safe else None
            if best and branches[best]["dev"] >= branches["head"]["dev"] + 0.05: chosen, why = best, "best_safe"
            else: chosen, why = "head", "abstain_to_readout"
        L, opt_state = branches[chosen]["L"], branches[chosen]["st"]
        targets.append(tgt)
        ex = exam(L, tok, y, targets, ref_preds, X, un, L_)
        ex["identity_original_vs_parent"] = float((all_outputs(L, tok)[0].argmax(-1) == base_preds[0]).float().mean())
        sha = sha_state(L)
        torch.save(dict(model=L.m.state_dict(), heads=[V.detach() for V in L.heads], blocks=[[q.detach() for q in b] for b in L.blocks],
                        opt_state=opt_state, stage=si + 1, task=tname), d / f"stage{si + 1}_{tname}.pt")
        rec = dict(stage=si + 1, task=tname, access_before=access, chosen=chosen, why=why, state_sha=sha,
                   branches={b: dict(cost=v["cost"], seconds=v["seconds"], preservation=v["preservation"], dev=v["dev"]) for b, v in branches.items()},
                   exam=ex, ckpt_sha256=hashlib.sha256((d / f"stage{si + 1}_{tname}.pt").read_bytes()).hexdigest())
        lineage["stages"].append(rec)
        (d / "lineage.json").write_text(json.dumps(lineage, indent=1))
        print(name, tname, chosen, why, {b: (round(v["preservation"], 4), round(v["dev"], 3)) for b, v in branches.items()}, json.dumps(ex), flush=True)
    return lineage


if __name__ == "__main__":
    names = [sys.argv[sys.argv.index("--lineage") + 1]] if "--lineage" in sys.argv else LINEAGES
    for n in names: run_lineage(n)
