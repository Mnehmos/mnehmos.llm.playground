"""Fit a rank-limited Q/K score edit within one existing head."""

import random

import torch

from lab import collate
from selector_data import selector_groups


@torch.no_grad()
def edit_router(model, step, sham, budget=0.70):
    # Fit only on train-partition names, values and templates.
    rng=random.Random(66291+step)
    rows=[r for _ in range(4) for group in selector_groups(rng,"train") for r in group]
    x,_,positions=collate(rows)
    traces=[{},{}]
    model(x,traces)
    state=traces[1]["z"].double()
    ids=torch.arange(len(rows))
    source=[r["source"] for r in rows]
    foil=[r["foil_source"] for r in rows]
    xq=state[ids,positions]
    xq=torch.cat((xq,torch.ones(len(rows),1,dtype=xq.dtype)),dim=1)
    diff=state[ids,source]-state[ids,foil]
    features=(xq[:,:,None]*diff[:,None,:]).reshape(len(rows),-1)
    layer=model.blocks[1]
    dims=slice(32,48)
    q_old=torch.cat((layer.q.weight[dims],layer.q.bias[dims,None]),dim=1).double()
    k_old=layer.k.weight[dims].double()
    mat=q_old.T@k_old/4
    before=features@mat.flatten()
    gram=features@features.T
    ridge=0.15*gram.diag().mean().clamp_min(1e-12)
    target=torch.full_like(before,-2. if sham else 2.)
    alpha=torch.linalg.solve(gram+ridge*torch.eye(len(rows),dtype=gram.dtype),target-before)
    wanted=mat+(features.T@alpha).view_as(mat)
    u,s,vh=torch.linalg.svd(wanted,full_matrices=False)
    scale=(4*s[:16]).clamp_min(0).sqrt()
    q_new=scale[:,None]*u[:,:16].T
    k_new=scale[:,None]*vh[:16]
    # The factorization allows a common orthogonal change of basis.
    # Choose the basis closest to both incumbent projections.
    ul,_,vr=torch.linalg.svd(torch.cat((q_old,k_old),dim=1)@torch.cat((q_new,k_new),dim=1).T)
    align=ul@vr
    dq=align@q_new-q_old
    dk=align@k_new-k_old
    norm=(dq.square().sum()+dk.square().sum()).sqrt().clamp_min(1e-12)
    factor=budget/norm
    q=q_old+factor*dq
    k=k_old+factor*dk
    layer.q.weight[dims].copy_(q[:,:-1].float())
    layer.q.bias[dims].copy_(q[:,-1].float())
    layer.k.weight[dims].copy_(k.float())
    after=features@(q.T@k/4).flatten()
    return {"fit_rows":len(rows),"fit_positive_before":int((before>0).sum()),
            "fit_positive_after":int((after>0).sum()),"coefficient_displacement":budget,
            "sham":sham}
