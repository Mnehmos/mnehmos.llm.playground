"""Test composability of the first-block reader with the second-block router."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from fresh_corpus import panel
from grounding_lab import indices,oracle_edit
from lab import collate,load,save_json

@torch.no_grad()
def inspect(model):
    rows=[r for pair in panel("dev") for r in pair]
    x,y,_=collate(rows)
    i,t,s=indices(rows)
    first=[n for n,(j,k) in enumerate(zip(i,t)) if k==len(rows[j]["prompt"])-1]
    target=y[i,t]
    traces=[{},{}]
    normal=model(x,traces)
    def score(z):
        z=z[i,t]
        right=(z.argmax(-1)==target)
        return dict(correct=int(right.sum()),first=int(right[first].sum()),bytes=len(target),
                    loss=float(F.cross_entropy(z,target)))
    donor=traces[0]["v"][:,2]
    old=model.blocks[1].o.weight[:,32:48].clone()
    def graft(mode):
        def edit(layer,where,a,v):
            if where!="routing":
                return a
            if layer!=1:
                return a,v
            v=v.clone()
            v[:,2]=donor
            if mode=="forced":
                a=a.clone()
                a[i,2,t]=0
                a[i,2,t,s]=1
            if mode=="source_sham":
                v[:,2]=donor.roll(1,0)
            return a,v
        return model(x,edit=edit)
    results={"native":score(normal),"first_forced":score(model(x,edit=oracle_edit(i,t,s,(0,2)))),
             "late_forced":score(model(x,edit=oracle_edit(i,t,s,(1,2))))}
    model.blocks[1].o.weight[:,32:48].copy_(model.blocks[0].o.weight[:,32:48])
    try:
        for mode in ("native","forced","source_sham"):
            results["late_graft_"+mode]=score(graft(mode))
    finally:
        model.blocks[1].o.weight[:,32:48].copy_(old)
    assert torch.equal(model(x),normal)
    return results

p=argparse.ArgumentParser()
p.add_argument("step",type=int)
a=p.parse_args()
d=Path(f"evidence/step-{a.step:03d}")
r=inspect(load(d/"parent.pt")[0])
save_json(d/"graft_probe.json",r)
print(r)
