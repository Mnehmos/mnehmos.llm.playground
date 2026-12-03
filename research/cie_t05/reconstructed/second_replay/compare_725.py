"""Verify that isolated trials edited only the intended state slices."""
import argparse
from pathlib import Path
import torch
from lab import load,save_json
p=argparse.ArgumentParser()
p.add_argument("step",type=int)
a=p.parse_args()
d=Path(f"evidence/step-{a.step:03d}")
parent,optimizer,_=load(d/"parent.pt")
target={"blocks.1.q.weight","blocks.1.q.bias","blocks.1.k.weight","blocks.1.k.bias"}
audit={}
for path in sorted(d.glob("fresh-qk_isolate-*.pt"))+sorted(d.glob("fresh-qk_isolate_*.pt")):
    model,updated,_=load(path)
    frozen=0
    touched=0
    counters=[]
    for (name,v),(other,w) in zip(parent.named_parameters(),model.named_parameters(),strict=True):
        assert name==other
        mask=torch.ones_like(v,dtype=torch.bool)
        if name in target:
            mask[32:48]=False
        assert torch.equal(v[mask],w[mask]),name
        for key in ("exp_avg","exp_avg_sq"):
            assert torch.equal(optimizer.state[v][key][mask],updated.state[w][key][mask]),(name,key)
        step=int((updated.state[w]["step"]-optimizer.state[v]["step"]).item())
        if name in target:
            counters.append(step)
        else:
            assert step==0
        frozen+=int(mask.sum())
        touched+=int((v!=w).sum())
    audit[path.stem]={"frozen_coefficients":frozen,"changed_coefficients":touched,"trainable_counter_changes":counters}
save_json(d/"isolation_replay_audit.json",audit)
print(audit)
