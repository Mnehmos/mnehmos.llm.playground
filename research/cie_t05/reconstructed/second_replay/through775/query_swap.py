"""Swap contextual query vectors only across equal-layout, changed-role tests."""
import argparse
from pathlib import Path

import torch
from lab import collate,load,save_json
from selector_data import development_groups

@torch.no_grad()
def inspect(model):
    rows=[r for group in development_groups() for r in group]
    x,y,pos=collate(rows)
    trace=[{},{}]
    native=model(x,trace)
    row=torch.arange(len(rows))
    counterpart=row^1
    assert torch.equal(pos,pos[counterpart])
    h=2
    q=trace[1]["q"][row,h,pos]
    k=trace[1]["k"][:,h]
    original_a=trace[1]["a"][row,h,pos]
    mask=torch.arange(x.shape[1])[None,:]>pos[:,None]
    src=torch.tensor([r["source"] for r in rows])
    foil=torch.tensor([r["prompt"].index("["+r["foil"]+"]")+1 for r in rows])
    assert torch.equal(src[counterpart],foil)
    assert torch.equal(x[row,src],x[counterpart,src])
    assert torch.equal(x[row,foil],x[counterpart,foil])
    labels=y[row,pos]
    wrong=x[row,foil]
    def metrics(a,logits):
        route=a[row,src]-a[row,foil]
        delta=logits[row,labels]-logits[row,wrong]
        return {"target_route":int((route>0).sum()),"target_logit":int((delta>0).sum()),
                "target_top1":int((logits.argmax(-1)==labels).sum()),"average_target_mass":float(a[row,src].mean())}
    result={"native":metrics(original_a,native[row,pos]),"count":len(rows)}
    arms={"query_swap":(q[counterpart],k),
          "key_swap":(q,k[counterpart]),
          "query_key_swap":(q[counterpart],k[counterpart])}
    for name,(rq,rk) in arms.items():
        a=(torch.einsum("bd,btd->bt",rq,rk)/4).masked_fill(mask,-torch.inf).softmax(-1)
        def intervention(layer,where,weights,values):
            if where!="routing":
                return weights
            if layer!=1:
                return weights,values
            modified=weights.clone()
            modified[row,h,pos]=a
            return modified,values
        logits=model(x,edit=intervention)[row,pos]
        metrics_arm=metrics(a,logits)
        metrics_arm["route_flip_count"]=int(((a[row,src]>a[row,foil])!=(original_a[row,src]>original_a[row,foil])).sum())
        result[name]=metrics_arm
    return result

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("steps",nargs="+",type=int)
    for step in arg.parse_args().steps:
        d=Path(f"evidence/step-{step:03d}")
        report=inspect(load(d/"parent.pt")[0])
        save_json(d/"query_swap.json",report)
        print(step,report,flush=True)
