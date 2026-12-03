"""Teacher-forced routing and source-value interventions on fresh development pairs."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from fresh_corpus import panel
from grounding_lab import indices, oracle_edit, state_fingerprint
from lab import collate, load, save_json

@torch.no_grad()
def inspect(model):
    rows=[r for pair in panel() for r in pair]
    x,y,_=collate(rows)
    i,t,s=indices(rows)
    _,_,shift=indices(rows,True)
    target=y[i,t]
    traces=[{},{}]
    base=model(x,traces)
    def score(z):
        logits=z[i,t]
        return {"loss":float(F.cross_entropy(logits,target)),
                "correct":int((logits.argmax(-1)==target).sum()),"bytes":len(target)}
    result={"native":score(base),"heads":{}}
    for layer in range(2):
        for h in range(4):
            def swapped(k,where,a,v):
                if where!="routing":
                    return a
                if k!=layer:
                    return a,v
                copy=v.clone()
                copy[i,h,s]=v[[q^1 for q in i],h,s]
                return a,copy
            result["heads"][f"{layer}.{h}"]={
                "source_mass":float(traces[layer]["a"][i,h,t,s].mean()),
                "aligned":score(model(x,edit=oracle_edit(i,t,s,(layer,h)))),
                "shifted":score(model(x,edit=oracle_edit(i,t,shift,(layer,h)))),
                "value_swap":score(model(x,edit=swapped))}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    args=p.parse_args()
    d=Path(f"evidence/step-{args.step:03d}")
    state=load(d/"parent.pt")
    result=inspect(state[0])
    result["state_sha256"]=state_fingerprint(*state)
    save_json(d/"fresh_causal.json",result)
    print(result["native"],result["heads"]["0.2"],flush=True)
