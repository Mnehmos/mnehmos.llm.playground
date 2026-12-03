"""Trace whether a query cue survives to the first reply position."""
import argparse
from pathlib import Path

import torch
from lab import collate,load,save_json
from selector_data import development_groups

@torch.no_grad()
def inspect(model):
    rows=[r for g in development_groups() for r in g]
    x,y,end=collate(rows)
    trace=[{},{}]
    model(x,trace)
    ids=torch.arange(len(rows))
    q=trace[1]["q"][:,2]
    k=trace[1]["k"][:,2]
    source=torch.tensor([r["source"] for r in rows])
    foil=torch.tensor([r["prompt"].index("["+r["foil"]+"]")+1 for r in rows])
    cues=[]
    for r in rows:
        # The final token of the named role is immediately before the
        # question suffix in each deliberately held-out template.
        prompt=r["prompt"]
        suffix="?" if "?" in prompt else "."
        boundary=prompt.rfind(suffix)
        if "Which value matches" in prompt: offset=len("Which value matches ")
        elif "Read " in prompt: offset=len("Read ")
        elif "What is " in prompt: offset=len("What is ")
        else: raise ValueError(prompt)
        start=prompt.rfind("Which value matches " if "Which value matches" in prompt else "Read ")+offset
        assert start<boundary
        cues.append(boundary-1)
    points={"native":end,"role_last_byte":torch.tensor(cues),
            "after_query_punctuation":torch.tensor(cues)+1,"newline":end-3}
    d={}
    for name,position in points.items():
        query=q[ids,position]
        score=torch.einsum("bd,btd->bt",query,k)/4
        score=score.masked_fill(torch.arange(x.shape[1])[None,:]>end[:,None],-torch.inf)
        attention=score.softmax(-1)
        def edit(layer,where,a,v):
            if where!="routing":
                return a
            if layer!=1:
                return a,v
            a=a.clone()
            a[ids,2,end]=attention
            return a,v
        logits=model(x,edit=edit)[ids,end]
        target=y[ids,end]
        delta=score[ids,source]-score[ids,foil]
        d[name]={"target_route":int((delta>0).sum()),"both_roles":int(((delta>0).view(-1,2).all(-1)).sum()),
                 "first_byte":int((logits.argmax(-1)==target).sum()),
                 "all_four_route":int((delta>0).view(-1,4).all(-1).sum())}
    return d

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    a=p.parse_args()
    d=Path(f"evidence/step-{a.step:03d}")
    result=inspect(load(d/"parent.pt")[0])
    save_json(d/"cue_probe.json",result)
    print(result)
