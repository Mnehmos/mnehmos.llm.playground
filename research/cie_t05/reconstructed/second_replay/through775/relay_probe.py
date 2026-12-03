"""Test whether the first block can carry a named role into the contextual query."""
import argparse
from pathlib import Path
import torch
from grounding_lab import oracle_edit
from lab import collate,load,save_json
from selector_data import development_groups

@torch.no_grad()
def measure(model):
    rows=[r for g in development_groups() for r in g]
    x,y,pos=collate(rows)
    ids=torch.arange(len(rows))
    cue=[max(r["prompt"].rfind("."),r["prompt"].rfind("?"))-1 for r in rows]
    shifted=[max(0,c-10) for c in cue]
    source=[r["source"] for r in rows]
    foil=[r["prompt"].index("["+r["foil"]+"]")+1 for r in rows]
    def run(edit=None):
        trace=[{},{}]
        z=model(x,trace,edit)
        a=trace[1]["a"][ids,2,pos]
        better=a[ids,source]>a[ids,foil]
        return dict(target_preference=int(better.sum()),pairs=int(better.view(-1,2).all(-1).sum()),
                    quartets=int(better.view(-1,4).all(-1).sum()),
                    first_correct=int((z[ids,pos].argmax(-1)==y[ids,pos]).sum()))
    score={"parent":run()}
    for h in range(4):
        score[f"head_{h}"]={
            "aligned":run(oracle_edit(ids.tolist(),pos.tolist(),cue,(0,h))),
            "shifted":run(oracle_edit(ids.tolist(),pos.tolist(),shifted,(0,h)))}
    return score

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    a=p.parse_args()
    d=Path(f"evidence/step-{a.step:03d}")
    report=measure(load(d/"parent.pt")[0])
    save_json(d/"relay_probe.json",report)
    print(report,flush=True)
