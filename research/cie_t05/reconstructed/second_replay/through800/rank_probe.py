"""Separate global token ranking from target-versus-distractor routing."""
import argparse
from pathlib import Path

import torch

from fresh_corpus import panel
from lab import collate,load,save_json

@torch.no_grad()
def ranks(model):
    examples=[r for pair in panel("dev") for r in pair]
    tokens,_,end=collate(examples)
    trace=[{},{}]
    model(tokens,trace)
    ids=torch.arange(len(examples))
    source=torch.tensor([r["source"] for r in examples])
    foil=[r["prompt"].find("["+r["foil"]+"]") for r in examples]
    pair_ids=[i for i,j in enumerate(foil) if j>=0]
    foil=[foil[i]+1 for i in pair_ids]
    out={}
    for l,layer in enumerate(trace):
        for h in range(4):
            p=layer["a"][ids,h,end]
            targets=p[ids,source]
            rank=1+(p>targets[:,None]).sum(dim=-1)
            out[f"{l}.{h}"]={"target_top1":int((rank<=1).sum()),"target_top3":int((rank<=3).sum()),
                              "target_beats_foil":int((targets[pair_ids]>p[pair_ids,foil]).sum()),
                              "foil_cases":len(pair_ids),"total":len(examples),
                              "target_mean_mass":float(targets.mean())}
    return out

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("steps",nargs="+",type=int)
    for step in arg.parse_args().steps:
        d=Path(f"evidence/step-{step:03d}")
        result=ranks(load(d/"parent.pt")[0])
        save_json(d/"source_rank.json",result)
        print(step,result["1.2"],flush=True)
