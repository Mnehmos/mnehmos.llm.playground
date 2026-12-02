"""Estimate how much the generated response depends on the stated referent."""
import sys
from pathlib import Path

import torch

from lab import collate, evaluate, load, losses, save_json
from transfer import panel

@torch.no_grad()
def measure(model):
    rows=panel()
    alternatives=[dict(row,answer=rows[i^1]["answer"]) for i,row in enumerate(rows)]
    right,n,_=losses(model,rows)
    wrong,m,_=losses(model,alternatives)
    scores=wrong/m-right/n
    x,y,_=collate(rows)
    traces=[{},{}]
    z=model(x,traces)
    positions=[len(r["prompt"])-1+r["answer"].index(r["referent"]) for r in rows]
    original=torch.tensor([ord(r["referent"][0]) for r in rows])
    other=torch.tensor([ord(rows[i^1]["referent"][0]) for i in range(len(rows))])
    i=torch.arange(len(rows))
    margins=z[i,positions,original]-z[i,positions,other]
    source_mass={}
    for layer,trace in enumerate(traces):
        for head in range(4):
            mass=[]
            for j,row in enumerate(rows):
                k=row["source"]
                mass.append(float(trace["a"][j,head,positions[j],k])*(positions[j]+1))
            source_mass[f"{layer}.{head}"]=sum(mass)/len(mass)
    prefix=[]
    for row in rows:
        at=row["answer"].index(row["referent"])
        prefix.append(dict(row,prompt=row["prompt"]+row["answer"][:at],answer=row["answer"][at:]))
    conditioned=evaluate(model,prefix,generate=True)
    return dict(n=len(rows),full_preference=float((scores>0).float().mean()),
                joint_preference=int(((scores[::2]>0)&(scores[1::2]>0)).sum()),
                mean_score=float(scores.mean()),
                entity_initial_preference=float((margins>0).float().mean()),
                first_source_attention_relative_to_uniform=source_mass,
                supplied_frame_exact=conditioned["exact"],supplied_frame_examples=conditioned["examples"])

def main(step):
    d=Path(f"evidence/step-{step:03d}")
    save_json(d/"ground_access.json",measure(load(d/"parent.pt")[0]))

if __name__=="__main__":
    main(int(sys.argv[1]))
