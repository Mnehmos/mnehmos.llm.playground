"""Temperature interventions on the deployed attention computation."""
import argparse
from pathlib import Path
import torch
from grounding_lab import native_panel,state_fingerprint
from lab import load,save_json

@torch.no_grad()
def sharpen(model,l,h,factor):
    dims=slice(h*16,(h+1)*16)
    q=model.blocks[l].q
    correction=torch.cat(((factor-1)*q.weight[dims].flatten(),(factor-1)*q.bias[dims]))
    q.weight[dims].mul_(factor)
    q.bias[dims].mul_(factor)
    return float(correction.norm())

def run(step):
    d=Path(f"evidence/step-{step:03d}")
    records={}
    for l,h,factor in [(1,2,1),(1,2,0.5),(1,2,1.5),(1,2,2),(1,2,3),(1,2,4),(0,2,2),(1,1,2)]:
        model,opt,state=load(d/"parent.pt")
        distance=sharpen(model,l,h,factor)
        results=native_panel(model,"dev")
        name=f"{l}.{h}.{factor}"
        records[name]=results|{"parameter_displacement":distance}
        print(name,results["exact"],results["both"],results["entity_correct"],results["by_length"],flush=True)
    save_json(d/"temperature_probe.json",records)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    a=p.parse_args()
    run(a.step)
