"""Equal-length role switches isolate contextual query selection."""
import argparse
import json
from pathlib import Path
import torch
from fresh_corpus import render, value_pool
from lab import collate, evaluate, load, save_json

@torch.no_grad()
def probe(model):
    values=value_pool(2,"dev")[:24]
    rows=[]
    for a,b in zip(values[::2],values[1::2]):
        rows += [
            render(("bind","Slot A [{a}]. Slot B [{b}]. Give slot A."),a,b),
            render(("bind","Slot A [{b}]. Slot B [{a}]. Give slot B."),b,a),
        ]
    ids,_,pos=collate(rows)
    traces=[{},{}]
    logits=model(ids,traces)
    result={}
    for l,trace in enumerate(traces):
        for h in range(4):
            diffs=[]
            for j in range(0,len(rows),2):
                left,right=rows[j]["source"],rows[j+1]["source"]
                a=trace["a"][[j,j+1],h,pos[[j,j+1]]]
                ratio=a[:,left].clamp_min(1e-20).log()-a[:,right].clamp_min(1e-20).log()
                diffs.append(float(ratio[0]-ratio[1]))
            result[f"{l}.{h}"]={"range":max(abs(x) for x in diffs),"mean_signed":sum(diffs)/len(diffs)}
    native=evaluate(model,rows,generate=True)
    outputs={r["prompt"]:r for r in native["examples"]}
    both=sum(all(outputs[row["prompt"]]["exact"] for row in rows[i:i+2]) for i in range(0,len(rows),2))
    return {"pair_count":len(rows)//2,"exact":native["exact"],"both":both,"log_odds_differences":result,"examples":native["examples"]}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    p.add_argument("--trial",action="append",default=[])
    a=p.parse_args()
    d=Path(f"evidence/step-{a.step:03d}")
    result={}
    for name in ["parent",*a.trial]:
        r=probe(load(d/f"{name}.pt")[0])
        result[name]=r
        print(name,r["exact"],r["both"],r["log_odds_differences"]["1.2"],flush=True)
    save_json(d/"role_probe.json",result)
