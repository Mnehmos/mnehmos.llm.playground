"""Measure exact selection across crossed prompts with held-out role names."""
import argparse
from pathlib import Path
import torch
from lab import collate,evaluate,load,save_json
from selector_data import development_groups

@torch.no_grad()
def measure(model):
    groups=development_groups()
    rows=[r for group in groups for r in group]
    x,_,positions=collate(rows)
    traces=[{},{}]
    model(x,traces)
    i=torch.arange(len(rows))
    source=[r["source"] for r in rows]
    foil=[r["prompt"].index("["+r["foil"]+"]")+1 for r in rows]
    a=traces[1]["a"][i,2,positions]
    wins=a[i,source]>a[i,foil]
    sharp=a.argmax(-1)==torch.tensor(source)
    score=evaluate(model,rows,generate=True)
    ordered={r["prompt"]:r["exact"] for r in score["examples"]}
    return dict(rows=len(rows),target_beats_foil=int(wins.sum()),target_top1=int(sharp.sum()),
                route_quartets=int(wins.reshape(-1,4).all(-1).sum()),
                exact=score["exact"],exact_quartets=sum(all(ordered[r["prompt"]] for r in group) for group in groups),
                multibyte=sum(ordered[r["prompt"]] for r in rows if len(r["referent"])>1),
                examples=score["examples"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    p.add_argument("--trials",action="store_true")
    a=p.parse_args()
    d=Path(f"evidence/step-{a.step:03d}")
    files=[d/"parent.pt"]+(sorted(d.glob("fresh-*.pt")) if a.trials else [])
    result={}
    for file in files:
        report=measure(load(file)[0])
        result[file.stem]=report
        print(file.stem,{k:v for k,v in report.items() if k!="examples"},flush=True)
    save_json(d/"selector_eval.json",result)
