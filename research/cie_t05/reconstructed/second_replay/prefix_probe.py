"""Decompose prompt-only source selection and autoregressive use of the value."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from fresh_corpus import panel
from grounding_lab import oracle_edit
from lab import load,save_json
from role_probe import probe

@torch.no_grad()
def analyze(model):
    grouped=defaultdict(list)
    for pair in panel("dev"):
        for row in pair:
            grouped[len(row["prompt"])].append(row)
    heads=((0,2),(1,2))
    totals={tag:dict(exact=0,entity_prefix=0,first_byte=0,rows=0)
            for tag in ("native","first_02","every_02","first_12","every_12","shift_02","shift_12")}
    route={str(h):dict(correct=0,rows=0) for h in heads}
    examples=[]
    for width,rows in grouped.items():
        original=torch.tensor([list(r["prompt"].encode("ascii")) for r in rows])
        traces=[{},{}]
        model(original,traces)
        source=[r["source"] for r in rows]
        for l,h in heads:
            best=traces[l]["a"][:,h,width-1].argmax(-1)
            route[str((l,h))]["correct"]+=int((best==torch.tensor(source)).sum())
            route[str((l,h))]["rows"]+=len(rows)
        for tag,result in totals.items():
            stream=original
            seq=[[] for _ in rows]
            stopped=torch.zeros(len(rows),dtype=torch.bool)
            for step in range(min(8,129-width)):
                edit=None
                if tag!="native" and not (tag.startswith("first") and step>0):
                    head=(int(tag[-2]),int(tag[-1]))
                    use=[i for i,r in enumerate(rows) if step<len(r["referent"]) and not stopped[i]]
                    position=[source[i]+step for i in use]
                    if tag.startswith("shift"):
                        position=[(p+(width-1)//2)%width for p in position]
                    edit=oracle_edit(use,[width+step-1]*len(use),position,head) if use else None
                scores=model(stream,edit=edit)[:,-1]
                output=scores.argmax(-1)
                for i,val in enumerate(output.tolist()):
                    if not stopped[i] and val:
                        seq[i].append(val)
                stopped |= output==0
                if stopped.all():
                    break
                stream=torch.cat((stream,output[:,None]),1)
            for i,(row,items) in enumerate(zip(rows,seq)):
                prediction=bytes(items).decode("ascii")
                correct=prediction==row["answer"] and bool(stopped[i])
                result["rows"]+=1
                result["exact"]+=int(correct)
                result["entity_prefix"]+=prediction.startswith(row["referent"])
                result["first_byte"]+=prediction.startswith(row["referent"][0])
                if correct or (tag=="native" and len(examples)<8):
                    examples.append(dict(mode=tag,prompt=row["prompt"],target=row["answer"],output=prediction))
    role=probe(model)
    return dict(route=route,decoding=totals,examples=examples,
                role=dict(exact=role["exact"],both=role["both"],log_odds=role["log_odds_differences"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    a=p.parse_args()
    d=Path(f"evidence/step-{a.step:03d}")
    result=analyze(load(d/"parent.pt")[0])
    save_json(d/"prefix_probe.json",result)
    print(result["route"],result["decoding"],flush=True)
