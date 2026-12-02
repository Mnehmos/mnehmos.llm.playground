"""Teacher-forced routing substitution at each grounded byte."""
import sys
from pathlib import Path

import torch

from lab import collate, load, save_json
from transfer import panel

@torch.no_grad()
def measure(model):
    rows=panel()
    x,y,_=collate(rows)
    examples,receivers,sources,wrong=[],[],[],[]
    for i,row in enumerate(rows):
        k=len(row["prompt"])-1+row["answer"].index(row["referent"])
        j=row["source"]
        assert row["prompt"][j:j+len(row["referent"])]==row["referent"]
        for q in range(len(row["referent"])):
            examples.append(i)
            receivers.append(k+q)
            sources.append(j+q)
            wrong.append((j+q+k//2)%(k+1))
    labels=y[examples,receivers]
    result={}
    def score(z):
        logits=z[examples,receivers]
        return dict(loss=float(torch.nn.functional.cross_entropy(logits,labels)),
                    exact_bytes=int((logits.argmax(-1)==labels).sum()),bytes=len(labels))
    result["native_teacher_forced"]=score(model(x))
    arms=[(layer,head) for layer in range(2) for head in range(4)]+[(0,None),(1,None),(None,None)]
    for layer,head in arms:
        for name,source in (("aligned",sources),("shifted",wrong)):
            def edit(block,where,a,v):
                if where!="routing":
                    return a
                if layer is not None and block!=layer:
                    return a,v
                a=a.clone()
                for h in range(4) if head is None else (head,):
                    a[examples,h,receivers]=0.0
                    a[examples,h,receivers,source]=1.0
                return a,v
            result[f"{layer}.{head}.{name}"]=score(model(x,edit=edit))
    return result

if __name__=="__main__":
    d=Path(f"evidence/step-{int(sys.argv[1]):03d}")
    save_json(d/"span_oracle.json",measure(load(d/"parent.pt")[0]))
