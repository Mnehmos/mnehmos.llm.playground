"""Causal source tests on disjoint validation prompts."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from lab import collate, evaluate, load, read, save_json, vparam

def pairs(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["referent"]:
            buckets[row["family"],row["style"],len(row["prompt"])].append(row)
    result = []
    for rows in buckets.values():
        for source in rows:
            donor = next((r for r in rows if r["referent"][0]!=source["referent"][0]),None)
            if donor:
                result.append((source,donor))
    return result

@torch.no_grad()
def swap(model, example_pairs):
    rows = []
    positions, original, replacement = [],[],[]
    for source, donor in example_pairs:
        src, dst = source["referent"], donor["referent"]
        k = source["answer"].index(src)
        source = dict(source,prompt=source["prompt"]+source["answer"][:k],answer=src)
        k = donor["answer"].index(dst)
        donor = dict(donor,prompt=donor["prompt"]+donor["answer"][:k],answer=dst)
        rows.extend((source,donor))
        positions.extend((len(source["prompt"])-1,len(donor["prompt"])-1))
        original.append(ord(src[0]))
        replacement.append(ord(dst[0]))
    x,_,_ = collate(rows)
    traces = [{},{}]
    logits=model(x,traces)
    even = torch.arange(0,len(rows),2)
    odd = even+1
    i,j=torch.tensor(positions)[even],torch.tensor(positions)[odd]
    def margin(z):
        return z[even,i,replacement]-z[even,i,original]
    base = margin(logits)
    result={}
    for l in range(2):
        for h in range(4):
            u = traces[l]["h"][odd,h,j]
            v = traces[l]["h"][even,h,i]
            def edit(layer, where, value, other):
                if where=="routing":
                    return value,other
                if layer!=l:
                    return value
                value=value.clone()
                value[even,h,i]=u
                return value
            swapped=margin(model(x,edit=edit))
            result[f"{l}.{h}"]=dict(mean_margin_shift=float((swapped-base).mean()),
                shift_toward_donor=int((swapped>base).sum()),flips=int(((base<0)&(swapped>0)).sum()),
                mean_feature_cosine=float(cosine_similarity(u,v).mean()))
    return dict(n_pairs=len(example_pairs),above_zero=int((base>0).sum()),head_swaps=result)

def main():
    step = int(sys.argv[1])
    d = Path(f"evidence/step-{step:03d}")
    model,opt,state=load(d/"parent.pt")
    theta=vparam(model)
    val=read("validation")
    start=time.process_time()
    result=swap(model,pairs(val))
    result["paths"]={}
    for l,block in enumerate(model.blocks):
        for path in ("o","down"):
            def zero(_m,_x,y):
                return torch.zeros_like(y)
            handle=getattr(block,path).register_forward_hook(zero)
            result["paths"][f"{l}.{path}"]=evaluate(model,val)
            handle.remove()
    assert torch.equal(theta,vparam(model))
    result["cpu_s"]=time.process_time()-start
    save_json(d/"causal.json",result)
if __name__=="__main__":
    main()
