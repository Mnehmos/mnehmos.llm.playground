"""Score grounded answer bytes separately from the surrounding response."""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from lab import collate, load, read

directory = Path(f"evidence/step-{int(sys.argv[1]):03d}")
rows = [r for r in read("validation") if r["referent"]]
x,y,_ = collate(rows)
mask=torch.zeros_like(x,dtype=torch.bool)
for i,r in enumerate(rows):
    start = len(r["prompt"])-1+r["answer"].index(r["referent"])
    mask[i,start:start+len(r["referent"])]=True
result={}
with torch.no_grad():
    for p in sorted(directory.glob("*.pt")):
        model,_,_=load(p)
        logits=model(x)[mask]
        result[p.stem]=dict(nll=float(F.cross_entropy(logits,y[mask])),accuracy=float((logits.argmax(-1)==y[mask]).float().mean()),bytes=int(mask.sum()))
(directory/"grounding.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
