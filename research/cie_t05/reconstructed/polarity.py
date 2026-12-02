"""Conditional polarity discrimination on held-out paired prompts."""
import json
import sys
from pathlib import Path

import torch

from corpus import contrasts
from lab import collate, load, read, save_json

d = Path(f"evidence/step-{int(sys.argv[1]):03d}")
negative = [r for r in read("validation") if r["family"]=="negate"]
positive = contrasts(negative)
x,_,pos=collate(negative+positive)
result={}
with torch.no_grad():
    for file in sorted(d.glob("*.pt")):
        model,_,_=load(file)
        z=model(x)[torch.arange(len(x)),pos]
        margin=z[:,ord("Y")]-z[:,ord("N")]
        n,p=margin.chunk(2)
        result[file.stem]=dict(pairs=len(n),both=int(((n<0)&(p>0)).sum()),
            contrast_direction_correct=int((p>n).sum()),mean_margin_shift=float((p-n).mean()),
            unconditional_positive=int((p>0).sum()),unconditional_negative=int((n<0).sum()))
save_json(d/"polarity.json", result)
print(json.dumps(result,indent=2))
