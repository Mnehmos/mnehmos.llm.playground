"""Recompute the primary held task counts from generated screen endpoints.
Run in a separate working copy. Never call this during acquisition.
"""
import csv, json, pathlib
import torch as t
import screen as s
for p in sorted(s.R.glob("*/stage13.pt")):
    c,arm=p.parent.name.split("_",1)
    m,_=s.restore(t.load(p,weights_only=True))
    with t.no_grad():
        err=(m(s.X[s.ex])-s.Y[s.ex]).square().mean(0).sqrt()
    first=0
    for k in range(2,14):
        n,_=s.restore(t.load(p.parent/f"stage{k:02}.pt",weights_only=True))
        with t.no_grad():
            first+=int((n(s.X[s.ex])[:,k]-s.Y[s.ex,k]).square().mean().sqrt()<=.05)
    print(c,arm,int((err<=.05).sum()),first,float(err.mean()))
