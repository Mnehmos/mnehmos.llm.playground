"""Measure native original dialogue preservation on specific acquired candidates."""
import json
import sys
from pathlib import Path
from lab import read,contrasts,evaluate,load,save_json

step=int(sys.argv[1])
d=Path(f"evidence/step-{step:03d}")
native=read("validation")
native+=contrasts(native)
name=sys.argv[2] if len(sys.argv)>2 else "parent"
data=evaluate(load(d/(name+".pt"))[0],native,generate=True)
report={k:v for k,v in data.items() if k!="examples"}
save_json(d/f"legacy-{name}.json",report)
print(name,report["exact"],report["nll"],flush=True)
