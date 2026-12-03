"""Deterministic replay from the surviving authenticated checkpoint."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from lab import load

anchor=Path("evidence/step-025/parent.pt")
manifest=json.loads(Path("trajectory_replay.json").read_text())
assert hashlib.sha256(anchor.read_bytes()).hexdigest()==manifest["25"]["checkpoint_sha256"]
old=[("focused",0,2),("adam",0,2),("grounding_forms",0,1),("routing",0,1),
     ("grounding_forms",0,1),("paired_polarity",0,1),("paired_forms",0,1)]
sprints=[("lab-step125.py" if i==3 else "lab-step200.py",25+25*i,*entry) for i,entry in enumerate(old)]
new=json.loads(Path("continuation_replay.json").read_text())
sprints.extend(("lab-step400.py",int(to)-25,x["strategy"],*x["head"]) for to,x in new.items())
for script,step,strategy,layer,head in sprints:
    target=Path(f"evidence/step-{step+25:03d}/parent.pt")
    if not target.exists():
        subprocess.run([sys.executable,script,"train","--step",str(step),"--strategy",strategy,
                        "--head",str(layer),str(head)],check=True)
    assert load(target)[2]["step"]==step+25
    print(step+25,flush=True)
