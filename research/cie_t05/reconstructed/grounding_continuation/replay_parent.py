"""Recover the accepted 400-update parent from the authenticated step-25 anchor."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from lab import load, save_json, vparam

anchor=Path("evidence/step-025/parent.pt")
anchor_digest=hashlib.sha256(anchor.read_bytes()).hexdigest()
historical=json.loads(Path("trajectory_replay.json").read_text())
assert anchor_digest==historical["25"]["checkpoint_sha256"]
manifest=json.loads(Path("corpus-v1/manifest.json").read_text())
for name,item in manifest.items():
    assert hashlib.sha256(Path(f"corpus-v1/{name}.jsonl").read_bytes()).hexdigest()==item["sha256"]
old=[("focused",0,2),("adam",0,2),("grounding_forms",0,1),("routing",0,1),
     ("grounding_forms",0,1),("paired_polarity",0,1),("paired_forms",0,1)]
sprints=[(source,25+25*i,*item) for i,item in enumerate(old)
         for source in ["lab-step125.py" if i==3 else "lab-step200.py"]]
new=json.loads(Path("continuation_replay.json").read_text())
sprints.extend(("lab-step400.py",int(to)-25,item["strategy"],*item["head"]) for to,item in new.items())
for script,step,strategy,layer,head in sprints:
    destination=Path(f"evidence/step-{step+25:03d}/parent.pt")
    if not destination.exists():
        subprocess.run([sys.executable,script,"train","--step",str(step),"--strategy",strategy,
                        "--head",str(layer),str(head)],check=True)
    assert load(destination)[2]["step"]==step+25
    print(f"Recovered state {step+25}",flush=True)
parent=Path("evidence/step-400/parent.pt")
m,_,_=load(parent)
save_json(Path("recovery.json"),dict(anchor_sha256=anchor_digest,replayed_steps=[r[1]+25 for r in sprints],
    parent_file_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
    parent_weight_sha256=hashlib.sha256(vparam(m).numpy().tobytes()).hexdigest(),
    historical_file_sha256=new["400"]["sha256"],note="Replay serializes new wall and CPU timing metadata."))
