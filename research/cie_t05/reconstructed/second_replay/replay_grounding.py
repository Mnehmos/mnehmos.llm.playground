"""Recover the explicitly selected step-425 through step-525 sprints."""
import json
import subprocess
import sys
from pathlib import Path
from grounding_lab import state_fingerprint
from lab import load

expected={
 425:"36de2cf6d24a41bd9e99650ea9abfea316358130c98388ab5bfe345e9b9b9223",
 450:"b4cff6db7aade5ecf2ed9aa8fd7627dfaaf7ce74832f9b6a2962e8c632677804",
 475:"61bc232eac5c7d95013b28ea3b1441f4e33c4173802b55fe796df61a1f0d9c13",
 500:"2053b2a4a072a0545a02ac6d32dda3060eb5a63b5931d39b2db7f28b55d22323",
}
choices=[("plain","atomic",3),("plain","mixed",3),("plain","span",3),("joint","mixed",2),("strong_joint","mixed",2)]
out={}
for i,(arm,stage,head) in enumerate(choices):
    step=400+25*i
    target=Path(f"evidence/step-{step+25:03d}/parent.pt")
    if not target.exists():
        subprocess.run([sys.executable,"grounding_lab.py","accept",str(step),"--arm",arm,
                        "--stage",stage,"--head","0",str(head)],check=True)
    digest=state_fingerprint(*load(target))
    out[step+25]={"fingerprint":digest,"published":expected.get(step+25),
                  "matches":digest==expected[step+25] if step+25 in expected else None}
    print(step+25,out[step+25],flush=True)
Path("grounding_recovery.json").write_text(json.dumps(out,indent=2)+"\n")
