"""Replay the three manual selections from the rebuilt step-525 state."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from grounding_lab import state_fingerprint
from lab import load

root=Path.cwd()
root_step=525
with tempfile.TemporaryDirectory(prefix="cie-replay-") as d:
    temp=Path(d)
    for file in ("grounding_lab.py","fresh_corpus.py","model.py","lab.py","corpus.py"):
        shutil.copy2(root/file,temp/file)
    shutil.copytree(root/"corpus-v1",temp/"corpus-v1")
    for step in (400,root_step):
        path=Path(f"evidence/step-{step:03d}/parent.pt")
        (temp/path.parent).mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/path,temp/path)
    report={}
    for step,arm in ((525,"strong_joint_anchor"),(550,"context_joint"),(575,"context_joint")):
        subprocess.run([sys.executable,"grounding_lab.py","accept",str(step),"--arm",arm,"--stage","mixed"],
                       cwd=temp,check=True)
        target=Path(f"evidence/step-{step+25:03d}/parent.pt")
        first=state_fingerprint(*load(temp/target))
        second=state_fingerprint(*load(root/target))
        report[step+25]={"equal":first==second,"fingerprint":second,"selection":arm}
        assert first==second
(root/"verified_gate.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
