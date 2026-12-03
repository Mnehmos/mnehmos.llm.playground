"""Exact replay of accepted updates 751–825 against archived boundaries."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from grounding_lab import state_fingerprint
from lab import load,save_json

root=Path.cwd()
steps=("context_rich_selector_route","context_rich_selector_cue_only","context_rich_selector_bridge")
with tempfile.TemporaryDirectory(prefix="cie825-") as path:
    temp=Path(path)
    for file in ("grounding_lab.py","fresh_corpus.py","model.py","lab.py","corpus.py","selector_data.py","fit_router.py"):
        shutil.copy2(root/file,temp/file)
    shutil.copytree(root/"corpus-v1",temp/"corpus-v1")
    for step in (400,750):
        checkpoint=Path(f"evidence/step-{step:03d}/parent.pt")
        (temp/checkpoint.parent).mkdir(parents=True)
        shutil.copy2(root/checkpoint,temp/checkpoint)
    results={}
    for step,arm in zip(range(750,825,25),steps,strict=True):
        subprocess.run([sys.executable,"grounding_lab.py","accept",str(step),"--arm",arm,"--stage","mixed"],
                       cwd=temp,check=True)
        checkpoint=Path(f"evidence/step-{step+25:03d}/parent.pt")
        current=load(temp/checkpoint)
        accepted=load(root/checkpoint)
        got=state_fingerprint(*current)
        want=state_fingerprint(*accepted)
        assert got==want
        assert current[1].state_dict()["param_groups"]==accepted[1].state_dict()["param_groups"]
        results[step+25]={"fingerprint":got,"exact":True,"arm":arm}
        print(step+25,got,flush=True)
save_json(root/"verified_825.json",results)
