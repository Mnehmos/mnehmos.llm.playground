"""Replay each manually approved sprint and verify exact state."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from lab import load, save_json, vparam

def run():
    root=Path.cwd()
    checkpoint=root/"evidence/step-200/parent.pt"
    expected="06ad7efdefa5ce8fa89e73591e18acff6ad02446eede72506c62682f3f9e680e"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==expected
    import shutil
    results={}
    with tempfile.TemporaryDirectory(prefix="cie-continuation-") as temp:
        isolated=Path(temp)
        for path in ("lab.py","transfer.py","corpus.py","model.py"):
            shutil.copy2(root/path,isolated/path)
        shutil.copytree(root/"corpus-v1",isolated/"corpus-v1")
        (isolated/"evidence/step-200").mkdir(parents=True)
        shutil.copy2(checkpoint,isolated/"evidence/step-200/parent.pt")
        for step in range(225,401,25):
            path=Path(f"evidence/step-{step:03d}/parent.pt")
            sprint=json.loads((root/path.parent/"sprint.json").read_text())
            audit=json.loads((root/path.parent/"audit.json").read_text())
            head=audit["head"]
            subprocess.run([sys.executable,"lab.py","train","--step",str(step-25),
                            "--strategy",sprint["strategy"],"--head",str(head[0]),str(head[1])],
                           cwd=isolated,check=True)
            a,oa,sa=load(isolated/path)
            b,ob,sb=load(root/path)
            wa,wb=oa.state_dict(),ob.state_dict()
            exact_opt=(wa["param_groups"]==wb["param_groups"]
                and wa["state"].keys()==wb["state"].keys()
                and all(torch.equal(wa["state"][i][k],v) for i,obj in wb["state"].items() for k,v in obj.items()))
            results[str(step)]=dict(strategy=sprint["strategy"],head=head,
                weights=torch.equal(vparam(a),vparam(b)),optimizer=exact_opt,rng=torch.equal(sa["rng"],sb["rng"]),
                sha256=hashlib.sha256((root/path).read_bytes()).hexdigest())
    save_json(root/"continuation_replay.json",results)
    for step,result in results.items():
        assert all(result[field] for field in ("weights","optimizer","rng")), (step,result)

if __name__=="__main__":
    run()
