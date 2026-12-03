"""Frozen test of query switches with fixed values and positions."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from fresh_corpus import render,value_pool,panel
from lab import evaluate,load,save_json

witnesses=(
    ("bind","Team M uses [{a}] while team N uses [{b}]. Name team M's code.",
            "Team M uses [{b}] while team N uses [{a}]. Name team N's code."),
    ("retrieve","The top line reads [{a}]. The low line reads [{b}]. Read the top line.",
                "The top line reads [{b}]. The low line reads [{a}]. Read the low line."),
    ("correct","Draft C says [{a}]. Draft D says [{b}]. What does draft C say?",
               "Draft C says [{b}]. Draft D says [{a}]. What does draft D say?"),
    ("compose","The lamp is in crate [{a}], the fan in crate [{b}]. Locate the lamp.",
               "The lamp is in crate [{b}], the fan in crate [{a}]. Locate the fan."),
)

def rows():
    rng=random.Random(761840)
    prior={r["referent"] for pair in panel("test") for r in pair if len(r["referent"])>1}
    result=[]
    for family,left,right in witnesses:
        for n in (1,2,3):
            values=[v for v in value_pool(n,"test") if v not in prior]
            for a,b in zip(*(iter(rng.sample(values,8)),)*2):
                result.extend((render((family,left),a,b),render((family,right),b,a)))
    assert len({r["prompt"] for r in result})==len(result)
    return result

def digest(items):
    return hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("action",choices=("freeze","evaluate"))
    args.add_argument("--step",type=int,default=700)
    args.add_argument("--compare-step",type=int)
    opt=args.parse_args()
    examples=rows()
    p=Path("frozen_role_stress.json")
    marker={"sha256":digest(examples),"items":len(examples),"step":opt.step}
    if opt.action=="freeze":
        with p.open("x") as f:
            f.write(json.dumps(marker,indent=2)+"\n")
    else:
        assert marker==json.loads(p.read_text())
        for step in range(425,opt.step+1,25):
            diary=json.loads(Path(f"evidence/step-{step:03d}/fresh_sprint.json").read_text())
            prompts={e["prompt"] for b in diary["exposure"] for e in b}
            assert not prompts.intersection(r["prompt"] for r in examples)
        dest=Path(f"evidence/step-{opt.step:03d}")
        model_step=opt.step if opt.compare_step is None else opt.compare_step
        model=load(Path(f"evidence/step-{model_step:03d}/parent.pt"))[0]
        result=evaluate(model,examples,generate=True)
        outputs={r["prompt"]:r["exact"] for r in result["examples"]}
        result["both"]=sum(outputs[examples[i]["prompt"]] and outputs[examples[i+1]["prompt"]]
                           for i in range(0,len(examples),2))
        result["length_counts"]={n:sum(outputs[r["prompt"]] for r in examples if len(r["referent"])==n)
                                 for n in (1,2,3)}
        result["sha256"]=marker["sha256"]
        result["model_step"]=model_step
        filename="role_stress_test.json" if opt.compare_step is None else f"role_stress_test_at{model_step}.json"
        save_json(dest/filename,result)
        print({k:v for k,v in result.items() if k!="examples"})
