"""3A-2 comparison: shortcut agreement of the saved 2C-L policies, with the identical measurement (seeds 21000+...)."""
import json, sys
from pathlib import Path
import torch
sys.argv = ["x"]                       # run_stage3a2 module body: import definitions only (no seeds -> no training)
sys.path.insert(0, str(Path(__file__).parent))
src = open(Path(__file__).parent / "run_stage3a2.py").read(); src = src[:src.index("res = {}\nrng = random.Random(1)")]
g = {"__file__": str(Path(__file__).parent / "run_stage3a2.py")}; exec(compile(src, "run_stage3a2_defs", "exec"), g)
out = {}
for s in (0, 1, 2):
    pol = g["Policy"](); pol.load_state_dict(torch.load(Path(__file__).parent / f"runs/stage2/stage2cl_policy_seed{s}.pt")); pol.eval()
    out[f"seed{s}"] = g["shortcut_agreement"](pol, s)
    print(s, {n: {h: round(v, 2) for h, v in d.items()} for n, d in out[f"seed{s}"].items()}, flush=True)
(Path(__file__).parent / "runs/stage3/stage3a2_baseline_2cl.json").write_text(json.dumps(out, indent=1))
