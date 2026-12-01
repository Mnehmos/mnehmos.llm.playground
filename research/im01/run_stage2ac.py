"""IM01 Stage 2A-C: corrected (constant-c) certificate for IM-H v2 and IM-T v3; one-time qualification of IM-H v2 if certified."""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import project as PJ
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage2"; MOD = Path(__file__).parent / "models"; res = {}
for name, kind, cfg, seed in (("IM-H.v2", "H1c", 16, 3), ("IM-T.v3", "T1b", (32, 2), 0)):
    sd = torch.load(MOD / f"{name}.pt"); base = RS.make_cell(kind, cfg, seed)
    base.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("base.")}); pc = PJ.ProjectedCell(base, sd["codebook"])
    cert = PJ.certify_product_fixed_c(pc); ok = all(v["certified"] for v in cert.values()); res[name] = dict(certificate_fixed_c=cert, certified=ok)
    if ok and name == "IM-H.v2":
        t0 = time.time(); q = RS.qualify_cell(pc); res[name].update(qualification=q, qual_seconds=time.time() - t0)
        lin = json.loads((MOD / "IM-H.v2.lineage.json").read_text())
        lin["addendum_2A-C"] = dict(certified_fixed_c=True, qualified=q["_qualified"], record="runs/stage2/stage2ac.json")
        (MOD / "IM-H.v2.lineage.json").write_text(json.dumps(lin, indent=1))
        print(name, "qualified", q["_qualified"], {k: v for k, v in q.items() if not k.startswith("_") and v[0] != v[1]}, flush=True)
OUT.mkdir(parents=True, exist_ok=True); (OUT / "stage2ac.json").write_text(json.dumps(res, indent=1, default=str))
