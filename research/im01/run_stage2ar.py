"""IM01 Stage 2A-R: counterexample-guided repair of IM-H (addendum 2A-R)."""
import hashlib, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import project as PJ, repair as RP
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage2"; MOD = Path(__file__).parent / "models"
sd = torch.load(MOD / "IM-H.v2.pt"); base = RS.make_cell("H1c", 16, 3)
base.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("base.")}); pc = PJ.ProjectedCell(base, sd["codebook"])
g = torch.Generator().manual_seed(6); cex = []; log = []; evals = 0; t0 = time.time(); certified = False
for rnd in range(8):
    w = RP.find_witness(pc)
    cert = PJ.certify_product(pc); ok = all(v["certified"] for v in cert.values())
    log.append(dict(round=rnd, certified=ok, witness=None if w is None else dict(op=w[0], A=w[1], B=w[2], c=w[3]),
                    cert={k: dict(certified=v["certified"], reason=v["reason"], margin=v["worst_output_margin"],
                                  ratio=v["worst_projection_ratio"]) for k, v in cert.items()}, codebook=list(pc.codebook.shape)))
    print(json.dumps(log[-1])[:400], flush=True)
    if ok: certified = True; break
    if w is None: break
    cex.append(RP.make_cex(*w, g)); evals += RP.finetune_st(pc, cex)
    pc = PJ.ProjectedCell(base, PJ.build_codebook(base))
res = dict(rounds=log, certified=certified, extra_cell_evals=evals, seconds=time.time() - t0, codebook_shape=list(pc.codebook.shape))
if certified:
    q = RS.qualify_cell(pc)
    res["qualification"] = q
    f = MOD / "IM-H.v3.pt"; torch.save(pc.state_dict(), f)
    (MOD / "IM-H.v3.lineage.json").write_text(json.dumps(dict(model="IM-H", version=3, stage="IM01 Stage 2A-R", parent="IM-H.v2.pt",
        composition="hybrid cell (repaired by counterexample-guided fine-tuning) + projection codebook",
        file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), qualified=q.get("_qualified")), indent=1))
OUT.mkdir(parents=True, exist_ok=True); (OUT / "stage2ar.json").write_text(json.dumps(res, indent=1, default=str))
print("certified", certified, "qualified", res.get("qualification", {}).get("_qualified"))
