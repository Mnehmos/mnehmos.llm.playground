"""IM01 Stage 2A: projected canonical cells -> certification -> (if certified) one-time qualification; lineage records."""
import hashlib, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import account as AC, project as PJ
import run_stage1 as RS

OUT = Path(__file__).parent / "runs/stage2"; M = Path(__file__).parent / "models"
torch.set_num_threads(1); OUT.mkdir(parents=True, exist_ok=True)
res = {}
for lin, ver, kind, cfg, src in (("IM-T", 3, "T1b", (32, 2), "IM-T.v2.pt"), ("IM-H", 2, "H1c", 16, "IM-H.v1.pt")):
    base = RS.make_cell(kind, cfg, 0); base.load_state_dict(torch.load(M / src)); base.eval()
    cb = PJ.build_codebook(base); cell = PJ.ProjectedCell(base, cb)
    cert = PJ.certify_product(cell); certified = all(v["certified"] for v in cert.values())
    entry = dict(parent=src, codebook_shape=list(cb.shape), codebook_bits=cb.numel() * 32, certificate=cert, certified=certified)
    if certified:
        t0 = time.time(); entry["qualification"] = RS.qualify_cell(cell); entry["qual_seconds"] = time.time() - t0
    sd = cell.state_dict(); f = M / f"{lin}.v{ver}.pt"; torch.save(sd, f)
    lineage = dict(model=lin, version=ver, stage="IM01 Stage 2A", parent=src, cell_class="ProjectedCell(" + type(base).__name__ + ")",
                   state_sha256=RS.sha_state(sd), file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                   certified_all_lengths=certified, qualified=entry.get("qualification", {}).get("_qualified"))
    (M / f"{lin}.v{ver}.lineage.json").write_text(json.dumps(lineage, indent=1))
    entry["params"] = AC.cell_params(base); res[f"{lin}.v{ver}"] = entry
    print(lin, ver, "certified", certified, "qualified", lineage["qualified"], flush=True)
(OUT / "stage2a.json").write_text(json.dumps(res, indent=1))
