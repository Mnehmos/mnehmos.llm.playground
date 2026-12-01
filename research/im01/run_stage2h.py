"""IM01 addendum 2C/2D-H: IM-H v3 = IM-H v2 projected cell + ROM v1; one Level-1 qual use (protocol of run_stage2c.py)."""
import hashlib, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import bench as BN, isa as IS, project as PJ, verify as VE
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage2"; MOD = Path(__file__).parent / "models"


class Wrap:
    def __init__(s, cell): s.ex = IS.Executor(cell)
    def op(s, *a): return s.ex.op(*a)


def qualify(cell):   # identical cells to run_stage2c.qualify
    mach = Wrap(cell); q = {}; t0 = time.time()
    for L in (4, 8):
        for op in BN.OPS:
            A, B, C, M = BN.exhaustive(op, L); ok, n = VE.evaluate(mach, op, A, B, C, M, L); q[f"{op}|exh{L}"] = [ok, n]
    for L in (16, 64, 256):
        for op in BN.OPS:
            A, B, C, M = BN.panel("qual", op, L, 256); ok, n = VE.evaluate(mach, op, A, B, C, M, L); q[f"{op}|{L}"] = [ok, n]
    for op in BN.SINGLE_PASS:
        A, B, C, M = BN.panel("qual", op, 1024, 256); ok, n = VE.evaluate(mach, op, A, B, C, M, 1024); q[f"{op}|1024"] = [ok, n]
    q["_qualified"] = all(v[0] == v[1] for k, v in q.items() if not k.startswith("_")); q["_seconds"] = time.time() - t0
    return q


sd = torch.load(MOD / "IM-H.v2.pt"); base = RS.make_cell("H1c", 16, 3)
base.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("base.")}); cell = PJ.ProjectedCell(base, sd["codebook"])
q = qualify(cell)
f = MOD / "IM-H.v3.pt"; torch.save(dict(cell=cell.state_dict(), rom=IS.ROM, labels=IS.LABELS), f)
(MOD / "IM-H.v3.lineage.json").write_text(json.dumps(dict(model="IM-H", version=3, stage="IM01 addendum 2C/2D-H", parent="IM-H.v2.pt",
    composition="IM-H v2 projected cell + native ROM v1", file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
    rom_sha256=hashlib.sha256(json.dumps(IS.ROM).encode()).hexdigest(), qualified=q["_qualified"]), indent=1))
OUT.mkdir(parents=True, exist_ok=True); (OUT / "stage2h.json").write_text(json.dumps(dict(qualification=q, cell_bits=11936, codebook_bits=864,
    rom_bits=IS.rom_bits()), indent=1))
print("IM-H 3 qualified", q["_qualified"], {k: v for k, v in q.items() if not k.startswith("_") and v[0] != v[1]})
