"""IM01 Stage 2C: native ROM scheduling. Qualify IM-P v2 (programmed cell + ROM) and IM-T v4 (projected trained cell + ROM)
once each on the qual panel; complete-system accounting with the generic executor reported separately."""
import hashlib, inspect, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import account as AC, bench as BN, cells as CE, isa as IS, machine as MA, project as PJ, verify as VE
import run_stage1 as RS

OUT = Path(__file__).parent / "runs/stage2"; MOD = Path(__file__).parent / "models"
torch.set_num_threads(1)


class Wrap:
    def __init__(s, cell): s.ex = IS.Executor(cell)
    def op(s, *a): return s.ex.op(*a)


def qualify(cell):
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


def executor_bytes():
    used = ["run", "ext", "zeros", "shl", "add", "sub", "add_w", "sub_w", "cmp", "sel"]
    src = inspect.getsource(IS.Executor) + "".join(inspect.getsource(getattr(MA.Machine, n)) for n in used)
    import textwrap
    return AC._minified_bytes(textwrap.dedent(inspect.getsource(IS.Executor))) + sum(AC._minified_bytes(textwrap.dedent(inspect.getsource(getattr(MA.Machine, n)))) for n in used)


def profile(cell):
    out = {}
    for L in (8, 64):
        for op in ("ADD", "LT", "MUL", "DIVQ", "MODMUL"):
            A, B, C, M = BN.panel("dev", op, L, 8); ex = IS.Executor(cell); t0 = time.time()
            ex.op(op, BN.to_bits_fast(A, L), BN.to_bits_fast(B, L), torch.tensor(C, dtype=torch.float32), BN.to_bits_fast(M, L + 1))
            out[f"{op}|{L}"] = dict(instructions=ex.instructions, cell_evals_per_instance=ex.m.cell_evals / 8, passes=ex.m.passes,
                                    branch_passes=ex.branch_passes, seconds=time.time() - t0)
    return out


res = dict(rom_instructions=len(IS.ROM), rom_bits=IS.rom_bits(), bits_per_instruction=IS.BITS_PER_INSTR,
           executor_bytes=executor_bytes(), stage1_microcode_bytes=AC.controller_bytes())
# IM-P v2
cp = CE.ProgrammedCell()
# IM-T v4 = IM-T v3 projected cell
sd3 = torch.load(MOD / "IM-T.v3.pt"); base = RS.make_cell("T1b", (32, 2), 0)
base.load_state_dict({k[5:]: v for k, v in sd3.items() if k.startswith("base.")}); ct = PJ.ProjectedCell(base, sd3["codebook"])
for lin, ver, cell, parent in (("IM-P", 2, cp, "IM-P.v1.pt"), ("IM-T", 4, ct, "IM-T.v3.pt")):
    q = qualify(cell); prof = profile(cell)
    cellbits = AC.cell_params(cell if lin == "IM-P" else base)["encoded_bits"] + (0 if lin == "IM-P" else sd3["codebook"].numel() * 32)
    res[f"{lin}.v{ver}"] = dict(parent=parent, qualification=q, profile=prof, cell_bits=cellbits,
                               model_bits=cellbits + IS.rom_bits(), complete_bits=cellbits + IS.rom_bits() + 8 * res["executor_bytes"])
    sd = cell.state_dict(); f = MOD / f"{lin}.v{ver}.pt"; torch.save(dict(cell=sd, rom=IS.ROM, labels=IS.LABELS), f)
    (MOD / f"{lin}.v{ver}.lineage.json").write_text(json.dumps(dict(model=lin, version=ver, stage="IM01 Stage 2C", parent=parent,
        composition="cell + native ROM (ISA programs)", file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        rom_sha256=hashlib.sha256(json.dumps(IS.ROM).encode()).hexdigest(), qualified=q["_qualified"]), indent=1))
    print(lin, ver, "qualified", q["_qualified"], "fails", {k: v for k, v in q.items() if not k.startswith("_") and v[0] != v[1]}, flush=True)
OUT.mkdir(parents=True, exist_ok=True); (OUT / "stage2c.json").write_text(json.dumps(res, indent=1))
print({k: v for k, v in res.items() if not isinstance(v, dict)})
