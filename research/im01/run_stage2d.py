"""IM01 Stage 2D: Level-2 expression benchmark. IM-P v3 = ProgrammedCell + ROM v2; IM-T v5 = IM-T v4 cell + ROM v2.
One use of the Level-2 qual panel (seed range 3xxxx) per model; F1 is the familiar dev diagnostic (1xxxx)."""
import hashlib, json, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from im01 import bench as BN, cells as CE, expr as EX, project as PJ
import run_stage1 as RS

torch.set_num_threads(1)
OUT = Path(__file__).parent / "runs/stage2"; MOD = Path(__file__).parent / "models"
which = sys.argv[1]                       # "P" or "T"
N_EXPR = {"F1": 10, "F2": 20, "F3": 20, "F4": 20, "F5": 20}; ROWS = 32


def make():
    if which == "P": return CE.ProgrammedCell(), "IM-P", 3, "IM-P.v2.pt"
    if which == "H":
        sdh = torch.load(MOD / "IM-H.v2.pt"); bh = RS.make_cell("H1c", 16, 3)
        bh.load_state_dict({k[5:]: v for k, v in sdh.items() if k.startswith("base.")})
        return PJ.ProjectedCell(bh, sdh["codebook"]), "IM-H", 4, "IM-H.v3.pt"
    sd3 = torch.load(MOD / "IM-T.v3.pt"); base = RS.make_cell("T1b", (32, 2), 0)
    base.load_state_dict({k[5:]: v for k, v in sd3.items() if k.startswith("base.")})
    return PJ.ProjectedCell(base, sd3["codebook"]), "IM-T", 5, "IM-T.v4.pt"


cell, lin, ver, parent = make(); res = {}; fails = []
for fam in ["F1", "F2", "F3", "F4", "F5"]:
    for W in (8, 16, 32):
        seed = (10000 if fam == "F1" else 30000) + 100 * W + ["F1", "F2", "F3", "F4", "F5"].index(fam)
        rng = random.Random(seed); ok = tot = und_rows = 0; rej = 0; t0 = time.time(); instr = cev = br = 0; depths = []
        for e in range(N_EXPR[fam]):
            t, r = EX.gen_family(fam, rng, W); rej += r; depths.append(EX.depth(t))
            vals = [[rng.randint(-(1 << (W - 1)), (1 << (W - 1)) - 1) for _ in range(4)] for _ in range(ROWS)]
            env = {i: BN.to_bits([v[i] for v in vals], W) for i in range(4)}
            ex = EX.ExprExecutor(cell); val, und = ex.evaluate(EX.compile_tokens(t), env)
            instr += ex.instructions; cev += ex.m.cell_evals; br += ex.branch_passes
            got = BN.from_bits(val); und = und.round().long().tolist()
            for k in range(ROWS):
                ref = EX.ref_strict(t, {i: vals[k][i] for i in range(4)}); und_rows += ref is None
                good = (und[k] == 1) if ref is None else (und[k] == 0 and got[k] == ref)
                ok += good; tot += 1
                if not good: fails.append(dict(fam=fam, W=W, expr=repr(t), row=vals[k], ref=ref, got=got[k], und=und[k]))
        res[f"{fam}|{W}"] = dict(correct=ok, n=tot, undefined_rows=und_rows, rejected_for_width=rej, depth_range=[min(depths), max(depths)],
                                 instructions_per_expr=instr / N_EXPR[fam], cell_evals_per_row=cev / N_EXPR[fam] / ROWS,
                                 branch_passes_per_expr=br / N_EXPR[fam], seconds=time.time() - t0,
                                 panel="dev" if fam == "F1" else "qual")
        print(lin, fam, W, ok, "/", tot, res[f"{fam}|{W}"]["seconds"], flush=True)
held = [v for k, v in res.items() if not k.startswith("F1")]
summary = dict(model=f"{lin}.v{ver}", parent=parent, rom_instructions=len(EX.ROM2), rom_bits=EX.rom2_bits(),
               bits_per_instruction=EX.BITS_PER_INSTR_V2, heldout_exact=all(v["correct"] == v["n"] for v in held),
               results=res, failures=fails[:50], n_failures=len(fails))
OUT.mkdir(parents=True, exist_ok=True); (OUT / f"stage2d_{lin}.json").write_text(json.dumps(summary, indent=1))
f = MOD / f"{lin}.v{ver}.pt"; torch.save(dict(cell=cell.state_dict(), rom=EX.ROM2, labels=EX.LABELS2), f)
(MOD / f"{lin}.v{ver}.lineage.json").write_text(json.dumps(dict(model=lin, version=ver, stage="IM01 Stage 2D", parent=parent,
    composition="cell (unchanged from parent) + ROM v2 (ROM v1 prefix unchanged + EXPR module)",
    file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), rom_sha256=hashlib.sha256(json.dumps(EX.ROM2).encode()).hexdigest(),
    level2_heldout_exact=summary["heldout_exact"], level1_note="Level-1 qualification inherited from parent: ROM v1 is an unchanged prefix"), indent=1))
print("heldout_exact", summary["heldout_exact"], "failures", len(fails))
