"""IM01 Stage 2G: complete-system accounting for every Stage-2 model (collates 2A/2C/2D/2E records; no new evaluation)."""
import inspect, json, sys, textwrap
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from im01 import account as AC, construct as CO, expr as EX, isa as IS, machine as MA

R = Path(__file__).parent / "runs/stage2"; ld = lambda f: json.loads((R / f).read_text())
mb = lambda obj: AC._minified_bytes(textwrap.dedent(inspect.getsource(obj)))
HELP = ["run", "ext", "zeros", "shl", "add", "sub", "add_w", "sub_w", "cmp", "sel"]
exec_v1 = mb(IS.Executor) + sum(mb(getattr(MA.Machine, n)) for n in HELP)
exec_v2 = exec_v1 + mb(EX.ExprExecutor)            # the evaluator executor adds TOK/PUSH/POP/LDV/STV (it re-states run())
gen_b = mb(CO)
c = ld("stage2c.json")
rows = []
def row(model, cell_bits, codebook_bits, rom_bits, executor_bytes, generator_bytes=0, note=""):
    tot = cell_bits + codebook_bits + rom_bits + 8 * executor_bytes + 8 * generator_bytes
    rows.append(dict(model=model, cell_bits=cell_bits, codebook_bits=codebook_bits, rom_bits=rom_bits,
                     generic_executor_bytes=executor_bytes, strategy_generator_bytes=generator_bytes, complete_bits=tot,
                     shares=dict(cell=cell_bits / tot, codebook=codebook_bits / tot, rom_math_procedures=rom_bits / tot,
                                 generic_executor=8 * executor_bytes / tot, strategy_generator=8 * generator_bytes / tot), note=note))
stage1_ctrl = AC.controller_bytes()
row("IM-P.v1 (Stage 1 reference)", 915, 0, 0, 0, note=f"Stage-1 microcode {stage1_ctrl} bytes counted as controller (98%)")
rows[-1]["complete_bits"] = 915 + 8 * stage1_ctrl; rows[-1]["shares"] = dict(cell=915 / rows[-1]["complete_bits"], microcode=8 * stage1_ctrl / rows[-1]["complete_bits"])
row("IM-P.v2", 915, 0, IS.rom_bits(), exec_v1)
row("IM-T.v4", 52416, 576, IS.rom_bits(), exec_v1, note="codebook 9x2 fp32 from IM-T.v3")
row("IM-P.v3", 915, 0, EX.rom2_bits(), exec_v2, note="ROM v2 at 39 bits/instruction")
row("IM-T.v5", 52416, 576, EX.rom2_bits(), exec_v2)
row("IM-P.v3 + construction (2E)", 915, 0, EX.rom2_bits(), exec_v2, gen_b, note="strategy generator: programmed, counted")
out = dict(rows=rows, executor_v1_bytes=exec_v1, executor_v2_bytes=exec_v2, strategy_generator_bytes=gen_b,
           level1_profile_IM_P_v2=c["IM-P.v2"]["profile"], level1_profile_IM_T_v4=c["IM-T.v4"]["profile"],
           working_memory=dict(registers_v1=32, registers_v2=64, call_stack_max_depth=3,
                               note="register widths are static functions of operand width; value stack depth <= expression size"))
for f in ("stage2d_IM-P.json", "stage2d_IM-T.json", "stage2e.json"):
    if (R / f).exists(): out[f] = "present"
(R / "stage2g.json").write_text(json.dumps(out, indent=1))
for r in rows: print(r["model"], r["complete_bits"], {k: round(v, 3) for k, v in r["shares"].items()})
