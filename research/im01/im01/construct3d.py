"""CIE-IM01 Stage 3D: discovered procedures (3B records, unmodified) as construction primitives.

GCD(u, v) = gcd(|u|, |v|) from the discovered S2 procedure; POPC(u) = popcount(|u|) from the discovered S1 procedure.
Both are executed as native ROM procedures on the neural machine, inside candidate evaluation and in held-out runs.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from . import bench as BN
from . import construct as CO
from . import discover as DI

REC = Path(__file__).resolve().parent.parent / "runs/stage3"


def load_discovered():
    g = json.loads((REC / "stage3b_gcd.json").read_text()); p = json.loads((REC / "stage3b_popcount.json").read_text())
    assert g["accepted_schema"] == "S2" and p["accepted_schema"] == "S1"
    return dict(GCD=("S2", ast.literal_eval(g["c"]), ast.literal_eval(g["g"])),
                POPC=("S1", ast.literal_eval(p["c"]), ast.literal_eval(p["g"])))


DISC = load_discovered()


def proc_blocks(ret=False):
    """Procedure sources: entry P_GCD / P_POPC (HALT, for engine use) or R_GCD / R_POPC (RET, callable)."""
    out = []
    for name, (schema, c, g) in DISC.items():
        blk = DI.template(schema, ("R_" if ret else "P_") + name, c, g)
        if ret:
            assert blk[-1] == ("HALT",); blk = blk[:-1] + [("RET",)]
        out.append(blk)
    return out


ROM_P, LAB_P = DI.build_rom(proc_blocks(False))


class Engine3D(CO.Engine):
    """Engine with the discovered primitives. Values of GCD/POPC are computed by running the discovered procedures."""

    def __init__(self, cell, chunk=120000, proc_chunk=12000):
        super().__init__(cell, chunk); self.cell = cell; self.proc_chunk = proc_chunk; self.proc_evals = 0

    def _run(self, entry, A, B):
        outs = []
        for s in range(0, A.shape[0], self.proc_chunk):
            a = A[s:s + self.proc_chunk]; b = B[s:s + self.proc_chunk]
            env = {1: a, 5: b, 3: torch.zeros(a.shape[0], 8)}
            ex = DI.ProcExecutor(self.cell, ROM_P, LAB_P); val, _ = ex.run_proc(entry, env); self.proc_evals += ex.m.cell_evals
            outs.append(CO.Machine.ext(val, CO.W) if val.shape[1] < CO.W else val[:, :CO.W])
        return torch.cat(outs)

    def apply(self, op, X, Y=None):
        if op not in ("GCD", "POPC"): return super().apply(op, X, Y)
        n, E, _ = X.shape; X2 = X.reshape(n * E, CO.W)
        ax = self.m.abs(X2)[:, :CO.W]                                     # neural |u|; values < 2^28 so truncation is exact
        if op == "GCD":
            ay = self.m.abs(Y.reshape(n * E, CO.W))[:, :CO.W]; T = self._run("P_GCD", ax, ay)
        else:
            T = self._run("P_POPC", torch.zeros_like(ax), ax)
        V = CO.decode(T); self.candidates += n
        return T.reshape(n, E, CO.W), V.reshape(n, E), ~(V.abs() >= CO.LIM).reshape(n, E).any(1)


# ---------------------------------------------------------------- native compilation of constructed programs
VSLOT = [10, 11, 12]          # program variables a, b, m live in env slots 10-12 (procedures use slots 0-5)


def compile3d(e):
    h = e[0]
    if h == "VAR": return [("CONST", 35, VSLOT[e[1]]), ("LDV", 35, 35), ("PUSH", 35)]
    if h == "NUM": return [("CONST", 34, e[1]), ("PUSH", 34)]
    absd = [("POP", 20), ("CALL", "ABS"), ("PUSH", 24)]
    if h == "ABS": return compile3d(e[1]) + absd
    if h == "POPC":
        return compile3d(e[1]) + absd + [("POP", 91), ("CONST", 35, 5), ("STV", 35, 91),
                                         ("PUSH", 47), ("CALL", "R_POPC"), ("POP", 47), ("PUSH", 4)]
    if h == "GCD":
        return compile3d(e[1]) + absd + compile3d(e[2]) + absd + [
            ("POP", 1), ("POP", 0), ("CALL", "EQW"), ("CONST", 35, 1), ("STV", 35, 0), ("CONST", 35, 5), ("STV", 35, 1),
            ("PUSH", 47), ("CALL", "R_GCD"), ("POP", 47), ("PUSH", 4)]
    code = compile3d(e[1]) + compile3d(e[2]) + [("POP", 1), ("POP", 0)]
    tail = {"ADD": [("ADD", 4, 0, 1), ("PUSH", 4)], "SUB": [("SUB", 4, 0, 1), ("PUSH", 4)],
            "MUL": [("CALL", "MULH"), ("PUSH", 4)],
            "MOD": [("CALL", "EQW"), ("CALL", "DIVMOD"), ("SEL", 47, 5, 48, 47), ("PUSH", 28)],
            "MIN": [("CMP", 6, 0, 1), ("SEL", 4, 6, 0, 1), ("PUSH", 4)],
            "MAX": [("CMP", 6, 0, 1), ("SEL", 4, 6, 1, 0), ("PUSH", 4)]}[h]
    return code + tail


def program_rom(e):
    main = ["MAIN3D:", ("CBIT", 47, 0), ("CBIT", 48, 1), *compile3d(e), ("POP", 4), ("MOV", 5, 47), ("HALT",)]
    return DI.build_rom(proc_blocks(True) + [main])


def run_program(cell, e, a, b, m, w=8):
    rom, lab = program_rom(e)
    env = {10: BN.to_bits(list(a), w), 11: BN.to_bits(list(b), w), 12: BN.to_bits(list(m), w),
           0: torch.zeros(len(a), 2), 1: torch.zeros(len(a), 2), 2: torch.zeros(len(a), 2), 3: torch.zeros(len(a), 8), 5: torch.zeros(len(a), 2)}
    ex = DI.ProcExecutor(cell, rom, lab); val, und = ex.run_proc("MAIN3D", env)
    return BN.from_bits(val), und.round().long().tolist(), ex.m.cell_evals
