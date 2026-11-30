"""CIE-IM01 Stage 3B/3C: recurrence discovery within supplied schemas, falsification by executing the system's own compiled
procedure, and native integration (compiled procedures appended to the ROM, run by the generic executor).

Labelled components:
  * schemas S1/S2/S3 and their loop templates: PROGRAMMED (supplied inductive bias, counted)
  * the expression -> ISA compiler: PROGRAMMED (counted); it emits the EXPR handlers specialised to one expression
  * step function g and base case c: DISCOVERED from oracle observations (neural enumeration, 2E engine)
"""
from __future__ import annotations

import torch

from . import bench as BN
from . import construct as CO
from . import expr as EX
from . import isa as IS

# ---------------------------------------------------------------- expression -> ISA (postfix over the value stack)
SLOT = {"x": 0, "a": 1, "beta": 2, "m": 3, "b": 5, "n": 2}


def compile_expr(e, varslots):
    """e uses ("VAR", k) with k indexing `varslots` (env slot numbers)."""
    h = e[0]
    if h == "VAR": return [("CONST", 35, varslots[e[1]]), ("LDV", 35, 35), ("PUSH", 35)]
    if h == "NUM": return [("CONST", 34, e[1]), ("PUSH", 34)]
    if h == "ABS": return compile_expr(e[1], varslots) + [("POP", 20), ("CALL", "ABS"), ("PUSH", 24)]
    code = compile_expr(e[1], varslots) + compile_expr(e[2], varslots) + [("POP", 1), ("POP", 0)]
    if h == "ADD": return code + [("ADD", 4, 0, 1), ("PUSH", 4)]
    if h == "SUB": return code + [("SUB", 4, 0, 1), ("PUSH", 4)]
    if h == "MUL": return code + [("CALL", "MULH"), ("PUSH", 4)]
    if h == "MOD": return code + [("CALL", "EQW"), ("CALL", "DIVMOD"), ("SEL", 47, 5, 48, 47), ("PUSH", 28)]
    if h == "MIN": return code + [("CMP", 6, 0, 1), ("SEL", 4, 6, 0, 1), ("PUSH", 4)]
    if h == "MAX": return code + [("CMP", 6, 0, 1), ("SEL", 4, 6, 1, 0), ("PUSH", 4)]
    raise ValueError(h)


# variable order used by enumeration for each schema (index k of ("VAR", k))
VARS = {"S1": ["x", "a", "beta", "m"], "S2": ["x", "a", "b"], "S3": ["x", "a", "n"]}
BASEVARS = {"S1": ["a", "m"], "S2": ["a"], "S3": ["a"]}


def template(schema, name, c, g):
    """Loop template (programmed) with the discovered c, g compiled in. Inputs: env slot 1 = a, 5 = b (or n), 3 = m."""
    gs = [SLOT[v] for v in VARS[schema]]; cs = [SLOT[v] for v in BASEVARS[schema]]
    L = lambda s: f"{name}_{s}"
    init = [("CBIT", 47, 0), ("CBIT", 48, 1), ("CONST", 61, 1), ("CONST", 65, 0)]
    if schema == "S1":
        return [f"{name}:", *init, *compile_expr(c, cs), ("POP", 60),
                ("CONST", 35, 5), ("LDV", 62, 35), ("WIDTH", 63, 62), ("SUBW", 63, 63, 61),
                f"{L('L')}:", ("GETBIT", 64, 62, 63), ("CONST", 10, 2), ("ZERO", 66, 10), ("SETB", 66, 65, 64),
                ("CONST", 35, 0), ("STV", 35, 60), ("CONST", 35, 2), ("STV", 35, 66), *compile_expr(g, gs), ("POP", 60),
                ("CMP", 67, 63, 65), ("BR", 68, L("D")), ("SUBW", 63, 63, 61), ("JMP", L("L")),
                f"{L('D')}:", ("MOV", 4, 60), ("MOV", 5, 47), ("HALT",)]
    if schema == "S2":
        return [f"{name}:", *init, ("CONST", 35, 1), ("LDV", 70, 35), ("CONST", 35, 5), ("LDV", 71, 35),
                ("WIDTH", 90, 71), ("ADDW", 73, 90, 90), ("ADDW", 73, 73, 61), ("ADDW", 73, 73, 61), ("CONST", 74, 0),
                f"{L('D1')}:", ("PUSH", 70), ("PUSH", 71), ("CMP", 76, 71, 65),
                ("MOV", 0, 70), ("MOV", 1, 71), ("CALL", "EQW"), ("CALL", "DIVMOD"),
                ("SEL", 78, 77, 70, 71), ("SEL", 79, 77, 71, 28), ("EXTI", 70, 78, 90), ("EXTI", 71, 79, 90),
                ("ADDW", 74, 74, 61), ("CMP", 80, 74, 73), ("BR", 80, L("D1")),
                ("CONST", 35, 1), ("STV", 35, 70), *compile_expr(c, cs), ("POP", 60), ("CONST", 74, 0),
                f"{L('D2')}:", ("POP", 71), ("POP", 70), ("CMP", 76, 71, 65),
                ("CONST", 35, 0), ("STV", 35, 60), ("CONST", 35, 1), ("STV", 35, 70), ("CONST", 35, 5), ("STV", 35, 71),
                *compile_expr(g, gs), ("POP", 81), ("SEL", 60, 77, 60, 81),
                ("ADDW", 74, 74, 61), ("CMP", 80, 74, 73), ("BR", 80, L("D2")),
                ("MOV", 4, 60), ("MOV", 5, 47), ("HALT",)]
    if schema == "S3":
        return [f"{name}:", *init, ("CONST", 35, 1), ("LDV", 70, 35), ("CONST", 35, 5), ("LDV", 71, 35),
                *compile_expr(c, cs), ("POP", 60),
                ("WIDTH", 72, 71), ("SUBW", 72, 72, 61), ("SHLI", 75, 61, 72), ("SUBW", 75, 75, 61), ("CONST", 76, 1),
                f"{L('L')}:", ("CMP", 77, 76, 71),
                ("CONST", 35, 0), ("STV", 35, 60), ("CONST", 35, 2), ("STV", 35, 76), *compile_expr(g, gs), ("POP", 81),
                ("SEL", 60, 79, 60, 81), ("ADDW", 76, 76, 61), ("CMP", 82, 76, 75), ("BR", 82, L("L")), ("BR", 83, L("L")),
                ("MOV", 4, 60), ("MOV", 5, 47), ("HALT",)]
    raise ValueError(schema)


def build_rom(procs):
    """procs: list of source blocks. Returns (rom, labels); ROM v2 is asserted to be an unchanged prefix."""
    rom, labels = IS.assemble(IS.SRC + EX.EXPR_SRC + [x for p in procs for x in p])
    assert rom[:len(EX.ROM2)] == EX.ROM2
    return rom, labels


class ProcExecutor(EX.ExprExecutor):
    """ExprExecutor whose ROM includes appended procedures; runs a procedure entry instead of the token evaluator."""

    def __init__(self, cell, rom, labels):
        super().__init__(cell); self.rom = rom; self.labels = labels

    def run_proc(self, entry, env):
        saved = EX.LABELS2
        try:
            EX.LABELS2 = dict(self.labels); EX.LABELS2["EVAL"] = self.labels[entry]   # start pc; same generic loop
            return self.evaluate([], env)
        finally:
            EX.LABELS2 = saved


# ---------------------------------------------------------------- observation rows from the oracle
def rows_for(schema, f, inputs):
    """Recursion rows (variables in VARS order) and targets y, from oracle queries. Returns (cols, y, queries)."""
    cols = {k: [] for k in range(len(VARS[schema]))}; y = []; q = 0
    for a, b, m in inputs:
        if schema == "S1": x = f(a, b // 2, m); vals = [x, a, b % 2, m]
        elif schema == "S2":
            if b == 0: continue
            x = f(b, a % b, m); vals = [x, a, b]
        else:
            if b == 0: continue
            x = f(a, b - 1, m); vals = [x, a, b]
        for k, v in enumerate(vals): cols[k].append(v)
        y.append(f(a, b, m)); q += 2
    return cols, y, q


def base_rows(schema, f, inputs):
    cols = {k: [] for k in range(len(BASEVARS[schema]))}; y = []
    for a, _, m in inputs:
        vals = [a, m] if schema == "S1" else [a]
        for k, v in enumerate(vals): cols[k].append(v)
        y.append(f(a, 0, m))
    return cols, y, len(y)


def chain(schema, a, b, m, cap=8):
    """Inputs along the recursion descent of (a, b) (used to turn a counterexample into observation rows)."""
    out = []
    if schema == "S1":
        while b > 0 and len(out) < cap: out.append((a, b, m)); b //= 2
    elif schema == "S2":
        while b > 0 and len(out) < cap: out.append((a, b, m)); a, b = b, a % b
    else:
        while b > 0 and len(out) < cap: out.append((a, b, m)); b -= 1
    return out


def smallest_consistent(engine, cols, y, max_size, require_x=False):
    if not y: return None, 0
    LIM = CO.LIM
    if any(abs(v) >= LIM for v in y) or any(abs(v) >= LIM for c in cols.values() for v in c): return None, 0
    want = (tuple(y), True) if require_x else tuple(y)
    idx, pool, gen = CO.enumerate_pool(engine, None, None, None, max_size, envd=cols, stop_value=want,
                                       flag_var=0 if require_x else None)
    hit = idx.get(want)
    return (hit[0] if hit else None), gen
