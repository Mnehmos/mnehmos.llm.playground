"""CIE-IM01 Stage 2D: native postfix expression evaluator (ROM v2 = ROM v1 prefix, unchanged, + EXPR module).

The expression text is DATA (a token list, identical for all rows of a batch); rows are independent variable assignments.
Token dispatch is a chain of neural CMP(code, k) + BR on the EQ bit. The executor adds only data-transport instructions:
TOK (read token ip), PUSH/POP (value stack), LDV/STV (variable environment addressed by index).
Encoding of ROM v2: opcode 5 + four 6-bit register fields + 10-bit immediate = 39 bits/instruction (whole ROM).
"""
from __future__ import annotations

import random

import torch

from . import isa as IS
from .isa import Executor

CODES = ["END", "NUM", "VAR", "LET", "ADD", "SUB", "MUL", "DIVQ", "MOD", "MIN", "MAX", "ABSDIFF", "NEG", "ABS",
         "LT", "EQ", "GT", "POW"]
K = {c: i for i, c in enumerate(CODES)}
BIN = ["ADD", "SUB", "MUL", "DIVQ", "MOD", "MIN", "MAX", "ABSDIFF", "LT", "EQ", "GT"]
UN = ["NEG", "ABS"]
BITS_PER_INSTR_V2 = 5 + 4 * 6 + 10

_pop2 = [("POP", 1), ("POP", 0)]
_next = [("JMP", "ENEXT")]
EXPR_SRC = [
    "EVAL:", ("CONST", 32, 0), ("CONST", 39, 1), ("CBIT", 47, 0), ("CBIT", 48, 1), ("CONST", 53, 2),
    "ELOOP:", ("TOK", 33, 34, 32),
    *[x for c in CODES for x in (("CONST", 35, K[c]), ("CMP", 36, 33, 35), ("BR", 37, "X_" + c))],
    ("HALT",),
    "ENEXT:", ("ADDW", 32, 32, 39), ("JMP", "ELOOP"),
    "X_END:", ("POP", 4), ("MOV", 5, 47), ("HALT",),
    "X_NUM:", ("PUSH", 34), *_next,
    "X_VAR:", ("LDV", 35, 34), ("PUSH", 35), *_next,
    "X_LET:", ("POP", 35), ("STV", 34, 35), *_next,
    "X_ADD:", *_pop2, ("ADD", 4, 0, 1), ("PUSH", 4), *_next,
    "X_SUB:", *_pop2, ("SUB", 4, 0, 1), ("PUSH", 4), *_next,
    "X_MUL:", *_pop2, ("CALL", "MULH"), ("PUSH", 4), *_next,
    "X_DIVQ:", *_pop2, ("CALL", "EQW"), ("CALL", "DIVMOD"), ("SEL", 47, 5, 48, 47), ("PUSH", 4), *_next,
    "X_MOD:", *_pop2, ("CALL", "EQW"), ("CALL", "DIVMOD"), ("SEL", 47, 5, 48, 47), ("PUSH", 28), *_next,
    "X_MIN:", *_pop2, ("CMP", 6, 0, 1), ("SEL", 4, 6, 0, 1), ("PUSH", 4), *_next,
    "X_MAX:", *_pop2, ("CMP", 6, 0, 1), ("SEL", 4, 6, 1, 0), ("PUSH", 4), *_next,
    "X_ABSDIFF:", *_pop2, ("SUB", 20, 0, 1), ("CALL", "ABS"), ("PUSH", 24), *_next,
    "X_NEG:", ("POP", 20), ("CALL", "NEG"), ("PUSH", 21), *_next,
    "X_ABS:", ("POP", 20), ("CALL", "ABS"), ("PUSH", 24), *_next,
    "X_LT:", *_pop2, ("CMP", 6, 0, 1), ("MOV", 9, 6), ("JMP", "XBOOL"),
    "X_EQ:", *_pop2, ("CMP", 6, 0, 1), ("MOV", 9, 7), ("JMP", "XBOOL"),
    "X_GT:", *_pop2, ("CMP", 6, 0, 1), ("MOV", 9, 8),
    "XBOOL:", ("CONST", 10, 2), ("ZERO", 4, 10), ("CONST", 11, 0), ("SETB", 4, 11, 9), ("PUSH", 4), *_next,
    "X_POW:", ("POP", 50), ("CONST", 51, 1), ("EXTI", 51, 51, 53), ("CONST", 52, 0),
    "PLOOP:", ("CMP", 36, 52, 34), ("BR", 36, "PBODY"), ("PUSH", 51), *_next,
    "PBODY:", ("MOV", 0, 51), ("MOV", 1, 50), ("CALL", "MULH"), ("MOV", 51, 4), ("ADDW", 52, 52, 39), ("JMP", "PLOOP"),
    "MULH:", ("WIDTH", 40, 0), ("WIDTH", 41, 1), ("ADDW", 46, 40, 41), ("CALL", "EQW"), ("CALL", "MULS"),
             ("EXTI", 4, 4, 46), ("RET",),
    "EQW:", ("WIDTH", 40, 0), ("WIDTH", 41, 1), ("CMP", 42, 40, 41), ("SEL", 45, 42, 41, 40), ("EXTI", 0, 0, 45),
            ("EXTI", 1, 1, 45), ("RET",),
]
ROM2, LABELS2 = IS.assemble(IS.SRC + EXPR_SRC)
assert ROM2[:len(IS.ROM)] == IS.ROM, "ROM v1 must be an unchanged prefix of ROM v2"


def rom2_bits(): return len(ROM2) * BITS_PER_INSTR_V2


class ExprExecutor(Executor):
    """Generic executor + data-transport instructions TOK, PUSH, POP, LDV, STV. No mathematical knowledge."""

    def __init__(self, cell):
        super().__init__(cell, ROM2)

    def evaluate(self, tokens, env, max_steps=10 ** 8):
        m = self.m; rom = self.rom; pc = LABELS2["EVAL"]; stack = []; vstack = []; N = next(iter(env.values())).shape[0]
        regs = {}; env = dict(env)
        for _ in range(max_steps):
            op, *a = rom[pc]; self.instructions += 1; nxt = pc + 1
            if op in ("ADD", "SUB"): regs[a[0]] = getattr(m, op.lower())(regs[a[1]], regs[a[2]])
            elif op in ("ADDW", "SUBW"): regs[a[0]] = getattr(m, op.lower()[:3] + "_w")(regs[a[1]], regs[a[2]], regs[a[1]].shape[1])
            elif op == "CMP":
                lt, eq, gt = m.cmp(regs[a[1]], regs[a[2]]); regs[a[0]], regs[a[0] + 1], regs[a[0] + 2] = lt[:, None], eq[:, None], gt[:, None]
            elif op == "SEL": regs[a[0]] = m.sel(regs[a[1]][:, 0], regs[a[2]], regs[a[3]])
            elif op == "MOV": regs[a[0]] = regs[a[1]]
            elif op == "WIDTH": regs[a[0]] = self.const(N, regs[a[1]].shape[1])
            elif op == "CONST": regs[a[0]] = self.const(N, a[1])
            elif op == "CBIT": regs[a[0]] = torch.full((N, 1), float(a[1]))
            elif op == "GETBIT":
                i = self.as_int(regs[a[2]]); regs[a[0]] = regs[a[1]][:, i:i + 1].clone()
            elif op == "SETB":
                i = self.as_int(regs[a[1]]); t = regs[a[0]].clone(); t[:, i] = regs[a[2]][:, 0]; regs[a[0]] = t
            elif op == "EXTI": regs[a[0]] = m.ext(regs[a[1]], self.as_int(regs[a[2]]))
            elif op == "SHLI": regs[a[0]] = m.shl(regs[a[1]], self.as_int(regs[a[2]]))
            elif op == "INSB": regs[a[0]] = torch.cat([regs[a[2]][:, :1], regs[a[1]][:, :-1]], 1)
            elif op == "ZERO": regs[a[0]] = torch.zeros(N, self.as_int(regs[a[1]]))
            elif op == "BR":
                b = regs[a[0]][:, 0]
                assert bool((b == b[0]).all()), "SIMD control flow must be uniform"
                tgt = self.const(1, a[1], 10); p1 = self.const(1, pc + 1, 10)
                nxt = self.as_int(m.run("SEL", tgt, p1, b[:1])[0]); self.branch_passes += 1
            elif op == "JMP": nxt = a[0]
            elif op == "CALL": stack.append(pc + 1); nxt = a[0]
            elif op == "RET": nxt = stack.pop()
            elif op == "HALT": return regs[4], regs[5][:, 0]
            # ---- data transport added for the evaluator
            elif op == "TOK":
                c, v = tokens[self.as_int(regs[a[2]])]; regs[a[0]] = self.const(N, c); regs[a[1]] = self.const(N, v)
            elif op == "PUSH": vstack.append(regs[a[0]])
            elif op == "POP": regs[a[0]] = vstack.pop()
            elif op == "LDV": regs[a[0]] = env[self.as_int(regs[a[1]])]
            elif op == "STV": env[self.as_int(regs[a[0]])] = regs[a[1]]
            else: raise ValueError(op)
            pc = nxt
        raise RuntimeError("step limit")


# ---------------------------------------------------------------- expression trees, postfix compilation, reference
# tree: ("NUM", v) | ("VAR", i) | ("LET", i, e1, e2) | (op, e) unary | (op, e1, e2) binary | ("POW", e, k)
def postfix(t):
    h = t[0]
    if h == "NUM": return [(K["NUM"], t[1])]
    if h == "VAR": return [(K["VAR"], t[1])]
    if h == "LET": return postfix(t[2]) + [(K["LET"], t[1])] + postfix(t[3])
    if h == "POW": return postfix(t[1]) + [(K["POW"], t[2])]
    return [x for s in t[1:] for x in postfix(s)] + [(K[h], 0)]


def compile_tokens(t): return postfix(t) + [(K["END"], 0)]


class Undef(Exception): pass


def ref_eval(t, env):
    h = t[0]
    if h == "NUM": return t[1]
    if h == "VAR": return env[t[1]]
    if h == "LET":
        e = dict(env); e[t[1]] = ref_eval(t[2], env); return ref_eval(t[3], e)
    if h == "POW": return ref_eval(t[1], env) ** t[2]
    if h in UN:
        x = ref_eval(t[1], env); return -x if h == "NEG" else abs(x)
    x, y = ref_eval(t[1], env), ref_eval(t[2], env)   # strict: both sides evaluated
    if h == "ADD": return x + y
    if h == "SUB": return x - y
    if h == "MUL": return x * y
    if h in ("DIVQ", "MOD"):
        if y == 0: raise Undef
        return x // y if h == "DIVQ" else x % y
    if h == "MIN": return min(x, y)
    if h == "MAX": return max(x, y)
    if h == "ABSDIFF": return abs(x - y)
    if h == "LT": return int(x < y)
    if h == "EQ": return int(x == y)
    if h == "GT": return int(x > y)
    raise ValueError(h)


def ref_strict(t, env):
    """Strict semantics: undefined if ANY division by zero occurs anywhere (also in an unused branch)."""
    und = [False]

    def ev(t, env):
        h = t[0]
        if h == "NUM": return t[1]
        if h == "VAR": return env[t[1]]
        if h == "LET":
            e = dict(env); e[t[1]] = ev(t[2], env); return ev(t[3], e)
        if h == "POW": return ev(t[1], env) ** t[2]
        if h in UN:
            x = ev(t[1], env); return -x if h == "NEG" else abs(x)
        x, y = ev(t[1], env), ev(t[2], env)
        if h in ("DIVQ", "MOD") and y == 0: und[0] = True; return 0
        return ref_eval((h, ("NUM", x), ("NUM", y)), {})
    v = ev(t, env)
    return (None if und[0] else v)


def static_width(t, W):
    """Estimate of the static tape width (cost control only)."""
    h = t[0]
    if h == "NUM": return 16
    if h == "VAR": return W
    if h == "LET": return static_width(t[3], W)            # bound variable width approximated by W
    if h == "POW": return 2 + t[2] * static_width(t[1], W)
    if h in UN: return static_width(t[1], W) + 1
    a, b = static_width(t[1], W), static_width(t[2], W)
    if h == "MUL": return a + b
    if h in ("LT", "EQ", "GT"): return 2
    return max(a, b) + 3


def depth(t):
    h = t[0]
    if h in ("NUM", "VAR"): return 0
    if h == "LET": return 1 + max(depth(t[2]), depth(t[3]))
    if h == "POW": return 1 + depth(t[1])
    return 1 + max(depth(s) for s in t[1:])


def rand_tree(rng, d, nvars=4, exact_depth=True, ops=None):
    ops = ops or BIN + UN + ["POW"]
    if d == 0:
        return ("VAR", rng.randrange(nvars)) if rng.random() < 0.7 else ("NUM", rng.randint(-8, 15))
    h = rng.choice(ops)
    left_d = d - 1; right_d = (d - 1) if not exact_depth else rng.randint(0, d - 1)
    if rng.random() < 0.5: left_d, right_d = right_d, left_d
    if h in UN: return (h, rand_tree(rng, d - 1, nvars, exact_depth, ops))
    if h == "POW": return ("POW", rand_tree(rng, d - 1, nvars, exact_depth, ops), rng.randint(0, 3))
    return (h, rand_tree(rng, left_d, nvars, exact_depth, ops), rand_tree(rng, right_d, nvars, exact_depth, ops))


def contains(t, pred):
    if pred(t): return True
    return any(isinstance(s, tuple) and contains(s, pred) for s in t[1:])


F5_PAIRS = {
    "POW_in_MOD": lambda t: t[0] == "MOD" and any(isinstance(s, tuple) and s[0] == "POW" for s in t[1:]),
    "MOD_in_POW": lambda t: t[0] == "POW" and t[1][0] == "MOD",
    "CMP_in_MUL": lambda t: t[0] == "MUL" and any(isinstance(s, tuple) and s[0] in ("LT", "EQ", "GT") for s in t[1:]),
    "ABSDIFF_of_MUL": lambda t: t[0] == "ABSDIFF" and all(s[0] == "MUL" for s in t[1:]),
}


def gen_family(fam, rng, W, cap=256):
    """Returns (tree, rejected_count)."""
    rej = 0
    while True:
        if fam == "F1": t = rand_tree(rng, rng.randint(1, 3))
        elif fam == "F2": t = rand_tree(rng, rng.randint(4, 8))
        elif fam == "F3":
            nv = rng.choice([1, 2]); terms = []
            for _ in range(rng.randint(2, 5)):
                i = rng.randint(0, 6); j = rng.randint(0, 6 - i) if nv == 2 else 0
                mono = ("POW", ("VAR", 0), i)
                if nv == 2: mono = ("MUL", mono, ("POW", ("VAR", 1), j))
                terms.append(("MUL", ("NUM", rng.randint(-8, 15)), mono))
            t = terms[0]
            for s in terms[1:]: t = (rng.choice(["ADD", "SUB"]), t, s)
        elif fam == "F4":
            e1 = rand_tree(rng, rng.randint(1, 3)); body = rand_tree(rng, rng.randint(2, 5), nvars=5)
            if not contains(body, lambda s: s == ("VAR", 4)): body = ("ADD", body, ("MUL", ("VAR", 4), ("VAR", 4)))
            t = ("LET", 4, e1, body)
        elif fam == "F5":
            name = rng.choice(list(F5_PAIRS)); x = lambda: rand_tree(rng, rng.randint(0, 2))
            core = {"POW_in_MOD": lambda: ("MOD", ("POW", x(), rng.randint(1, 3)), x()),
                    "MOD_in_POW": lambda: ("POW", ("MOD", x(), x()), rng.randint(1, 3)),
                    "CMP_in_MUL": lambda: ("MUL", (rng.choice(["LT", "EQ", "GT"]), x(), x()), x()),
                    "ABSDIFF_of_MUL": lambda: ("ABSDIFF", ("MUL", x(), x()), ("MUL", x(), x()))}[name]()
            t = rand_tree(rng, rng.randint(1, 3))
            t = (rng.choice(BIN), core, t)                  # the unseen combination embedded in a larger tree
        else: raise ValueError(fam)
        if static_width(t, W) <= cap: return t, rej
        rej += 1
