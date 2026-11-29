"""CIE-IM01 Stage 2C: native ISA. The mathematical procedures are PROGRAMS in a ROM that is part of the model; a GENERIC
executor fetches instructions and performs only data transport (register copy, sign-extension to a register-held width,
shift, bit addressing, constants, call stack) or invokes ONE cell pass per ALU instruction. Loop counters, widths and
branch decisions are computed by cell passes. Control flow is SIMD-uniform across a batch: branches depend only on
counters/widths (asserted); data-dependent choices use neural predication (SEL).

Encoding: opcode 5 bits + four 5-bit register fields + 8-bit immediate/label = 33 bits per instruction.
"""
from __future__ import annotations

import torch

from .machine import Machine

OPC = ["ADD", "ADDW", "SUB", "SUBW", "CMP", "SEL", "MOV", "WIDTH", "CONST", "CBIT", "GETBIT", "SETB", "EXTI", "SHLI",
       "INSB", "ZERO", "BR", "JMP", "CALL", "RET", "HALT"]
BITS_PER_INSTR = 5 + 4 * 5 + 8
CW = 16                    # counter width (bits)


def assemble(src):
    """src: list of tuples (label?, op, args...). Labels are strings ending with ':'. Returns (rom, labels)."""
    rom, labels = [], {}
    for item in src:
        if isinstance(item, str) and item.endswith(":"): labels[item[:-1]] = len(rom); continue
        rom.append(item)
    out = []
    for ins in rom:
        op, *args = ins
        args = [labels[a] if isinstance(a, str) else a for a in args]
        out.append((op, *args))
    return out, labels


# ---------------------------------------------------------------- ROM: all Level-1 operations, shared subroutines
R = lambda i: i
SRC = [
    # ---- subroutines
    "NEG:", ("WIDTH", 23, 20), ("ZERO", 22, 23), ("SUB", 21, 22, 20), ("RET",),
    "ABS:", ("WIDTH", 23, 20), ("CONST", 25, 1), ("SUBW", 26, 23, 25), ("GETBIT", 27, 20, 26), ("ZERO", 22, 23),
            ("SUB", 21, 22, 20), ("SEL", 24, 27, 21, 20), ("RET",),
    "MULS:", ("MOV", 20, 0), ("CALL", "ABS"), ("MOV", 12, 24), ("MOV", 20, 1), ("CALL", "ABS"), ("MOV", 13, 24),
            ("WIDTH", 14, 12), ("ADDW", 15, 14, 14), ("EXTI", 16, 12, 15), ("ZERO", 17, 15), ("ZERO", 18, 15),
            ("CONST", 19, 0), ("CONST", 11, 1),
    "MLOOP:", ("GETBIT", 6, 13, 19), ("SHLI", 9, 16, 19), ("SEL", 10, 6, 9, 18), ("ADDW", 17, 17, 10),
            ("ADDW", 19, 19, 11), ("CMP", 6, 19, 14), ("BR", 6, "MLOOP"),
            ("WIDTH", 9, 0), ("SUBW", 9, 9, 11), ("GETBIT", 6, 0, 9), ("WIDTH", 9, 1), ("SUBW", 9, 9, 11),
            ("GETBIT", 7, 1, 9), ("ADDW", 8, 6, 7), ("SUBW", 9, 18, 17), ("SEL", 4, 8, 9, 17), ("RET",),
    "DIVMOD:", ("CONST", 9, 0), ("CMP", 6, 1, 9), ("MOV", 5, 7),
            ("CBIT", 21, 0), ("CBIT", 22, 1), ("CONST", 23, 0), ("CONST", 11, 1),
            ("MOV", 20, 0), ("CALL", "ABS"), ("MOV", 12, 24), ("MOV", 20, 1), ("CALL", "ABS"), ("MOV", 13, 24),
            ("CBIT", 21, 0), ("CBIT", 22, 1), ("CONST", 23, 0),
            ("WIDTH", 14, 12), ("ADDW", 15, 14, 11), ("EXTI", 13, 13, 15), ("ZERO", 16, 15), ("ZERO", 17, 15),
            ("SUBW", 19, 14, 11),
    "DLOOP:", ("GETBIT", 6, 12, 19), ("INSB", 16, 16, 6), ("CMP", 6, 16, 13), ("SEL", 7, 6, 21, 22),
            ("SUBW", 9, 16, 13), ("SEL", 16, 7, 9, 16), ("SETB", 17, 19, 7), ("SUBW", 19, 19, 11),
            ("CMP", 6, 19, 23), ("SEL", 9, 6, 21, 22), ("BR", 9, "DLOOP"),
            ("WIDTH", 9, 0), ("SUBW", 9, 9, 11), ("GETBIT", 25, 0, 9), ("WIDTH", 9, 1), ("SUBW", 9, 9, 11),
            ("GETBIT", 26, 1, 9), ("ADDW", 27, 25, 26), ("ZERO", 18, 15),
            ("SUBW", 9, 18, 17), ("SEL", 29, 27, 9, 17), ("SUBW", 9, 18, 16), ("SEL", 30, 25, 9, 16),
            ("CMP", 6, 16, 18), ("SEL", 9, 7, 21, 22), ("SEL", 10, 9, 27, 21),
            ("ZERO", 31, 15), ("SETB", 31, 23, 22), ("SUBW", 9, 29, 31), ("SEL", 4, 10, 9, 29),
            ("EXTI", 9, 1, 15), ("ADDW", 9, 30, 9), ("SEL", 28, 10, 9, 30), ("RET",),
    # ---- entry points (inputs R0=a, R1=b, R2=cond bit, R3=m; outputs R4=value, R5=undefined)
    "ADD:", ("ADD", 4, 0, 1), ("HALT",),
    "SUB:", ("SUB", 4, 0, 1), ("HALT",),
    "NEGOP:", ("MOV", 20, 0), ("CALL", "NEG"), ("MOV", 4, 21), ("HALT",),
    "ABSOP:", ("MOV", 20, 0), ("CALL", "ABS"), ("MOV", 4, 24), ("HALT",),
    "ABSDIFF:", ("SUB", 20, 0, 1), ("CALL", "ABS"), ("MOV", 4, 24), ("HALT",),
    "LT:", ("CMP", 6, 0, 1), ("MOV", 9, 6), ("JMP", "BOOL"),
    "EQ:", ("CMP", 6, 0, 1), ("MOV", 9, 7), ("JMP", "BOOL"),
    "GT:", ("CMP", 6, 0, 1), ("MOV", 9, 8),
    "BOOL:", ("CONST", 10, 2), ("ZERO", 4, 10), ("CONST", 11, 0), ("SETB", 4, 11, 9), ("HALT",),
    "MIN:", ("CMP", 6, 0, 1), ("SEL", 4, 6, 0, 1), ("HALT",),
    "MAX:", ("CMP", 6, 0, 1), ("SEL", 4, 6, 1, 0), ("HALT",),
    "SELOP:", ("SEL", 4, 2, 0, 1), ("HALT",),
    "MUL:", ("CALL", "MULS"), ("HALT",),
    "DIVQ:", ("CALL", "DIVMOD"), ("HALT",),
    "DIVR:", ("CALL", "DIVMOD"), ("MOV", 4, 28), ("HALT",),
    "EXACTDIV:", ("CALL", "DIVMOD"), ("CMP", 6, 28, 23), ("SEL", 9, 7, 21, 22), ("SEL", 5, 5, 22, 9), ("HALT",),
    "MODADD:", ("ADD", 0, 0, 1), ("WIDTH", 9, 0), ("EXTI", 1, 3, 9), ("CALL", "DIVMOD"), ("MOV", 4, 28),
               ("CBIT", 5, 0), ("HALT",),
    "MODMUL:", ("CALL", "MULS"), ("MOV", 0, 4), ("WIDTH", 9, 0), ("EXTI", 1, 3, 9), ("CALL", "DIVMOD"), ("MOV", 4, 28),
               ("CBIT", 5, 0), ("HALT",),
]
ROM, LABELS = assemble(SRC)
ENTRY = {"ADD": "ADD", "SUB": "SUB", "NEG": "NEGOP", "ABS": "ABSOP", "ABSDIFF": "ABSDIFF", "LT": "LT", "EQ": "EQ",
         "GT": "GT", "MIN": "MIN", "MAX": "MAX", "SEL": "SELOP", "MUL": "MUL", "DIVQ": "DIVQ", "DIVR": "DIVR",
         "MOD": "DIVR", "EXACTDIV": "EXACTDIV", "MODADD": "MODADD", "MODMUL": "MODMUL"}


def rom_bits(rom=ROM): return len(rom) * BITS_PER_INSTR


# ---------------------------------------------------------------- generic executor (no mathematical knowledge)
class Executor:
    def __init__(self, cell, rom=ROM):
        self.m = Machine(cell); self.rom = rom; self.instructions = 0; self.branch_passes = 0

    @staticmethod
    def as_int(t):
        """Decode a uniform counter tape (row 0) as an integer: data transport for addressing."""
        r = t[0].round().long().tolist(); u = sum((b & 1) << j for j, b in enumerate(r))
        return u - (1 << len(r)) if r[-1] else u

    @staticmethod
    def const(N, v, w=CW):
        return ((torch.tensor([v & ((1 << w) - 1)])[:, None] >> torch.arange(w)) & 1).float().expand(N, w).clone()

    def run(self, entry, regs, max_steps=10 ** 7):
        m = self.m; rom = self.rom; pc = LABELS[entry]; stack = []; N = regs[0].shape[0]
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
                assert bool((b == b[0]).all()), "SIMD control flow must be uniform (use SEL for data-dependent choices)"
                # the decision itself: neural SEL between the target and pc+1 (1-row tapes)
                tgt = self.const(1, a[1], 10); p1 = self.const(1, pc + 1, 10)
                nxt = self.as_int(m.run("SEL", tgt, p1, b[:1])[0]); self.branch_passes += 1
            elif op == "JMP": nxt = a[0]
            elif op == "CALL": stack.append(pc + 1); nxt = a[0]
            elif op == "RET": nxt = stack.pop()
            elif op == "HALT": return regs
            else: raise ValueError(op)
            pc = nxt
        raise RuntimeError("step limit")

    def op(self, name, A, B, C, M):
        regs = {0: A, 1: B, 2: C[:, None], 3: M, 5: torch.zeros(A.shape[0], 1)}
        regs = self.run(ENTRY[name], regs)
        return regs[4], regs[5][:, 0]
