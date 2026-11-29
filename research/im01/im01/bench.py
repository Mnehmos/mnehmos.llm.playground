"""CIE-IM01 Level-1 benchmark: reference semantics (Python integers, exact), panels and bit encodings.

Numbers: signed integers, two's complement, least-significant bit first. Panels are generated from disjoint seed
ranges: dev = 1xxxx, select = 2xxxx, qual = 3xxxx (qual is used only by the final qualification of a canonical model).
"""
from __future__ import annotations

import random

import torch

OPS = ["ADD", "SUB", "NEG", "ABS", "ABSDIFF", "LT", "EQ", "GT", "MIN", "MAX", "SEL", "MUL", "DIVQ", "DIVR",
       "EXACTDIV", "MOD", "MODADD", "MODMUL"]
SINGLE_PASS = ["ADD", "SUB", "LT", "EQ", "GT", "SEL"]
PANEL_SEED = {"dev": 10000, "select": 20000, "qual": 30000}


def floordiv(a, b):
    return a // b   # Python floor semantics


def ref(op, a, b, c=None, m=None):
    """Returns (value, undefined_flag). value None when undefined."""
    if op == "ADD": return a + b, 0
    if op == "SUB": return a - b, 0
    if op == "NEG": return -a, 0
    if op == "ABS": return abs(a), 0
    if op == "ABSDIFF": return abs(a - b), 0
    if op == "LT": return int(a < b), 0
    if op == "EQ": return int(a == b), 0
    if op == "GT": return int(a > b), 0
    if op == "MIN": return min(a, b), 0
    if op == "MAX": return max(a, b), 0
    if op == "SEL": return (a if c else b), 0
    if op == "MUL": return a * b, 0
    if op in ("DIVQ", "DIVR", "MOD"):
        if b == 0: return None, 1
        q, r = divmod(a, b)
        return (q if op == "DIVQ" else r), 0
    if op == "EXACTDIV":
        if b == 0 or a % b != 0: return None, 1
        return a // b, 0
    if op == "MODADD": return (a + b) % m, 0
    if op == "MODMUL": return (a * b) % m, 0
    raise ValueError(op)


def to_bits(xs, L):
    """List of Python ints -> (N, L) float tensor of two's-complement bits, LSB first."""
    out = torch.zeros(len(xs), L)
    for i, x in enumerate(xs):
        u = x & ((1 << L) - 1)
        for j in range(L):
            out[i, j] = (u >> j) & 1
    return out


def to_bits_fast(xs, L):
    t = torch.tensor(xs, dtype=torch.int64) & ((1 << L) - 1) if L < 63 else None
    if t is None: return to_bits(xs, L)
    return ((t[:, None] >> torch.arange(L)) & 1).float()


def from_bits(B):
    """(N, L) bits -> list of Python ints (two's complement)."""
    N, L = B.shape
    rows = B.round().long().tolist()
    out = []
    for r in rows:
        u = 0
        for j, bit in enumerate(r):
            u |= (bit & 1) << j
        if r[-1]: u -= (1 << L)
        out.append(u)
    return out


def rand_signed(rng, L):
    return rng.randrange(-(1 << (L - 1)), 1 << (L - 1))


def panel(name, op, L, n, extra=0):
    """Random panel: n samples of L-bit signed operands; seed determined by panel, op, L (disjoint ranges)."""
    rng = random.Random(PANEL_SEED[name] + 97 * OPS.index(op) + 7919 * L + extra)
    A, B, C, M = [], [], [], []
    for _ in range(n):
        a = rand_signed(rng, L); b = rand_signed(rng, L)
        if op in ("DIVQ", "DIVR", "MOD", "EXACTDIV") and rng.random() < 0.05: b = 0
        if op == "EXACTDIV" and rng.random() < 0.5 and b != 0:   # make half of them exact
            q = rand_signed(rng, max(1, L // 2)); a = q * b
            if not (-(1 << (L - 1)) <= a < (1 << (L - 1))): a = b
        m = rng.randrange(1, 1 << (L - 1)) if L > 1 else 1
        A.append(a); B.append(b); C.append(rng.randrange(2)); M.append(m)
    return A, B, C, M


def exhaustive(op, L):
    A, B, C, M = [], [], [], []
    rng = random.Random(PANEL_SEED["qual"] + 5 + OPS.index(op) + 31 * L)
    for a in range(-(1 << (L - 1)), 1 << (L - 1)):
        for b in range(-(1 << (L - 1)), 1 << (L - 1)):
            A.append(a); B.append(b); C.append(rng.randrange(2))
            M.append(rng.randrange(1, 1 << (L - 1)) if L > 1 else 1)
    if op in ("MODADD", "MODMUL") and L <= 4:   # all positive moduli for all a, b at L <= 4 (registered); seeded m at L = 8
        A2, B2, C2, M2 = [], [], [], []
        for m in range(1, 1 << (L - 1)):
            for a, b in zip(A, B):
                A2.append(a); B2.append(b); C2.append(0); M2.append(m)
        return A2, B2, C2, M2
    return A, B, C, M
