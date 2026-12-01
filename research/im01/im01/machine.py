"""CIE-IM01 machine: neural cell + bit tape + oblivious microcode.

Tapes are (N, L) float tensors of hard bits, two's complement, LSB first. The microcode below performs ONLY data movement
(sign-extension, shifts, slicing, inserting a copied bit, constant tapes) and fixed loops whose trip counts depend only on
operand length. Every data-dependent bit (sums, borrows, comparisons, selections, XOR/AND/OR/NOT, undefined flags) is
produced by a pass of the neural cell. There are no data-dependent branches.
"""
from __future__ import annotations

import torch

from .cells import onehot


class Machine:
    def __init__(self, cell):
        self.cell = cell; self.cell_evals = 0; self.passes = 0

    # ---------------- the only neural primitive: one pass of the cell over equal-length tapes
    @torch.no_grad()
    def run(self, opname, A, B, cond=None):
        N, L = A.shape
        op = onehot(opname, N); s = self.cell.init_state(N)
        c = cond if cond is not None else torch.zeros(N)
        out = torch.zeros(N, L); cmp = None
        for i in range(L):
            f = torch.full((N,), float(i == 0)); l = torch.full((N,), float(i == L - 1))
            logit, cl, s = self.cell.step(op, A[:, i], B[:, i], c, f, l, s)
            out[:, i] = (logit > 0).float()
            if i == L - 1: cmp = cl
        self.cell_evals += N * L; self.passes += 1
        k = cmp.argmax(-1)
        return out, (k == 0).float(), (k == 1).float(), (k == 2).float()   # bits, LT, EQ, GT

    # ---------------- data movement (controller)
    @staticmethod
    def ext(A, L):
        if A.shape[1] >= L: return A[:, :L]
        return torch.cat([A, A[:, -1:].expand(-1, L - A.shape[1])], 1)

    @staticmethod
    def zeros(N, L): return torch.zeros(N, L)

    @staticmethod
    def shl(A, j):
        if j == 0: return A
        return torch.cat([torch.zeros(A.shape[0], j), A[:, :-j]], 1)

    @staticmethod
    def bit(x): return x[:, None]

    # ---------------- 1-bit logic, computed by the cell
    def xor1(self, x, y): return self.run("ADD", self.bit(x), self.bit(y))[0][:, 0]
    def sel1(self, c, x, y): return self.run("SEL", self.bit(x), self.bit(y), c)[0][:, 0]
    def not1(self, x): return self.sel1(x, torch.zeros_like(x), torch.ones_like(x))
    def and1(self, x, y): return self.sel1(x, y, torch.zeros_like(x))
    def or1(self, x, y): return self.sel1(x, torch.ones_like(x), y)

    # ---------------- arithmetic microcode
    def add(self, A, B):
        L = max(A.shape[1], B.shape[1]) + 1
        return self.run("ADD", self.ext(A, L), self.ext(B, L))[0]

    def sub(self, A, B):
        L = max(A.shape[1], B.shape[1]) + 1
        return self.run("SUB", self.ext(A, L), self.ext(B, L))[0]

    def add_w(self, A, B, W): return self.run("ADD", self.ext(A, W), self.ext(B, W))[0]   # fixed width (no overflow by construction)
    def sub_w(self, A, B, W): return self.run("SUB", self.ext(A, W), self.ext(B, W))[0]

    def cmp(self, A, B):
        L = max(A.shape[1], B.shape[1])
        _, lt, eq, gt = self.run("CMP", self.ext(A, L), self.ext(B, L))
        return lt, eq, gt

    def sel(self, c, A, B):
        L = max(A.shape[1], B.shape[1])
        return self.run("SEL", self.ext(A, L), self.ext(B, L), c)[0]

    def neg(self, A): return self.sub(self.zeros(A.shape[0], A.shape[1]), A)

    def abs(self, A):
        s = A[:, -1]; n = self.neg(A)
        return self.sel(s, n, self.ext(A, n.shape[1]))

    def absdiff(self, A, B): return self.abs(self.sub(A, B))

    def minmax(self, A, B):
        lt, _, _ = self.cmp(A, B)
        return self.sel(lt, A, B), self.sel(lt, B, A)

    def mul(self, A, B):
        L = max(A.shape[1], B.shape[1]); W = 2 * L + 1
        a = self.abs(A); b = self.abs(B)                      # magnitudes, L+1 bits, nonnegative
        aw = self.ext(a, W); acc = self.zeros(A.shape[0], W); Z = self.zeros(A.shape[0], W)
        for j in range(L + 1):
            term = self.sel(b[:, j], self.shl(aw, j), Z)
            acc = self.add_w(acc, term, W)
        sg = self.xor1(A[:, -1], B[:, -1])
        return self.sel(sg, self.sub_w(Z, acc, W), acc)

    def divmod(self, A, B):
        """Floor division. Returns (q, r, undefined). Widths: q, r have L+2 bits."""
        N = A.shape[0]; L = max(A.shape[1], B.shape[1]); W = L + 2
        _, bz, _ = self.cmp(B, self.zeros(N, 1))
        a = self.abs(A); b = self.ext(self.abs(B), W)         # nonnegative magnitudes
        r = self.zeros(N, W); qbits = []
        for j in range(a.shape[1] - 1, -1, -1):
            r = torch.cat([a[:, j:j + 1], r[:, :-1]], 1)      # r = 2r + a_j  (data movement: shift, insert copied bit)
            lt, _, _ = self.cmp(r, b)
            ge = self.not1(lt)
            r = self.sel(ge, self.sub_w(r, b, W), r)
            qbits.append(ge)
        q0 = torch.stack(qbits[::-1], 1); q0 = self.ext(torch.cat([q0, torch.zeros(N, 1)], 1), W)   # nonnegative
        sa, sb = A[:, -1], B[:, -1]
        sq = self.xor1(sa, sb)
        Z = self.zeros(N, W)
        qt = self.sel(sq, self.sub_w(Z, q0, W), q0)
        rt = self.sel(sa, self.sub_w(Z, r, W), r)
        _, r0z, _ = self.cmp(r, Z)
        adj = self.and1(self.not1(r0z), sq)                   # truncation -> floor correction
        one = self.ext(torch.cat([torch.ones(N, 1), torch.zeros(N, 1)], 1), W)
        q = self.sel(adj, self.sub_w(qt, one, W), qt)
        r = self.sel(adj, self.add_w(rt, self.ext(B, W), W), rt)
        return q, r, bz

    def exactdiv(self, A, B):
        q, r, und = self.divmod(A, B)
        _, rz, _ = self.cmp(r, self.zeros(A.shape[0], 1))
        return q, self.or1(und, self.not1(rz))

    def modadd(self, A, B, M):
        s = self.add(A, B); _, r, _ = self.divmod(s, self.ext(M, s.shape[1])); return r

    def modmul(self, A, B, M):
        p = self.mul(A, B); _, r, _ = self.divmod(p, self.ext(M, p.shape[1])); return r

    # ---------------- benchmark dispatch (returns value tape and undefined flag)
    def op(self, name, A, B, C, M):
        N = A.shape[0]; z = torch.zeros(N)
        if name == "ADD": return self.add(A, B), z
        if name == "SUB": return self.sub(A, B), z
        if name == "NEG": return self.neg(A), z
        if name == "ABS": return self.abs(A), z
        if name == "ABSDIFF": return self.absdiff(A, B), z
        if name in ("LT", "EQ", "GT"):
            lt, eq, gt = self.cmp(A, B); v = {"LT": lt, "EQ": eq, "GT": gt}[name]
            return torch.stack([v, torch.zeros(N)], 1), z          # 0/1 as a 2-bit two's-complement number
        if name == "MIN": return self.minmax(A, B)[0], z
        if name == "MAX": return self.minmax(A, B)[1], z
        if name == "SEL": return self.sel(C, A, B), z
        if name == "MUL": return self.mul(A, B), z
        if name in ("DIVQ", "DIVR", "MOD"):
            q, r, und = self.divmod(A, B); return (q if name == "DIVQ" else r), und
        if name == "EXACTDIV": return self.exactdiv(A, B)
        if name == "MODADD": return self.modadd(A, B, M), z
        if name == "MODMUL": return self.modmul(A, B, M), z
        raise ValueError(name)
