"""CIE-IM01 recurrent bit-serial cells (one per paradigm). Common interface:

    cell.step(op, a, b, c, f, l, s) -> (out_logit (N,), cmp_logits (N,3) [LT, EQ, GT], s_new (N, m))

op: (N,4) one-hot over OPCODES; a, b: operand bits; c: condition bit (SEL); f/l: first/last position flags.
"""
from __future__ import annotations

import torch
import torch.nn as nn

OPCODES = ["ADD", "SUB", "CMP", "SEL"]


def relu(x): return torch.clamp(x, min=0)


class ProgrammedCell(nn.Module):
    """IM-P: exact two-layer ReLU cell, integer weights assigned by construction (no training).

    Inputs x = [ADD, SUB, CMP, SEL, a, b, c, f, l, carry, lt, gt]   (state m = 3: carry, lt, gt)
    Layer 1 (10 units):
        u_add = relu(a + b + carry - 3 + 3 ADD)            = (a+b+carry)·ADD
        u_sub = relu(a - b + carry + f - 2 + 3 SUB)          = (a+(1-b)+carry+f)·SUB
        x_gt_nl = relu(a - b - l + CMP - 1)                  a>b at a non-sign position
        x_lt_nl = relu(b - a - l + CMP - 1)
        x_gt_l  = relu(b - a + l + CMP - 2)                  sign position: a=0,b=1 -> a>b
        x_lt_l  = relu(a - b + l + CMP - 2)
        gt_c = relu(gt + CMP - 1), lt_c = relu(lt + CMP - 1) state gated by CMP
        y1 = relu(a + c + SEL - 2), y0 = relu(b - c + SEL - 1)   SEL: c ? a : b
    Layer 2 (8 units): r0 = relu(u_add+u_sub), r1 = relu(u_add+u_sub-1), r2 = relu(u_add+u_sub-2),
        p_gt = relu(Dgt), p_lt = relu(Dlt), k_gt = relu(gt_c - Dgt - Dlt), k_lt = relu(lt_c - Dgt - Dlt), q = relu(y1+y0)
        with Dgt = x_gt_nl + x_gt_l, Dlt = x_lt_nl + x_lt_l.
    Readout: out = r0 - 2 r1 + 2 r2 + q  (adder parity or selected bit) ; logit = 2 out - 1
             carry' = r1 - r2 ; gt' = p_gt + k_gt ; lt' = p_lt + k_lt
             cmp logits = 2 [lt', 1 - lt' - gt', gt']   (EQ bias via constant)
    """
    state_dim = 3

    def __init__(self):
        super().__init__()
        I = {n: i for i, n in enumerate(["ADD", "SUB", "CMP", "SEL", "a", "b", "c", "f", "l", "carry", "lt", "gt"])}
        W1 = torch.zeros(10, 12); b1 = torch.zeros(10)
        def row(k, terms, bias):
            for n, v in terms.items(): W1[k, I[n]] = v
            b1[k] = bias
        row(0, dict(a=1, b=1, carry=1, ADD=3), -3)
        row(1, dict(a=1, b=-1, carry=1, f=1, SUB=3), -2)
        row(2, dict(a=1, b=-1, l=-1, CMP=1), -1)
        row(3, dict(a=-1, b=1, l=-1, CMP=1), -1)
        row(4, dict(a=-1, b=1, l=1, CMP=1), -2)
        row(5, dict(a=1, b=-1, l=1, CMP=1), -2)
        row(6, dict(gt=1, CMP=1), -1)
        row(7, dict(lt=1, CMP=1), -1)
        row(8, dict(a=1, c=1, SEL=1), -2)
        row(9, dict(b=1, c=-1, SEL=1), -1)
        W2 = torch.zeros(8, 10); b2 = torch.zeros(8)
        W2[0, 0] = W2[0, 1] = 1
        W2[1, 0] = W2[1, 1] = 1; b2[1] = -1
        W2[2, 0] = W2[2, 1] = 1; b2[2] = -2
        W2[3, 2] = W2[3, 4] = 1                       # p_gt = Dgt
        W2[4, 3] = W2[4, 5] = 1                       # p_lt = Dlt
        W2[5, 6] = 1; W2[5, 2:6] = -1                 # k_gt
        W2[6, 7] = 1; W2[6, 2:6] = -1                 # k_lt
        W2[7, 8] = W2[7, 9] = 1                       # q
        Wo = torch.zeros(7, 8); bo = torch.zeros(7)   # [out_logit, LT, EQ, GT, carry', lt', gt']
        Wo[0, 0] = 2; Wo[0, 1] = -4; Wo[0, 2] = 4; Wo[0, 7] = 2; bo[0] = -1
        Wo[1, 4] = 2; Wo[1, 6] = 2                    # LT logit = 2 lt'
        Wo[2, 3:7] = -2; bo[2] = 2                    # EQ logit = 2(1 - lt' - gt')
        Wo[3, 3] = 2; Wo[3, 5] = 2                    # GT logit = 2 gt'
        Wo[4, 1] = 1; Wo[4, 2] = -1                   # carry'
        Wo[5, 4] = 1; Wo[5, 6] = 1                    # lt'
        Wo[6, 3] = 1; Wo[6, 5] = 1                    # gt'
        for n, t in dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo).items():
            self.register_buffer(n, t)

    def step(self, op, a, b, c, f, l, s):
        x = torch.cat([op, a[:, None], b[:, None], c[:, None], f[:, None], l[:, None], s], 1)
        h1 = relu(x @ self.W1.T + self.b1); h2 = relu(h1 @ self.W2.T + self.b2); o = h2 @ self.Wo.T + self.bo
        return o[:, 0], o[:, 1:4], o[:, 4:7]

    def init_state(self, N): return torch.zeros(N, 3)

    def params(self):
        return {n: getattr(self, n) for n in ("W1", "b1", "W2", "b2", "Wo", "bo")}


class TrainedCell(nn.Module):
    """IM-T: generic MLP cell, randomly initialised, trained by gradient descent; state m with tanh update."""
    def __init__(self, h, m, layers=2, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.m = m; self.state_dim = m
        dims = [9 + m] + [h] * layers
        self.hidden = nn.ModuleList()
        for i in range(layers):
            lin = nn.Linear(dims[i], dims[i + 1])
            with torch.no_grad():
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * (2 / dims[i]) ** 0.5); lin.bias.zero_()
            self.hidden.append(lin)
        self.out = nn.Linear(h, 4 + m)
        with torch.no_grad():
            self.out.weight.copy_(torch.randn(self.out.weight.shape, generator=g) * (1 / h) ** 0.5); self.out.bias.zero_()

    def step(self, op, a, b, c, f, l, s):
        z = torch.cat([op, a[:, None], b[:, None], c[:, None], f[:, None], l[:, None], s], 1)
        for lin in self.hidden: z = torch.relu(lin(z))
        o = self.out(z)
        return o[:, 0], o[:, 1:4], torch.tanh(o[:, 4:])

    def init_state(self, N): return torch.zeros(N, self.m)


class HybridCell(nn.Module):
    """IM-H: a PROGRAMMED exact full-adder core (parity/majority of three inputs; fixed, not trained) with LEARNED
    routing (which three bits enter the core, and how) and LEARNED readout/state for outputs, comparison and selection.

    state = [carry (programmed core's majority), learned state (m)]
    router: (op, a, b, c, f, l, carry, learned state) -> hidden h_r -> (alpha, beta, gamma) = core inputs (sigmoid)
    core:   t = alpha+beta+gamma ; r0 = relu(t), r1 = relu(t-1), r2 = relu(t-2) ; parity = r0-2r1+2r2, maj = r1-r2
    head:   (router hidden, parity, maj) -> out logit, cmp logits, learned state' (tanh)
    """
    def __init__(self, hr, m, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.m = m; self.state_dim = 1 + m
        self.r1 = nn.Linear(9 + 1 + m, hr); self.r2 = nn.Linear(hr, 3)
        self.head = nn.Linear(hr + 2, 4 + m)
        for lin, fan in ((self.r1, 10 + m), (self.r2, hr), (self.head, hr + 2)):
            with torch.no_grad():
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * (2 / fan) ** 0.5); lin.bias.zero_()

    @staticmethod
    def core(alpha, beta, gamma):           # programmed, exact for binary inputs; fixed (no parameters)
        t = alpha + beta + gamma
        r0, r1, r2 = relu(t), relu(t - 1), relu(t - 2)
        return r0 - 2 * r1 + 2 * r2, r1 - r2

    def step(self, op, a, b, c, f, l, s):
        z = torch.cat([op, a[:, None], b[:, None], c[:, None], f[:, None], l[:, None], s], 1)
        hid = torch.relu(self.r1(z)); abg = torch.sigmoid(self.r2(hid))
        par, maj = self.core(abg[:, 0], abg[:, 1], abg[:, 2])
        o = self.head(torch.cat([hid, par[:, None], maj[:, None]], 1))
        s_new = torch.cat([maj[:, None], torch.tanh(o[:, 4:])], 1)
        return o[:, 0], o[:, 1:4], s_new

    def init_state(self, N): return torch.zeros(N, 1 + self.m)


def onehot(name, N):
    t = torch.zeros(N, 4); t[:, OPCODES.index(name)] = 1; return t


def clamp01(x): return relu(x) - relu(x - 1)


class HybridCellV2(HybridCell):
    """IM-H v2: identical learned router/readout/state; the programmed core uses SATURATING primitives that are exact at
    integer t and flat within +-0.25 of each integer (contraction), so approximate routed inputs do not accumulate error."""
    @staticmethod
    def core(alpha, beta, gamma):
        t = alpha + beta + gamma
        maj = clamp01(2 * (t - 1.5) + 0.5)
        par = clamp01(2 * (t - 0.5) + 0.5) - clamp01(2 * (t - 1.5) + 0.5) + clamp01(2 * (t - 2.5) + 0.5)
        return par, maj
