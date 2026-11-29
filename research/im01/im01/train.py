"""CIE-IM01 training of IM-T / IM-H cells: random bit tapes of length 1..7, targets from the reference automaton
(task outputs only: output bits at every position, comparison class at the last position; the state is never
supervised). CMP training excludes (negative, negative) operand pairs (registered unseen-sign axis)."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from .cells import OPCODES, onehot
from .verify import ref_step


def batch(opn, T, N, g, exclude_negneg=True):
    A = torch.randint(0, 2, (N, T), generator=g).float(); B = torch.randint(0, 2, (N, T), generator=g).float()
    if opn == "CMP" and exclude_negneg:   # exclude (-,-): resample b's sign bit to 0 where both negative
        both = (A[:, -1] == 1) & (B[:, -1] == 1); B[both, -1] = 0
    C = torch.randint(0, 2, (N,), generator=g).float()
    out = torch.zeros(N, T); cls = torch.zeros(N, dtype=torch.long)
    for n in range(N):
        st = 0 if opn != "CMP" else "EQ"
        for i in range(T):
            st, o, c = ref_step(opn, st, int(A[n, i]), int(B[n, i]), int(C[n]), int(i == 0), int(i == T - 1))
            out[n, i] = o
            if i == T - 1 and c is not None: cls[n] = ["LT", "EQ", "GT"].index(c)
    return A, B, C, out, cls


def precompute(N_per, seed, exclude_negneg=True):
    g = torch.Generator().manual_seed(seed); pool = {}
    for opn in OPCODES:
        for T in range(1, 8):
            pool[(opn, T)] = batch(opn, T, N_per, g, exclude_negneg)
    return pool


def train(cell, steps=4000, bs=512, lr=3e-3, seed=0, pool=None, exclude_negneg=True):
    g = torch.Generator().manual_seed(seed + 1)
    if pool is None: pool = precompute(4096, seed + 2, exclude_negneg)
    opt = torch.optim.Adam(cell.parameters(), lr=lr)
    t0 = time.time(); evals = 0; keys = list(pool)
    for step in range(steps):
        opn, T = keys[int(torch.randint(0, len(keys), (1,), generator=g))]
        A, B, C, out, cls = pool[(opn, T)]
        idx = torch.randint(0, A.shape[0], (bs,), generator=g)
        a, b, c, o, k = A[idx], B[idx], C[idx], out[idx], cls[idx]
        op = onehot(opn, bs); s = cell.init_state(bs); loss = 0.0
        for i in range(T):
            f = torch.full((bs,), float(i == 0)); l = torch.full((bs,), float(i == T - 1))
            logit, cl, s = cell.step(op, a[:, i], b[:, i], c, f, l, s)
            if opn != "CMP": loss = loss + F.binary_cross_entropy_with_logits(logit, o[:, i])
            elif i == T - 1: loss = loss + F.cross_entropy(cl, k)
        evals += bs * T
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(steps=steps, batch=bs, lr=lr, cell_evals=evals, seconds=time.time() - t0)
