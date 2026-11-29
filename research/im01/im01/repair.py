"""CIE-IM01 Stage 2A-R: counterexample-guided repair (witness tapes, output-only targets, straight-through projection)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .cells import OPCODES, onehot
from .project import ProjectedCell
from .train import batch, precompute
from .verify import REF, ref_step


@torch.no_grad()
def find_witness(cell):
    """BFS like project.certify_product, but returns the first counterexample as an input tape (opcode, A, B, c) or None."""
    for opn in OPCODES:
        R = REF[opn]; ohot = onehot(opn, 1)
        def step(sv, a, b, c, f, l):
            return cell.step(ohot, torch.tensor([float(a)]), torch.tensor([float(b)]), torch.tensor([float(c)]),
                             torch.tensor([float(f)]), torch.tensor([float(l)]), sv[None])
        start = ((tuple(cell.init_state(1)[0].tolist()), R["init"]), 1)
        parent = {start: None}; queue = [start]
        while queue:
            key = queue.pop(0); (code, rs), first = key; sv = torch.tensor(code)
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        for l in (0, 1):
                            ns, o_ref, cls = ref_step(opn, rs, a, b, c, first, l)
                            logit, cl, sn = step(sv, a, b, c, first, l)
                            bad = (opn != "CMP" and (float(logit[0]) > 0) != bool(o_ref)) or \
                                  (opn == "CMP" and l and int(cl[0].argmax()) != ["LT", "EQ", "GT"].index(cls))
                            if bad:
                                path = [(a, b)]; k = key
                                while parent[k] is not None: k, sym = parent[k]; path.append(sym)
                                path = path[::-1]
                                return opn, [p[0] for p in path], [p[1] for p in path], c
                            if not l:
                                nk = ((tuple(sn[0].tolist()), ns), 0)
                                if nk not in parent: parent[nk] = (key, (a, b)); queue.append(nk)
    return None


def targets(opn, A, B, C):
    N, T = A.shape; out = torch.zeros(N, T); cls = torch.zeros(N, dtype=torch.long)
    for n in range(N):
        st = REF[opn]["init"]
        for i in range(T):
            st, o, c = ref_step(opn, st, int(A[n, i]), int(B[n, i]), int(C[n]), int(i == 0), int(i == T - 1))
            out[n, i] = o
            if i == T - 1 and c is not None: cls[n] = ["LT", "EQ", "GT"].index(c)
    return out, cls


def finetune_st(pcell, cex_pool, steps=1000, bs=256, lr=1e-3, seed=6, base_pool=None):
    base = pcell.base; g = torch.Generator().manual_seed(seed)
    base_pool = base_pool or precompute(1024, seed + 2, exclude_negneg=False)
    opt = torch.optim.Adam(base.parameters(), lr=lr); keys = list(base_pool); evals = 0
    for it in range(steps):
        if cex_pool and it % 2 == 1:
            opn, A, B, C, out, cls = cex_pool[int(torch.randint(0, len(cex_pool), (1,), generator=g))]
        else:
            opn, T = keys[int(torch.randint(0, len(keys), (1,), generator=g))]; A, B, C, out, cls = base_pool[(opn, T)]
        idx = torch.randint(0, A.shape[0], (bs,), generator=g); a, b, c, o, k = A[idx], B[idx], C[idx], out[idx], cls[idx]
        T = a.shape[1]; op = onehot(opn, bs); s = base.init_state(bs); loss = 0.0
        for i in range(T):
            f = torch.full((bs,), float(i == 0)); l = torch.full((bs,), float(i == T - 1))
            logit, cl, sn = base.step(op, a[:, i], b[:, i], c, f, l, s)
            s = sn + (pcell.project(sn) - sn).detach()            # straight-through projection
            if opn != "CMP": loss = loss + F.binary_cross_entropy_with_logits(logit, o[:, i])
            elif i == T - 1: loss = loss + F.cross_entropy(cl, k)
        evals += bs * T; opt.zero_grad(); loss.backward(); opt.step()
    return evals


def make_cex(opn, Aw, Bw, cw, g, n_rand=255):
    T = len(Aw)
    A = torch.cat([torch.tensor([Aw], dtype=torch.float32), torch.randint(0, 2, (n_rand, T), generator=g).float()])
    B = torch.cat([torch.tensor([Bw], dtype=torch.float32), torch.randint(0, 2, (n_rand, T), generator=g).float()])
    C = torch.cat([torch.tensor([float(cw)]), torch.randint(0, 2, (n_rand,), generator=g).float()])
    out, cls = targets(opn, A, B, C)
    return (opn, A, B, C, out, cls)
