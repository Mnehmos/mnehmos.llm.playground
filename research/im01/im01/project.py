"""CIE-IM01 Stage 2A: native discrete state projection and exact product-automaton certification.

ProjectedCell(base, codebook): after every step the state is replaced by its nearest codebook vector (Euclidean).
The codebook is part of the model (counted). It is built from reachable states of the base cell on DEV tapes.

certify_product(cell): breadth-first exploration of the product of the projected cell (finite code set) with the reference
automaton. Exact recurrent execution for every length holds IFF every reachable (code, reference-state) pair emits the
reference output for every input symbol (Proposition 2; sufficiency by induction, necessity by the witness path).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .cells import OPCODES, onehot
from .verify import REF, ref_step


class ProjectedCell(nn.Module):
    def __init__(self, base, codebook):
        super().__init__()
        self.base = base; self.register_buffer("codebook", codebook)

    def project(self, s):
        d = torch.cdist(s, self.codebook)
        return self.codebook[d.argmin(-1)]

    def step(self, op, a, b, c, f, l, s):
        logit, cl, sn = self.base.step(op, a, b, c, f, l, s)
        return logit, cl, self.project(sn)

    def init_state(self, N): return self.base.init_state(N)


@torch.no_grad()
def build_codebook(base, n_seq=1024, L=24, seed=11000):
    """Centroid per (opcode, reference state) of the base cell's reachable states on random DEV tapes (seed range 1xxxx)."""
    g = torch.Generator().manual_seed(seed); codes = []
    for opn in OPCODES:
        R = REF[opn]; N = n_seq; op = onehot(opn, N); s = base.init_state(N)
        A = torch.randint(0, 2, (N, L), generator=g).float(); B = torch.randint(0, 2, (N, L), generator=g).float()
        C = torch.randint(0, 2, (N,), generator=g).float(); st = [R["init"]] * N; buckets = {}
        for i in range(L - 1):
            f = torch.full((N,), float(i == 0)); _, _, s = base.step(op, A[:, i], B[:, i], C, f, torch.zeros(N), s)
            for k in range(N):
                st[k] = ref_step(opn, st[k], int(A[k, i]), int(B[k, i]), int(C[k]), int(i == 0), 0)[0]
                buckets.setdefault(st[k], []).append(s[k])
        for k, v in buckets.items(): codes.append(torch.stack(v).mean(0))
    codes.append(base.init_state(1)[0])
    return torch.stack(codes)


@torch.no_grad()
def certify_product(cell):
    out = {}
    for opn in OPCODES:
        R = REF[opn]; ohot = onehot(opn, 1)
        def step(sv, a, b, c, f, l):
            return cell.step(ohot, torch.tensor([float(a)]), torch.tensor([float(b)]), torch.tensor([float(c)]),
                             torch.tensor([float(f)]), torch.tensor([float(l)]), sv[None])
        start = (tuple(cell.init_state(1)[0].tolist()), R["init"])
        seen = set(); frontier = [(start, 1)]; ok = True; why = ""; worst_logit = float("inf"); worst_gap = float("inf")
        while frontier and ok:
            (code, rs), first = frontier.pop()
            if ((code, rs), first) in seen: continue
            seen.add(((code, rs), first))
            sv = torch.tensor(code)
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        for l in (0, 1):
                            ns, o_ref, cls = ref_step(opn, rs, a, b, c, first, l)
                            logit, cl, sn = step(sv, a, b, c, first, l)
                            if opn in ("ADD", "SUB", "SEL"):
                                worst_logit = min(worst_logit, float(logit[0]) * (1 if o_ref else -1))
                                if (float(logit[0]) > 0) != bool(o_ref): ok, why = False, f"out {rs} {a}{b}{c} f{first} l{l}"
                            if opn == "CMP" and l:
                                j = ["LT", "EQ", "GT"].index(cls); srt = cl[0].sort(descending=True)
                                worst_logit = min(worst_logit, float(cl[0, j] - max(cl[0, i] for i in range(3) if i != j)))
                                if int(cl[0].argmax()) != j: ok, why = False, f"cmp {rs} {a}{b} f{first}"
                            if not l:
                                frontier.append(((tuple(sn[0].tolist()), ns), 0))
                                if hasattr(cell, "codebook"):   # projection robustness: nearest vs second-nearest distance
                                    raw = cell.base.step(ohot, torch.tensor([float(a)]), torch.tensor([float(b)]), torch.tensor([float(c)]),
                                                         torch.tensor([float(first)]), torch.tensor([float(l)]), sv[None])[2]
                                    d = torch.cdist(raw, cell.codebook)[0].sort().values
                                    worst_gap = min(worst_gap, float(d[1] / max(float(d[0]), 1e-12)))
        codes = {c for (c, _), _ in seen}
        out[opn] = dict(certified=ok, reason=why, reachable_pairs=len(seen), reachable_codes=len(codes),
                        worst_output_margin=worst_logit, worst_projection_ratio=worst_gap)
    return out


@torch.no_grad()
def certify_product_fixed_c(cell):
    """Addendum 2A-C: same product BFS as certify_product, but the cond bit c is CONSTANT along each tape (the machine's
    real input language: c = 0 for ADD/SUB/CMP, a fixed per-instance bit for SEL). Run once for each c in {0, 1}.
    Exact (necessary and sufficient) for constant-c tapes."""
    out = {}
    for opn in OPCODES:
        R = REF[opn]; ohot = onehot(opn, 1); res = {}
        for c in (0, 1):
            def step(sv, a, b, f, l):
                return cell.step(ohot, torch.tensor([float(a)]), torch.tensor([float(b)]), torch.tensor([float(c)]),
                                 torch.tensor([float(f)]), torch.tensor([float(l)]), sv[None])
            start = ((tuple(cell.init_state(1)[0].tolist()), R["init"]), 1)
            seen = set(); frontier = [start]; ok = True; why = ""; worst = float("inf"); gap = float("inf")
            while frontier and ok:
                key = frontier.pop()
                if key in seen: continue
                seen.add(key); (code, rs), first = key; sv = torch.tensor(code)
                for a in (0, 1):
                    for b in (0, 1):
                        for l in (0, 1):
                            ns, o_ref, cls = ref_step(opn, rs, a, b, c, first, l)
                            logit, cl, sn = step(sv, a, b, first, l)
                            if opn in ("ADD", "SUB", "SEL"):
                                worst = min(worst, float(logit[0]) * (1 if o_ref else -1))
                                if (float(logit[0]) > 0) != bool(o_ref): ok, why = False, f"out {rs} a{a}b{b}c{c} f{first} l{l}"
                            if opn == "CMP" and l:
                                j = ["LT", "EQ", "GT"].index(cls)
                                worst = min(worst, float(cl[0, j] - max(cl[0, i] for i in range(3) if i != j)))
                                if int(cl[0].argmax()) != j: ok, why = False, f"cmp {rs} a{a}b{b}c{c} f{first}"
                            if not l:
                                frontier.append(((tuple(sn[0].tolist()), ns), 0))
                                if hasattr(cell, "codebook"):
                                    raw = cell.base.step(ohot, torch.tensor([float(a)]), torch.tensor([float(b)]), torch.tensor([float(c)]),
                                                         torch.tensor([float(first)]), torch.tensor([float(l)]), sv[None])[2]
                                    d = torch.cdist(raw, cell.codebook)[0].sort().values
                                    gap = min(gap, float(d[1] / max(float(d[0]), 1e-12)))
            res[c] = dict(certified=ok, reason=why, reachable_pairs=len(seen), worst_output_margin=worst, worst_projection_ratio=gap)
        out[opn] = dict(certified=all(r["certified"] for r in res.values()), by_c=res)
    return out
