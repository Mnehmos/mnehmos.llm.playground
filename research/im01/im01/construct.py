"""CIE-IM01 Stage 2E: programmed strategy generators (labelled as such; counted in the system).

Every candidate's values on the training examples are computed by the NEURAL machine (batched passes, fixed 32-bit tapes).
The generator itself only enumerates syntax, deduplicates decoded value vectors and checks consistency.
(b) enumerative: bottom-up by size with observational-equivalence pruning.
(c) observation-guided: bottom-up pool to a smaller size + one level of goal inversion triggered by observations.
"""
from __future__ import annotations

import torch

from . import bench as BN
from .machine import Machine

W = 32; LIM = 1 << 28
BINOPS = ["ADD", "SUB", "MUL", "MOD", "MIN", "MAX"]; COMM = {"ADD", "MUL", "MIN", "MAX", "GCD"}
LEAVES = [("VAR", 0), ("VAR", 1), ("VAR", 2), ("NUM", 0), ("NUM", 1), ("NUM", 2)]


def decode(T):
    """(R, w) hard bits -> int64 two's complement (exact while |value| < 2^62)."""
    w = min(T.shape[1], 63); b = T[:, :w].round().long()
    wts = torch.ones(w, dtype=torch.long) << torch.arange(w); wts[-1] = -wts[-1]
    return (b * wts).sum(1)


class Engine:
    def __init__(self, cell, chunk=120000):
        self.m = Machine(cell); self.chunk = chunk; self.candidates = 0

    def apply(self, op, X, Y=None):
        """X, Y: (n, E, W). Returns (tapes (n, E, W), values (n, E) int64, valid (n,) bool)."""
        n, E, _ = X.shape; X2 = X.reshape(n * E, W); Y2 = Y.reshape(n * E, W) if Y is not None else None
        outs, vals, bad = [], [], []
        for s in range(0, n * E, self.chunk):
            x = X2[s:s + self.chunk]; y = Y2[s:s + self.chunk] if Y2 is not None else None; und = torch.zeros(len(x), dtype=torch.bool)
            if op == "ADD": t = self.m.add_w(x, y, W)
            elif op == "SUB": t = self.m.sub_w(x, y, W)
            elif op == "MUL": t = self.m.mul(x, y)
            elif op == "MOD": _, t, bz = self.m.divmod(x, y); und = bz.bool()
            elif op == "MIN": t = self.m.minmax(x, y)[0]
            elif op == "MAX": t = self.m.minmax(x, y)[1]
            elif op == "ABS": t = self.m.abs(x)
            else: raise ValueError(op)
            v = decode(t); outs.append(t[:, :W]); vals.append(v); bad.append(und | (v.abs() >= LIM))
        T = torch.cat(outs).reshape(n, E, W); V = torch.cat(vals).reshape(n, E); B = torch.cat(bad).reshape(n, E).any(1)
        self.candidates += n
        return T, V, ~B


def enumerate_pool(engine, a, b, m, max_size, on_new=None, envd=None, stop_value=None, binops=None, unops=None, flag_var=None):
    """Bottom-up enumeration. Returns (index: value-tuple -> (expr, size, ordinal), pool: size -> (exprs, tapes, values),
    total_generated). `ordinal` counts every generated candidate (incl. pruned and duplicates) before the expression."""
    env = envd if envd is not None else {0: a, 1: b, 2: m}; E = len(next(iter(env.values())))
    leaves = [("VAR", k) for k in sorted(env)] + [("NUM", 0), ("NUM", 1), ("NUM", 2)] if envd is not None else LEAVES
    index = {}; pool = {}; gen = 0
    binops = binops or BINOPS; unops = unops or ["ABS"]
    key = (lambda v, e: v) if flag_var is None else (lambda v, e: (v, contains_var(e, flag_var)))   # 3B-R: keep x-using programs apart
    def leaf_vals(l): return env[l[1]] if l[0] == "VAR" else [l[1]] * E
    exprs, tapes, vals = [], [], []
    for l in leaves:
        gen += 1; v = tuple(leaf_vals(l))
        if key(v, l) in index: continue
        index[key(v, l)] = (l, 1, gen); exprs.append(l); tapes.append(BN.to_bits_fast(list(v), W)); vals.append(v)
        if on_new: on_new(l, v, 1, gen)
    pool[1] = (exprs, torch.stack(tapes), vals)
    for s in range(2, max_size + 1):
        if stop_value is not None and stop_value in index: break       # iterative deepening: stop at the first size that matches
        ne, nt, nv = [], [], []
        jobs = []
        for u in unops:
            if s - 1 in pool: jobs.append((u, s - 1, None))
        for op in binops:
            for i in range(1, s - 1):
                j = s - 1 - i
                if i in pool and j in pool and not (op in COMM and i > j): jobs.append((op, i, j))
        for op, i, j in jobs:
            Ei, Ti, _ = pool[i]
            if j is None:
                X, Y, pairs = Ti, None, [(k,) for k in range(len(Ei))]
            else:
                Ej, Tj, _ = pool[j]
                if op in COMM and i == j:
                    ii, jj = torch.triu_indices(len(Ei), len(Ei))
                else:
                    ii, jj = torch.meshgrid(torch.arange(len(Ei)), torch.arange(len(Ej)), indexing="ij"); ii, jj = ii.flatten(), jj.flatten()
                pairs = list(zip(ii.tolist(), jj.tolist())); X, Y = Ti[ii], Tj[jj]
            for c0 in range(0, len(pairs), 20000):
                P = pairs[c0:c0 + 20000]
                if j is None: T, V, ok = engine.apply(op, X[c0:c0 + 20000])
                else: T, V, ok = engine.apply(op, X[c0:c0 + 20000], Y[c0:c0 + 20000])
                Vl = V.tolist(); okl = ok.tolist()
                for q, p in enumerate(P):
                    gen += 1
                    if not okl[q]: continue
                    v = tuple(Vl[q])
                    e = (op, Ei[p[0]]) if j is None else (op, Ei[p[0]], pool[j][0][p[1]])
                    if key(v, e) in index: continue
                    index[key(v, e)] = (e, s, gen); ne.append(e); nt.append(T[q]); nv.append(v)
                    if on_new: on_new(e, v, s, gen)
        if ne: pool[s] = (ne, torch.stack(nt), nv)
        engine.gen_at_size = getattr(engine, 'gen_at_size', {}); engine.gen_at_size[s] = gen
    return index, pool, gen


def size_of(e):
    if e[0] in ("VAR", "NUM"): return 1
    return 1 + sum(size_of(s) for s in e[1:])


def guided(engine, pool, index, f, env, max_pool):
    m = env[2]
    """(c): returns (expr or None, candidates_executed_by_inversion, pool_size_reached, rule)."""
    E = len(f); ft = BN.to_bits_fast(list(f), W)[None]; extra = 0
    goals = [("direct", tuple(f), lambda X: X)]
    for l in LEAVES:
        lv = BN.to_bits_fast([l[1]] * E if l[0] == "NUM" else list(env[l[1]]), W)[None]
        for name, op, X, Y, wrap in (("f-l", "SUB", ft, lv, lambda X, l=l: ("ADD", X, l)),
                                     ("f+l", "ADD", ft, lv, lambda X, l=l: ("SUB", X, l)),
                                     ("l-f", "SUB", lv, ft, lambda X, l=l: ("SUB", l, X))):
            _, V, ok = engine.apply(op, X, Y); extra += 1
            if bool(ok[0]): goals.append((name, tuple(V[0].tolist()), wrap))
    O1 = all(0 <= f[k] < m[k] for k in range(E)); O2 = all(x >= 0 for x in f)
    mt = BN.to_bits_fast(list(m), W)
    for s in range(1, max_pool + 1):
        if s not in pool: continue
        exprs, T, vals = pool[s]; local = {v: k for k, v in enumerate(vals)}
        for name, g, wrap in goals:
            if g in local: return wrap(exprs[local[g]]), extra, s, name
        if O1:
            _, V, ok = engine.apply("MOD", T, mt[None].expand(len(exprs), -1, -1)); extra += len(exprs)
            for k, (row, o) in enumerate(zip(V.tolist(), ok.tolist())):
                if o and tuple(row) == tuple(f): return ("MOD", exprs[k], ("VAR", 2)), extra, s, "O1 mod m"
        if O2:
            _, V, ok = engine.apply("ABS", T); extra += len(exprs)
            for k, (row, o) in enumerate(zip(V.tolist(), ok.tolist())):
                if o and tuple(row) == tuple(f): return ("ABS", exprs[k]), extra, s, "O2 abs"
    return None, extra, max_pool, None


def contains_var(e, k):
    if e[0] == "VAR": return e[1] == k
    if e[0] == "NUM": return False
    return any(contains_var(c, k) for c in e[1:])
