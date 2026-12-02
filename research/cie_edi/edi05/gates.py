"""EDI05 gate substrate.

One shared threshold cell: out = [w1*a + w2*b + bias > 0] with the persistent
coefficients (w1, w2, bias) = (-1, -1, 2) held in machine state (`weights`).
Every logical operation below is a composition of that cell; the composition
rules (NOT/AND/OR/XOR/any/eq/mux/less/first) are byte-for-byte the EDI02/EDI04
constructions, extended with a ripple adder (EDI03), a popcount, and pairwise
tournaments.  Activations are counted per *region* so that construction,
verification, editing, scheduling and memory costs are reported separately.

Python control flow in machine.py only ever branches on bits produced by these
gates (clock gating of the selected datapath); it never branches on host data.
"""
import numpy as np
from contextlib import contextmanager


def bits(x, w):
    return np.array([(x >> i) & 1 for i in reversed(range(w))], dtype=np.uint8)


def num(x):
    x = np.asarray(x).astype(int).tolist()
    return int(''.join(map(str, x)), 2) if len(x) else 0


class Gates:
    def __init__(self, weights=(-1, -1, 2)):
        self.w = np.array(weights, dtype=np.int16)
        self.ticks = 0
        self.by_region = {}
        self.region_name = 'other'

    @contextmanager
    def region(self, name):
        prev, self.region_name = self.region_name, name
        try:
            yield
        finally:
            self.region_name = prev

    # --- the single shared neuron -------------------------------------------------
    def N(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8))
        self.ticks += a.size
        self.by_region[self.region_name] = self.by_region.get(self.region_name, 0) + a.size
        return (self.w[0] * a.astype(np.int16) + self.w[1] * b.astype(np.int16) + self.w[2] > 0).astype(np.uint8)

    # --- compositions (identical structure to EDI02/EDI04 Gates) ------------------
    def NOT(self, a): return self.N(a, a)
    def AND(self, a, b): return self.NOT(self.N(a, b))
    def OR(self, a, b): return self.N(self.NOT(a), self.NOT(b))

    def XOR(self, a, b):
        t = self.N(a, b)
        return self.N(self.N(a, t), self.N(b, t))

    def any(self, a):
        a = np.asarray(a, dtype=np.uint8)
        while a.shape[-1] > 1:
            if a.shape[-1] % 2:
                a = np.concatenate((a, np.zeros(a.shape[:-1] + (1,), dtype=np.uint8)), axis=-1)
            a = self.OR(a[..., ::2], a[..., 1::2])
        return a[..., 0]

    def all(self, a):
        return self.NOT(self.any(self.NOT(a)))

    def eq(self, a, b): return self.NOT(self.any(self.XOR(a, b)))

    def mux(self, s, a, b): return self.OR(self.AND(s, a), self.AND(self.NOT(s), b))

    def less(self, a, b):
        """Unsigned a < b on MSB-first bit vectors (EDI02 comparator)."""
        lt = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]), dtype=np.uint8)
        eq = np.ones_like(lt)
        for i in range(a.shape[-1]):
            lt = self.OR(lt, self.AND(eq, self.AND(self.NOT(a[..., i]), b[..., i])))
            eq = self.AND(eq, self.NOT(self.XOR(a[..., i], b[..., i])))
        return lt

    def first(self, a):
        """One-hot first set position (EDI02 Hillis-Steele prefix OR)."""
        p = a.copy(); d = 1
        while d < len(a):
            p = self.OR(p, np.concatenate((np.zeros(d, dtype=np.uint8), p[:-d]))); d *= 2
        return self.AND(a, self.NOT(np.concatenate((np.zeros(1, dtype=np.uint8), p[:-1]))))

    # --- arithmetic (EDI03 ripple adder) -------------------------------------------
    def add(self, a, b):
        carry = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]), dtype=np.uint8)
        out = []
        for i in reversed(range(a.shape[-1])):
            t = self.XOR(a[..., i], b[..., i])
            out.append(self.XOR(t, carry))
            carry = self.OR(self.AND(a[..., i], b[..., i]), self.AND(t, carry))
        return np.stack(out[::-1], axis=-1), carry

    def popcount(self, x, width):
        """Number of set bits along the last axis, as `width`-bit MSB-first vectors,
        by repeated ripple addition (overflow impossible when 2^width > len)."""
        acc = np.zeros(x.shape[:-1] + (width,), dtype=np.uint8)
        for k in range(x.shape[-1]):
            inc = np.zeros_like(acc); inc[..., -1] = x[..., k]
            acc, _ = self.add(acc, inc)
        return acc

    # --- selection ---------------------------------------------------------------
    def read(self, sel, values):
        """Select a row of `values` (rows on axis 0) by one-hot `sel` via AND/OR."""
        v = np.asarray(values, dtype=np.uint8)
        s = sel.reshape(sel.shape + (1,) * (v.ndim - 1))
        return self.any(np.moveaxis(self.AND(s, v), 0, -1))

    def tournament(self, valid, cost, ids, prefer_larger=False):
        """Pairwise tournament over the last candidate axis.  Keeps the left entry on
        ties (lowest index), as EDI03.  Returns (found, cost, id)."""
        valid, cost, ids = valid.copy(), cost.copy(), ids.copy()
        while valid.shape[-1] > 1:
            if valid.shape[-1] % 2:
                pad = lambda x, extra: np.concatenate((x, np.zeros(x.shape[:valid.ndim - 1] + (1,) + extra, dtype=np.uint8)), axis=valid.ndim - 1)
                valid = pad(valid, ()); cost = pad(cost, cost.shape[-1:]); ids = pad(ids, ids.shape[-1:])
            l, r = valid[..., ::2], valid[..., 1::2]
            lc, rc = cost[..., ::2, :], cost[..., 1::2, :]
            better = self.less(lc, rc) if prefer_larger else self.less(rc, lc)
            take = self.AND(r, self.OR(self.NOT(l), better))
            cost = self.mux(take[..., None], rc, lc)
            ids = self.mux(take[..., None], ids[..., 1::2, :], ids[..., ::2, :])
            valid = self.OR(l, r)
        return valid[..., 0], cost[..., 0, :], ids[..., 0, :]
