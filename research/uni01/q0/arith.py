"""Constructed neural integer arithmetic (origin: programmed, CPU01 construction).

Every bit operation is a ReLU circuit. Integers are W-bit two's complement vectors;
conversion between Python ints and bit vectors is programmed I/O.

Full adder (3 ReLU units), exact for binary a, b, c:
    x = a + b + c;  h0 = relu(x), h1 = relu(x - 1), h2 = relu(x - 2)
    sum = h0 - 2*h1 + 2*h2,   carry = h1 - h2
AND(a, b) = relu(a + b - 1).   NOT(a) = 1 - a (affine, no unit).
"""
import numpy as np

W = 64
MASK = (1 << W) - 1


class Counter:
    relu = 0  # ReLU activations evaluated (expenditure accounting)


def relu(x):
    Counter.relu += x.size
    return np.maximum(x, 0)


def to_bits(vals):
    """ints -> (N, W) bit matrix, least significant bit first."""
    vals = [int(v) & MASK for v in np.atleast_1d(vals)]
    return np.array([[(v >> i) & 1 for i in range(W)] for v in vals], dtype=np.int64)


def from_bits(b):
    out = []
    for row in b:
        v = int(sum(int(bit) << i for i, bit in enumerate(row)))
        out.append(v - (1 << W) if v >> (W - 1) else v)
    return out


def full_adder(a, b, c):
    x = a + b + c
    h0, h1, h2 = relu(x), relu(x - 1), relu(x - 2)
    return h0 - 2 * h1 + 2 * h2, h1 - h2


def add_bits(a, b, carry=0):
    out = np.zeros_like(a)
    c = np.full(a.shape[0], carry, dtype=np.int64)
    for i in range(W):
        out[:, i], c = full_adder(a[:, i], b[:, i], c)
    return out


def and_bits(a, s):
    return relu(a + s - 1)


def mul_bits(a, b):
    acc = np.zeros_like(a)
    for i in range(W):
        if not b[:, i:].any():
            break
        part = np.zeros_like(a)  # (a << i) AND b_i, from ReLU AND units
        part[:, i:] = and_bits(a[:, :W - i], b[:, i:i + 1])
        acc = add_bits(acc, part)
    return acc


def sub_bits(a, b):
    return add_bits(a, 1 - b, carry=1)


# integer front-ends (scalars or lists) -------------------------------------------
def _lift(f, x, y):
    r = from_bits(f(to_bits(x), to_bits(y)))
    return r if isinstance(x, (list, tuple, np.ndarray)) else r[0]


def add(x, y): return _lift(add_bits, x, y)
def sub(x, y): return _lift(sub_bits, x, y)
def mul(x, y): return _lift(mul_bits, x, y)


def wrap(v):
    v &= MASK
    return v - (1 << W) if v >> (W - 1) else v


def self_test(n=10000, seed=1234):
    """Q10: truth table plus n random additions, subtractions and multiplications."""
    tt = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                s, k = full_adder(np.array([a]), np.array([b]), np.array([c]))
                tt += int(s[0] == (a + b + c) % 2 and k[0] == (a + b + c) // 2)
    rng = np.random.default_rng(seed)
    xs = [int(v) for v in rng.integers(-2**31, 2**31, n)]
    ys = [int(v) for v in rng.integers(-2**31, 2**31, n)]
    ok = {"add": sum(r == wrap(x + y) for r, x, y in zip(add(xs, ys), xs, ys)),
          "sub": sum(r == wrap(x - y) for r, x, y in zip(sub(xs, ys), xs, ys)),
          "mul": sum(r == wrap(x * y) for r, x, y in zip(mul(xs, ys), xs, ys))}
    return {"truth_table": f"{tt}/8", **{k: f"{v}/{n}" for k, v in ok.items()},
            "exact": tt == 8 and all(v == n for v in ok.values())}
