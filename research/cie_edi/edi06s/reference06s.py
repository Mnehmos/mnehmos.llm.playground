"""Independent scalar references for EDI06S (plain Python integers; no gates).
Used only by the experiment harness as an external control.

- Truth tables use the EDI lane convention: lane l is assignment bits(l, n) with x0 the MSB,
  and the table integer is MSB-first over lanes (R.leaves).
- Workloads are generated here, deterministically from seeds. They are host task supply
  (H_env), not machine decisions.
"""
import random
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'edi05'))
import reference as R  # noqa: E402


# ---------------------------------------------------------------- truth tables
def tt_circuit(n, gates, out):
    W = 2 ** n; full = (1 << W) - 1
    vals = R.leaves(n)
    for a, b in gates:
        vals.append(full ^ (vals[a] & vals[b]))
    return vals[out], vals


def point_value(tt, n, x):
    """Value of table `tt` at assignment x (tuple of n bits, x0 first)."""
    lane = int(''.join(str(int(v)) for v in x), 2) if n else 0
    return (tt >> (2 ** n - 1 - lane)) & 1


def node_tables(n, st):
    """Reference truth table of every valid node of a persisted node table, by its stored
    child pointers.  Also returns structural problems found."""
    W = 2 ** n; full = (1 << W) - 1
    ids = lambda row: int(''.join(str(int(x)) for x in row), 2)
    lv = R.leaves(n)
    tt, bad = {}, []
    for i, v in enumerate(st['n_v']):
        if not v:
            continue
        if i < n + 2:
            if st['n_int'][i]:
                bad.append(f'leaf {i} marked internal')
            tt[i] = lv[i]; continue
        a, b = ids(st['n_a'][i]), ids(st['n_b'][i])
        if not st['n_int'][i] or a >= i or b >= i or a not in tt or b not in tt:
            bad.append(f'node {i} ill-formed ({a},{b})'); continue
        if a > b:
            bad.append(f'node {i} children not canonical')
        tt[i] = full ^ (tt[a] & tt[b])
    return tt, bad


def cone(st, roots):
    ids = lambda row: int(''.join(str(int(x)) for x in row), 2)
    seen, stack = set(), list(roots)
    while stack:
        j = stack.pop()
        if j in seen:
            continue
        seen.add(j)
        if st['n_int'][j]:
            stack += [ids(st['n_a'][j]), ids(st['n_b'][j])]
    return seen


def tree_size(st, j, memo=None):
    ids = lambda row: int(''.join(str(int(x)) for x in row), 2)
    memo = {} if memo is None else memo
    if j in memo:
        return memo[j]
    r = 0 if not st['n_int'][j] else 1 + tree_size(st, ids(st['n_a'][j]), memo) + tree_size(st, ids(st['n_b'][j]), memo)
    memo[j] = r
    return r


# ---------------------------------------------------------------- expressions and compilation
def compile_expr(e, n):
    """Compile an AND/OR/NOT/XOR/NAND/const expression to two-input NAND gates, without
    sharing (every occurrence is rebuilt).  Returns (gates, out ref)."""
    gates = []

    def N(a, b):
        gates.append((a, b)); return n + 2 + len(gates) - 1

    def c(e):
        op = e[0]
        if op == 'var':
            return e[1]
        if op == 'const':
            return n + e[1]
        if op == 'not':
            x = c(e[1]); return N(x, x)
        if op == 'nand':
            return N(c(e[1]), c(e[2]))
        if op == 'and':
            a, b = c(e[1]), c(e[2]); t = N(a, b); t2 = N(a, b); return N(t, t2)
        if op == 'or':
            a, b = c(e[1]), c(e[2]); return N(N(a, a), N(b, b))
        if op == 'xor':
            a, b = c(e[1]), c(e[2]); t = N(a, b); return N(N(a, t), N(b, t))
        raise ValueError(op)
    out = c(e)
    return gates, out


def rand_expr(rng, n, ops):
    if ops == 0:
        return ('var', rng.randrange(n))
    op = rng.choice(['and', 'or', 'xor', 'not', 'and', 'or'])
    if op == 'not':
        return ('not', rand_expr(rng, n, ops - 1))
    k = rng.randrange(ops)
    return (op, rand_expr(rng, n, k), rand_expr(rng, n, ops - 1 - k))


RULE_REWRITES = ['comm', 'dneg', 'demorgan', 'ident']          # caught by local rules / strash
SEMANTIC_REWRITES = ['assoc', 'absorb', 'distrib', 'xorform']  # need observation or proof beyond rules


def rewrite(rng, e, kind, n):
    """Apply one semantics-preserving rewrite of `kind` at a random applicable position.
    Returns (new expression, applied?)."""
    pos = []

    def walk(x, path):
        pos.append(path)
        for i, ch in enumerate(x[1:], 1):
            if isinstance(ch, tuple):
                walk(ch, path + (i,))
    walk(e, ())
    rng.shuffle(pos)

    def get(x, p):
        for i in p:
            x = x[i]
        return x

    def put(x, p, y):
        if not p:
            return y
        lst = list(x); lst[p[0]] = put(x[p[0]], p[1:], y); return tuple(lst)

    for p in pos:
        x = get(e, p); y = None
        if kind == 'comm' and x[0] in ('and', 'or', 'xor'):
            y = (x[0], x[2], x[1])
        elif kind == 'dneg':
            y = ('not', ('not', x))
        elif kind == 'demorgan' and x[0] == 'and':
            y = ('not', ('or', ('not', x[1]), ('not', x[2])))
        elif kind == 'demorgan' and x[0] == 'or':
            y = ('not', ('and', ('not', x[1]), ('not', x[2])))
        elif kind == 'ident':
            y = ('and', x, ('const', 1))
        elif kind == 'assoc' and x[0] in ('and', 'or') and x[1][0] == x[0]:
            y = (x[0], x[1][1], (x[0], x[1][2], x[2]))
        elif kind == 'assoc' and x[0] in ('and', 'or') and x[2][0] == x[0]:
            y = (x[0], (x[0], x[1], x[2][1]), x[2][2])
        elif kind == 'absorb':
            y = ('or', x, ('and', x, ('var', rng.randrange(n))))
        elif kind == 'distrib' and x[0] == 'and' and x[2][0] == 'or':
            y = ('or', ('and', x[1], x[2][1]), ('and', x[1], x[2][2]))
        elif kind == 'xorform' and x[0] == 'xor':
            y = ('or', ('and', x[1], ('not', x[2])), ('and', ('not', x[1]), x[2]))
        if y is not None:
            return put(e, p, y), True
    return e, False


def minterm(rng, n):
    lits = [('var', i) if rng.random() < .5 else ('not', ('var', i)) for i in range(n)]
    e = lits[0]
    for l in lits[1:]:
        e = ('and', e, l)
    return e


def workload(n, seed, kc, bases=24, variants=5, randoms=40, near=16):
    """F1 equivalent variants, F2 random NAND circuits, F3 near-collisions (differ on one point)."""
    rng = random.Random(seed)
    out = []

    def emit(fam, e, tag):
        gates, o = compile_expr(e, n)
        if len(gates) <= kc:
            out.append(dict(family=fam, tag=tag, gates=gates, out=o)); return True
        return False

    b = 0
    while b < bases:
        base = rand_expr(rng, n, rng.randrange(3, 6))
        if not emit('F1', base, f'b{b}v0'):
            continue
        made = 1; tries = 0
        while made < variants and tries < 60:
            tries += 1
            e = base
            kinds = [rng.choice(RULE_REWRITES + SEMANTIC_REWRITES) for _ in range(rng.randrange(1, 4))]
            for k in kinds:
                e, _ = rewrite(rng, e, k, n)
            if e != base and emit('F1', e, f'b{b}v{made}:' + '+'.join(kinds)):
                made += 1
        b += 1
    for r in range(randoms):
        k = rng.randrange(6, min(kc, 24) + 1)
        gates = []
        for j in range(k):
            lim = n + 2 + j
            lo = max(0, lim - 6) if j and rng.random() < .7 else 0   # bias toward recent gates
            gates.append((rng.randrange(lo, lim), rng.randrange(lo, lim)))
        out.append(dict(family='F2', tag=f'r{r}', gates=gates, out=n + 2 + k - 1))
    q = 0
    while q < near:
        f = rand_expr(rng, n, rng.randrange(3, 5)); m = minterm(rng, n)
        trio = [f, ('xor', f, m), ('or', f, m)]
        cs = [compile_expr(e, n) for e in trio]
        if all(len(gs) <= kc for gs, _ in cs):
            for i, (gs, o) in enumerate(cs):
                out.append(dict(family='F3', tag=f'q{q}.{i}', gates=gs, out=o))
            q += 1
    return out
