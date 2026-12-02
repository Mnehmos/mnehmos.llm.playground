"""Independent scalar references for EDI05 (plain Python integers; no gates, no
NumPy datapaths).  Used only by the experiment harness as an external control."""
import itertools


def lane_int(vec):
    """MSB-first lane vector -> integer (EDI03 address convention)."""
    return int(''.join(str(int(x)) for x in vec), 2)


def leaves(n):
    W = 2 ** n
    lanes = list(itertools.product([0, 1], repeat=n))
    out = [lane_int([l[i] for l in lanes]) for i in range(n)]
    return out + [0, (1 << W) - 1]


def closure(n, B=256):
    """Exact minimum NAND-tree cost (leaf 0, +1 per NAND) of every n-input function
    whose optimum is < B (Bellman fixed point by repeated relaxation)."""
    W = 2 ** n; mask = (1 << W) - 1
    d = {x: 0 for x in leaves(n)}
    changed = True
    while changed:
        changed = False
        items = list(d.items())
        for a, ca in items:
            for b, cb in items:
                k, c = mask ^ (a & b), ca + cb + 1
                if c < B and c < d.get(k, B):
                    d[k] = c; changed = True
    return d


def check_store(st, n):
    """Independent audit of a semantic store snapshot.  Returns a list of violations
    and the reconstructed (semantic -> (cost, tree size)) map."""
    W = 2 ** n; mask = (1 << W) - 1
    v = [int(x) for x in st['v']]; C = len(v)
    key = [lane_int(k) for k in st['key']]
    cost = [lane_int(c) for c in st['cost']]
    leaf = [int(x) for x in st['leaf']]
    pay = [lane_int(p) for p in st['pay']]
    ca = [p >> 8 for p in pay]; cbb = [p & 255 for p in pay]
    bad = []
    occ = sum(v)
    if v != [1] * occ + [0] * (C - occ):
        bad.append('valid slots are not a prefix')
    seen = {}
    for i in range(C):
        if not v[i]:
            continue
        if key[i] in seen:
            bad.append(f'duplicate key {key[i]} in slots {seen[key[i]]},{i}')
        seen[key[i]] = i
        if leaf[i]:
            if cost[i] != 0:
                bad.append(f'leaf {i} cost {cost[i]}')
            continue
        a, b = ca[i], cbb[i]
        if not (a < C and b < C and v[a] and v[b]):
            bad.append(f'slot {i}: dangling child {a},{b}')
            continue
        if mask ^ (key[a] & key[b]) != key[i]:
            bad.append(f'slot {i}: key != NAND(children)')
        if not cost[a] + cost[b] + 1 <= cost[i]:
            bad.append(f'slot {i}: cost {cost[i]} < {cost[a]}+{cost[b]}+1')
    recon = {}

    def tree(i, depth=0):
        if depth > C:
            raise RecursionError('pointer cycle')
        if leaf[i]:
            return key[i], 0
        x, sx = tree(ca[i], depth + 1); y, sy = tree(cbb[i], depth + 1)
        return mask ^ (x & y), sx + sy + 1

    for i in range(C):
        if v[i] and not any(m.startswith(f'slot {i}:') for m in bad):
            try:
                sem, size = tree(i)
                if sem != key[i]:
                    bad.append(f'slot {i}: reconstruction denotes {sem} not {key[i]}')
                if size > cost[i]:
                    bad.append(f'slot {i}: reconstruction size {size} > cost {cost[i]}')
                recon[key[i]] = (cost[i], size)
            except RecursionError:
                bad.append(f'slot {i}: pointer cycle')
    return bad, recon


# ------------------------------------------------------------------ modules
def module_wires(prog):
    """Wire truth tables (4 lanes (a,b) = 00,01,10,11) with EDI04 neural-read
    semantics: a reference to a not-yet-existing wire reads 0."""
    v = [0b0011, 0b0101, 0b0000, 0b1111]
    for a, b in prog:
        x = v[a] if a < len(v) else 0
        y = v[b] if b < len(v) else 0
        v.append(0b1111 ^ (x & y))
    return v


def live(prog, w):
    seen = set()
    stack = [w]
    while stack:
        u = stack.pop()
        if u < 4 or u in seen or u - 4 >= len(prog):
            continue
        seen.add(u)
        stack.extend(prog[u - 4])
    return len(seen)


def well_formed(prog, out):
    return all(a < 4 + i and b < 4 + i for i, (a, b) in enumerate(prog)) and out < 4 + len(prog)


def edit_reference(prog, out):
    """EDI05 policy: repeat {pick the cheapest (live cone) strictly cheaper wire with
    the same 4-lane table, ties lowest index} until none.  Returns (final, commits)."""
    v = module_wires(prog)
    commits = 0
    while True:
        cands = [(live(prog, w), w) for w in range(4 + len(prog))
                 if v[w] == v[out] and live(prog, w) < live(prog, out)]
        if not cands:
            return out, commits
        out = min(cands)[1]; commits += 1


def edi04_reference(prog, out):
    """Original EDI04 policy: earliest wire with the same 4-lane table."""
    v = module_wires(prog)
    return min(i for i in range(4 + len(prog)) if v[i] == v[out])
