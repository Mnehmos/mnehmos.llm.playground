"""Independent scalar references for EDI06 (plain Python integers; no gates).
Used only by the experiment harness as an external control."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'edi05'))
import reference as R  # noqa: E402  (EDI05 references: leaves, check_store, module_wires, live, ...)


def opt_levels(n, max_level, stop_when=None, max_pairs=5 * 10 ** 7):
    """Exact minimum NAND-tree cost of every n-input function with optimum <= max_level,
    by layered enumeration over the *whole* function space (not a store).
    Level L = {NAND(a, b) : opt a + opt b + 1 = L} minus lower levels.
    `stop_when(opt)` may end early (e.g. once given keys are all found)."""
    W = 2 ** n; full = (1 << W) - 1
    opt = {x: 0 for x in R.leaves(n)}
    levels = [sorted(opt)]
    pairs = 0
    for L in range(1, max_level + 1):
        new = set()
        for i in range(L):
            j = L - 1 - i
            if j < i:
                break
            A, B = levels[i], levels[j]
            pairs += len(A) * len(B)
            if pairs > max_pairs:
                return opt, levels, False
            for a in A:
                for b in B:
                    k = full ^ (a & b)
                    if k not in opt:
                        new.add(k)
        for k in new:
            opt[k] = L
        levels.append(sorted(new))
        if stop_when is not None and stop_when(opt):
            break
    return opt, levels, True


def store_entries(st):
    """slot -> (key, cost, leaf, childA, childB) for valid slots."""
    out = {}
    for i, v in enumerate(st['v']):
        if v:
            p = R.lane_int(st['pay'][i])
            out[i] = (R.lane_int(st['key'][i]), R.lane_int(st['cost'][i]), int(st['leaf'][i]), p >> 8, p & 255)
    return out


def witness_internal(ent, slot):
    """Internal slots of the witness circuit named by the stable pointers (shared DAG)."""
    seen, stack = set(), [slot]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        if not ent[u][2]:
            stack += [ent[u][3], ent[u][4]]
    return sorted(u for u in seen if not ent[u][2]), sorted(u for u in seen if ent[u][2])


def downward_closed(stored_opt, opt_all):
    """Is every function whose optimum is below the store's maximum optimum stored?"""
    top = max(stored_opt.values())
    missing = [k for k, c in opt_all.items() if c < top and k not in stored_opt]
    return not missing, len(missing)


def mask_separates(keys, mask_lanes, W):
    """Do the masked lanes separate every pair of distinct stored keys?"""
    sel = [W - 1 - l for l in mask_lanes]          # lane l (MSB-first) is bit W-1-l of the integer
    proj = set()
    for k in keys:
        p = tuple((k >> b) & 1 for b in sel)
        if p in proj:
            return False
        proj.add(p)
    return True


def embed(tab4, n):
    """Embed a 2-input table (4 lanes, (x0,x1) MSB-first) into n inputs (x0, x1 the
    two most significant inputs; the other inputs unused)."""
    W = 2 ** n; rep = W // 4
    out = 0
    for lane in range(W):
        out = (out << 1) | ((tab4 >> (3 - lane // rep)) & 1)
    return out


def reorg_reference(st, n, prog, out, cur, K=8):
    """Reference for one reorganization transaction on module (prog, out) with live
    cost `cur` against the store snapshot `st`.  Returns (commit, new_prog, new_out, info)."""
    ent = store_entries(st)
    f = embed(R.module_wires(prog)[out], n)
    hs = [s for s, e in ent.items() if e[0] == f]
    info = dict(hit=bool(hs))
    if not hs:
        return False, prog, out, info
    internal, leaves = witness_internal(ent, hs[0])
    leafwire = {0: 0, 1: 1, n: 2, n + 1: 3}
    info.update(witness_dag=len(internal), leaves_ok=all(l in leafwire for l in leaves), fits=len(internal) <= K)
    if not (info['leaves_ok'] and info['fits']):
        return False, prog, out, info
    wire = dict(leafwire)
    for r, s in enumerate(internal):
        wire[s] = 4 + r
    newp = [(wire[ent[s][3]], wire[ent[s][4]]) for s in internal] + [(0, 0)] * (K - len(internal))
    newo = wire[hs[0]]
    info['valid'] = R.well_formed(newp, newo)
    info['cert'] = R.module_wires(newp)[newo] == R.module_wires(prog)[out]
    newc = R.live(newp, newo)
    info['new_cost'] = newc
    commit = info['valid'] and info['cert'] and newc < cur
    return commit, (newp if commit else prog), (newo if commit else out), info
