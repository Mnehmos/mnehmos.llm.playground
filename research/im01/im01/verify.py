"""CIE-IM01 verification: exact evaluation against reference semantics, and an inductive all-length certificate for the
single-pass opcodes (interval arithmetic over boxes of reachable cell states, related to the reference automaton)."""
from __future__ import annotations

import time

import torch

from . import bench as BN
from .cells import OPCODES, onehot


def evaluate(machine, op, A, B, C, M, L, chunk=8192):
    """Exact accuracy of `op` on operand lists (L-bit signed). Returns (n_correct, n)."""
    ok = 0
    for s in range(0, len(A), chunk):
        a, b, c, m = A[s:s + chunk], B[s:s + chunk], C[s:s + chunk], M[s:s + chunk]
        enc = BN.to_bits_fast if L < 60 else BN.to_bits
        TA, TB, TM = enc(a, L), enc(b, L), enc(m, L + 1)
        val, und = machine.op(op, TA, TB, torch.tensor(c, dtype=torch.float32), TM)
        got = BN.from_bits(val); und = und.round().long().tolist()
        for i in range(len(a)):
            ref, ru = BN.ref(op, a[i], b[i], c[i], m[i])
            ok += (und[i] == 1) if ru else (und[i] == 0 and got[i] == ref)
    return ok, len(A)


# ---------------------------------------------------------------- inductive certificate
REF = {   # reference automata for the cell's single-pass opcodes: state transitions and outputs, per input bits
    "ADD": dict(init=0, states=[0, 1]),
    "SUB": dict(init=0, states=[0, 1]),
    "CMP": dict(init="EQ", states=["LT", "EQ", "GT"]),
    "SEL": dict(init=0, states=[0]),
}


def ref_step(opn, st, a, b, c, f, l):
    """Returns (next_state, out_bit, cmp_class or None)."""
    if opn == "ADD":
        t = a + b + st; return t // 2, t % 2, None
    if opn == "SUB":
        t = a + (1 - b) + st + f; return t // 2, t % 2, None
    if opn == "SEL":
        return 0, (a if c else b), None
    # CMP: LSB-first scan; sign position swaps the roles
    if a != b:
        if not l: st = "GT" if a > b else "LT"
        else: st = "LT" if a > b else "GT"
    return st, 0, st


def ibp_step(cell, op, a, b, c, f, l, lo, hi):
    """Interval bound propagation of one cell step: state box [lo, hi] (1, m), point inputs. Returns (out_lo, out_hi,
    cmp_lo, cmp_hi, s_lo, s_hi)."""
    def lin(Wt, bias, lo, hi):
        Wp, Wn = Wt.clamp(min=0), Wt.clamp(max=0)
        return lo @ Wp.T + hi @ Wn.T + bias, hi @ Wp.T + lo @ Wn.T + bias
    pre = torch.tensor([[*op, a, b, c, f, l]], dtype=torch.float32)
    xlo = torch.cat([pre, lo], 1); xhi = torch.cat([pre, hi], 1)
    name = type(cell).__name__
    if name == "ProgrammedCell":
        h1 = lin(cell.W1, cell.b1, xlo, xhi); h1 = (h1[0].clamp(min=0), h1[1].clamp(min=0))
        h2 = lin(cell.W2, cell.b2, *h1); h2 = (h2[0].clamp(min=0), h2[1].clamp(min=0))
        o = lin(cell.Wo, cell.bo, *h2)
        return o[0][:, 0], o[1][:, 0], o[0][:, 1:4], o[1][:, 1:4], o[0][:, 4:7], o[1][:, 4:7]
    if name == "TrainedCell":
        z = (xlo, xhi)
        for L_ in cell.hidden:
            z = lin(L_.weight, L_.bias, *z); z = (z[0].clamp(min=0), z[1].clamp(min=0))
        o = lin(cell.out.weight, cell.out.bias, *z)
        return o[0][:, 0], o[1][:, 0], o[0][:, 1:4], o[1][:, 1:4], torch.tanh(o[0][:, 4:]), torch.tanh(o[1][:, 4:])
    if name == "HybridCell":
        h = lin(cell.r1.weight, cell.r1.bias, xlo, xhi); h = (h[0].clamp(min=0), h[1].clamp(min=0))
        g = lin(cell.r2.weight, cell.r2.bias, *h); g = (torch.sigmoid(g[0]), torch.sigmoid(g[1]))
        tlo, thi = g[0].sum(1, keepdim=True), g[1].sum(1, keepdim=True)
        r = [(torch.clamp(tlo - k, min=0), torch.clamp(thi - k, min=0)) for k in (0, 1, 2)]
        par = (r[0][0] - 2 * r[1][1] + 2 * r[2][0], r[0][1] - 2 * r[1][0] + 2 * r[2][1])
        maj = (r[1][0] - r[2][1], r[1][1] - r[2][0])
        zlo = torch.cat([h[0], par[0], maj[0]], 1); zhi = torch.cat([h[1], par[1], maj[1]], 1)
        o = lin(cell.head.weight, cell.head.bias, zlo, zhi)
        s_lo = torch.cat([maj[0], torch.tanh(o[0][:, 4:])], 1); s_hi = torch.cat([maj[1], torch.tanh(o[1][:, 4:])], 1)
        return o[0][:, 0], o[1][:, 0], o[0][:, 1:4], o[1][:, 1:4], s_lo, s_hi
    raise ValueError(name)


def _check_out(opn, olo, ohi, clo, chi, out, cls, last):
    if opn in ("ADD", "SUB", "SEL"):
        if out == 1 and not olo.item() > 0: return False
        if out == 0 and not ohi.item() < 0: return False
    if opn == "CMP" and last:
        j = ["LT", "EQ", "GT"].index(cls)
        if not all(clo[0, j].item() > chi[0, i].item() for i in range(3) if i != j): return False
    return True


def certificate(cell, n_seq=2048, L=64, eps_grid=(0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001), seed=0):
    """All-length certificate for each single-pass opcode, by one of two sound arguments:
      E (exact discrete closure): the finite set S of reachable state vectors (from the exact initial state) is closed
        under the cell bit-exactly for every input symbol, and outputs are correct -> correct for all lengths.
      C (contraction boxes): boxes c_k +- eps around the reachable-state centroid of each reference state k satisfy, by
        interval arithmetic, image(B_k, x) within B_{delta(k,x)} and sign-correct outputs for every input symbol x, and the
        first step from the exact initial state lands in the right box -> correct for all lengths (induction).
    Returns per opcode: certified, type, eps, reason."""
    torch.manual_seed(seed)
    res = {}; t0 = time.time()
    for opn in OPCODES:
        R = REF[opn]; ohot = onehot(opn, 1)[0].tolist(); s0 = cell.init_state(1)
        N = n_seq; op = onehot(opn, N); s = cell.init_state(N)
        A = torch.randint(0, 2, (N, L)).float(); B = torch.randint(0, 2, (N, L)).float(); Cc = torch.randint(0, 2, (N,)).float()
        st = [R["init"]] * N; samples = {k: [] for k in R["states"]}
        with torch.no_grad():
            for i in range(L - 1):
                f = torch.full((N,), float(i == 0)); _, _, s = cell.step(op, A[:, i], B[:, i], Cc, f, torch.zeros(N), s)
                for k in range(N):
                    st[k] = ref_step(opn, st[k], int(A[k, i]), int(B[k, i]), int(Cc[k]), int(i == 0), 0)[0]
                    samples[st[k]].append(s[k])
        samples = {k: torch.stack(v) for k, v in samples.items() if v}
        out = dict(certified=False, type=None, eps=None, reason="")
        # E: exact discrete closure
        exact_set = {k: torch.unique(v, dim=0) for k, v in samples.items()}
        if all(len(v) == 1 for v in exact_set.values()):
            pts = {k: v[0] for k, v in exact_set.items()}; okE = True; why = ""
            with torch.no_grad():
                def stepx(sv, a, b, c, f, l):
                    return cell.step(torch.tensor([ohot]), torch.tensor([float(a)]), torch.tensor([float(b)]),
                                     torch.tensor([float(c)]), torch.tensor([float(f)]), torch.tensor([float(l)]), sv[None])
                cases = [(R["init"], s0[0], 1)] + [(k, v, 0) for k, v in pts.items()]
                for k, sv, f in cases:
                    for a in (0, 1):
                        for b in (0, 1):
                            for c in (0, 1):
                                for l in (0, 1):
                                    ns, o_ref, cls = ref_step(opn, k, a, b, c, f, l)
                                    lo, cl, sn = stepx(sv, a, b, c, f, l)
                                    if not _check_out(opn, lo, lo, cl, cl, o_ref, cls, l): okE, why = False, f"E out {k} {a}{b}{c} f{f} l{l}"
                                    if not l and (ns not in pts or not torch.equal(sn[0], pts[ns])): okE, why = False, f"E closure {k}->{ns}"
            if okE:
                res[opn] = dict(certified=True, type="E", eps=0.0, reason="", n_states=len(pts)); continue
            out["reason"] = why
        # C: contraction boxes
        cent = {k: v.mean(0) for k, v in samples.items()}
        spread = {k: float((v - cent[k]).abs().max()) for k, v in samples.items()}
        for eps in eps_grid:
            if any(sp > eps for sp in spread.values()): continue          # boxes must contain the observed reachable set
            boxes = {k: (c - eps, c + eps) for k, c in cent.items()}
            ks = list(boxes); disjoint = all(not bool(((boxes[ks[i]][0] <= boxes[ks[j]][1]) & (boxes[ks[j]][0] <= boxes[ks[i]][1])).all())
                                             for i in range(len(ks)) for j in range(i + 1, len(ks)))
            if not disjoint: out["reason"] = f"boxes overlap at eps {eps}"; continue
            ok = True; why = ""
            cases = [(R["init"], s0, s0, 1)] + [(k, lo[None], hi[None], 0) for k, (lo, hi) in boxes.items()]
            for k, blo, bhi, f in cases:
                for a in (0, 1):
                    for b in (0, 1):
                        for c in (0, 1):
                            for l in (0, 1):
                                ns, o_ref, cls = ref_step(opn, k, a, b, c, f, l)
                                olo, ohi, clo, chi, slo, shi = ibp_step(cell, ohot, a, b, c, f, l, blo, bhi)
                                if not _check_out(opn, olo, ohi, clo, chi, o_ref, cls, l): ok, why = False, f"C out {k} {a}{b}{c} f{f} l{l}"
                                if not l:
                                    if ns not in boxes: ok, why = False, f"C unseen successor {ns}"; continue
                                    tlo, thi = boxes[ns]
                                    if (slo[0] < tlo).any() or (shi[0] > thi).any(): ok, why = False, f"C image {k}->{ns} escapes"
            if ok:
                out = dict(certified=True, type="C", eps=eps, reason="", n_states=len(boxes)); break
            out["reason"] = why
        res[opn] = out
    res["_seconds"] = time.time() - t0
    return res
