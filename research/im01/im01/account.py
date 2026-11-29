"""CIE-IM01 complete computational accounting (identical boundaries for all paradigms)."""
from __future__ import annotations

import inspect, io, math, re, time, tokenize

import torch

from . import machine as MA


def _minified_bytes(src):
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING):
            continue
        if tok.type == tokenize.STRING and tok.string.startswith(('"""', "'''")): continue
        out.append(tok.string)
    return len(" ".join(out).encode())


def controller_bytes():
    """Description length of the controller (microcode + tape primitives), minified: the Machine class source without
    comments/docstrings/indentation, tokens joined by single spaces."""
    return _minified_bytes(inspect.getsource(MA.Machine))


def cell_params(cell):
    name = type(cell).__name__
    if name == "ProgrammedCell":
        P = cell.params(); tot = sum(v.numel() for v in P.values()); nz = sum(int((v != 0).sum()) for v in P.values())
        maxabs = max(float(v.abs().max()) for v in P.values())
        assert all(torch.equal(v, v.round()) for v in P.values()), "programmed weights must be integers"
        b = 1 + math.ceil(math.log2(maxabs + 1))       # signed integer width covering every weight
        idx_bits = sum(math.ceil(math.log2(v.numel())) * int((v != 0).sum()) for v in P.values())
        return dict(total=tot, trainable=0, fixed=tot, nonzero=nz, bits_per_weight=b, dense_bits=tot * b,
                    sparse_bits=nz * b + idx_bits, encoded_bits=min(tot * b, nz * b + idx_bits))
    tr = sum(p.numel() for p in cell.parameters() if p.requires_grad)
    nz = sum(int((p != 0).sum()) for p in cell.parameters())
    fixed = 0
    if name == "HybridCell":
        fixed = 0   # the programmed core has no stored parameters: t = a+b+c, relu(t-k), fixed integer combination
    return dict(total=tr + fixed, trainable=tr, fixed=fixed, nonzero=nz, bits_per_weight=32, dense_bits=tr * 32,
                sparse_bits=None, encoded_bits=tr * 32)


def macs_per_eval(cell):
    name = type(cell).__name__
    if name == "ProgrammedCell": return int(cell.W1.numel() + cell.W2.numel() + cell.Wo.numel())
    if name == "TrainedCell": return sum(l.weight.numel() for l in cell.hidden) + cell.out.weight.numel()
    if name == "HybridCell": return cell.r1.weight.numel() + cell.r2.weight.numel() + cell.head.weight.numel() + 6
    raise ValueError(name)


def execution_profile(cell, ops, Ls, bench):
    """Cell evaluations per instance, passes and latency per op and operand length (one instance per row)."""
    prof = {}
    for L in Ls:
        for op in ops:
            A, B, C, M = bench.panel("dev", op, L, 8)
            enc = bench.to_bits_fast if L < 60 else bench.to_bits
            mach = MA.Machine(cell); t0 = time.time()
            mach.op(op, enc(A, L), enc(B, L), torch.tensor(C, dtype=torch.float32), enc(M, L + 1))
            prof[f"{op}|{L}"] = dict(cell_evals_per_instance=mach.cell_evals / 8, passes=mach.passes,
                                     seconds_per_batch8=time.time() - t0)
    return prof
