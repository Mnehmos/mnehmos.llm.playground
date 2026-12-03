"""Persist and restore the canonical UNI01 state S = (theta, K, G, Omega, M).

Layout of a checkpoint directory:
  arrays.npz   theta (p:*), Adam moments (m:*, v:*), float64, bitwise
  state.json   Adam step, reader RNG state, counters, encoder flags, K, G, M
Restoring reproduces State.digest() exactly; load() verifies it against the stored digest.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "q0"))
from model import Reader          # noqa: E402
from system import State          # noqa: E402


def save(state, path, note=""):
    os.makedirs(path, exist_ok=True)
    r = state.theta
    arr = {f"p:{k}": v for k, v in r.p.items()}
    arr.update({f"m:{k}": v for k, v in r.opt["m"].items()})
    arr.update({f"v:{k}": v for k, v in r.opt["v"].items()})
    np.savez(os.path.join(path, "arrays.npz"), **arr)
    meta = {"note": note, "digest": state.digest(), "adam_t": r.opt["t"],
            "rng": r.rng.bit_generator.state, "updates": r.updates, "tokens_seen": r.tokens_seen,
            "encoder": r.encoder, "kbit": r.kbit, "typed": getattr(r, "typed", False),
            "K": state.K, "deps": {k: sorted(v) for k, v in state.deps.items()},
            "memo": [[k[0], k[1], v] for k, v in state.memo.items()], "M": state.M}
    with open(os.path.join(path, "state.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return meta["digest"]


def load(path, verify=True):
    meta = json.load(open(os.path.join(path, "state.json")))
    r = Reader(0, encoder=meta["encoder"], kbit=meta["kbit"])
    a = np.load(os.path.join(path, "arrays.npz"))
    for k in a.files:
        kind, name = k.split(":", 1)
        {"p": r.p, "m": r.opt["m"], "v": r.opt["v"]}[kind][name] = a[k].copy()
    r.opt["t"] = meta["adam_t"]
    r.rng.bit_generator.state = meta["rng"]
    r.updates, r.tokens_seen = meta["updates"], meta["tokens_seen"]
    r.typed = meta.get("typed", False)
    s = State(r)
    s.K = {k: [tuple(x) for x in v] for k, v in meta["K"].items()}
    s.deps = {k: set(v) for k, v in meta["deps"].items()}
    s.memo = {(n, x): y for n, x, y in meta["memo"]}
    s.M = meta["M"]
    if verify and s.digest() != meta["digest"]:
        raise ValueError(f"digest mismatch restoring {path}")
    return s
