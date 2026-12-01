"""Universal-02 §65.6 G: independent numerical check of Universal-01's stated mathematical conclusion, on FRESH random
instances (not Universal-01's endpoints, which are unavailable).

Claim (Universal-01 README): for augmented polynomial feature coefficient matrices F (old) and F' (new), with old
output coefficients Y = W F,
  (a) old outputs can be preserved by a linear readout refit  iff  row(Y) ⊆ row(F');
  (b) reconstruction of the old hidden state requires the stronger row(F) ⊆ row(F').
Also: exact real-arithmetic equivalence is not numerical equivalence; conditioning limits finite precision.

Here features are evaluated on n sample points: Phi = F X (k x n), Phi' = F' X, outputs Y X. Row-space containment
is checked through the residual of the least-squares refit, at float64 and float32.

    python -m sci.u2_theorem   -> runs/u2/theorem.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def resid(A, B):
    """Relative residual of min_W ||W A - B||  (rows of B in row(A)?)."""
    W, *_ = np.linalg.lstsq(A.T, B.T, rcond=None)
    return float(np.linalg.norm(W.T @ A - B) / max(np.linalg.norm(B), 1e-300))


def case(rng, n_basis=20, k=8, k_new=8, out=3, kind="general", cond=None, dtype=np.float64):
    X = rng.standard_normal((n_basis, 400))        # monomial evaluations at 400 points (generic)
    Fo = rng.standard_normal((k, n_basis))
    Wo = rng.standard_normal((out, k))
    Y = Wo @ Fo
    if kind == "contains_F":            # F' spans row(F) plus new directions
        Fn = np.vstack([rng.standard_normal((k, k)) @ Fo, rng.standard_normal((k_new - k if k_new > k else 2, n_basis))])
    elif kind == "contains_Y_only":     # F' spans row(Y) but not row(F)
        Fn = np.vstack([rng.standard_normal((out, out)) @ Y, rng.standard_normal((k_new - out, n_basis))])
    elif kind == "neither":             # generic movement: F' independent of F
        Fn = rng.standard_normal((k_new, n_basis))
    if cond is not None:                # ill-conditioned but exact-in-real-arithmetic containment
        U, S, Vt = np.linalg.svd(Fn, full_matrices=False)
        S = np.geomspace(1, 1 / cond, len(S)); Fn = (U * S) @ Vt
    Po, Pn, Yx = (Fo @ X).astype(dtype), (Fn @ X).astype(dtype), (Y @ X).astype(dtype)
    rk = lambda A: int(np.linalg.matrix_rank(A))
    return dict(kind=kind, cond=cond, dtype=str(np.dtype(dtype)),
                rowY_in_rowFn=rk(np.vstack([Fn, Y])) == rk(Fn), rowF_in_rowFn=rk(np.vstack([Fn, Fo])) == rk(Fn),
                refit_resid=resid(Pn.astype(np.float64), Yx.astype(np.float64)) if dtype == np.float64 else resid(Pn, Yx),
                hidden_resid=resid(Pn.astype(np.float64), Po.astype(np.float64)) if dtype == np.float64 else resid(Pn, Po))


def main():
    rng = np.random.default_rng(6510)
    rows = []
    for kind in ("contains_F", "contains_Y_only", "neither"):
        for _ in range(20):
            rows.append(case(rng, kind=kind, k_new=10))
    # conditioning: containment of row(Y) exact in real arithmetic, rows rescaled to condition number c
    for c in (1e2, 1e6, 1e10, 1e14):
        for dt in (np.float64, np.float32):
            for _ in range(10):
                rows.append(case(rng, kind="contains_Y_only", k_new=10, cond=c, dtype=dt))
    summ = {}
    for r in rows:
        key = f"{r['kind']}|cond={r['cond']}|{r['dtype']}"
        s = summ.setdefault(key, dict(n=0, rowY_in=0, rowF_in=0, max_refit_resid=0.0, min_hidden_resid=1e9))
        s["n"] += 1; s["rowY_in"] += r["rowY_in_rowFn"]; s["rowF_in"] += r["rowF_in_rowFn"]
        s["max_refit_resid"] = max(s["max_refit_resid"], r["refit_resid"])
        s["min_hidden_resid"] = min(s["min_hidden_resid"], r["hidden_resid"])
    # verdicts
    ok_a = all((r["refit_resid"] < 1e-8) == r["rowY_in_rowFn"] for r in rows if r["cond"] is None)
    ok_b = all((r["hidden_resid"] < 1e-8) == r["rowF_in_rowFn"] for r in rows if r["cond"] is None)
    counter = any(r["rowY_in_rowFn"] and not r["rowF_in_rowFn"] and r["refit_resid"] < 1e-8 for r in rows)
    res = dict(summary=summ, claim_a_iff_holds=ok_a, claim_b_iff_holds=ok_b,
               outputs_preserved_without_hidden_reconstruction_exists=counter)
    out = ROOT / "runs/u2/theorem.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
