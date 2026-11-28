"""Executable checks of the mathematical propositions in the CIE pre-preprint series (P02, P04, P07, P08, P10, P12).

Each check states the proposition as written, verifies it under its stated hypotheses, and where a hypothesis is
missing or ambiguous constructs a minimal counterexample. Pure NumPy, deterministic. Run:
    python research/cie_audit/math_checks.py      # -> research/cie_audit/math_checks.json
"""
import itertools, json
from pathlib import Path
import numpy as np

R = {}

# ---------------------------------------------------------------- P04 §1: sufficiency over Z_12 vs over the reals
# Claim: Mx (x in Z_12^3) is sufficient for c.x iff ker(M) subset ker(c) over Z_12; "real rank is not sufficient".
M = np.diag([1, 2, 3])
X = np.array(list(itertools.product(range(12), repeat=3)))
ker = [tuple(x) for x in X if not ((M @ x) % 12).any()]
# a consumer c with ker(M) not in ker(c): c = (0,1,0) -> x2 in {0,6} distinguishes kernel elements
c = np.array([0, 1, 0])
mod_rep = {}
collide_mod = False
for x in X:
    k = tuple((M @ x) % 12); v = int(c @ x % 12)
    if k in mod_rep and mod_rep[k] != v: collide_mod = True
    mod_rep.setdefault(k, v)
real_rep = {}
collide_real = False
for x in X:
    k = tuple(M @ x); v = int(c @ x % 12)                     # unreduced real-valued linear representation
    if k in real_rep and real_rep[k] != v: collide_real = True
    real_rep.setdefault(k, v)
R["P04_Z12"] = dict(kernel_size_mod12=len(ker), statement_holds_for_mod12_codomain=collide_mod,
                    unreduced_real_codomain_is_injective_hence_sufficient=not collide_real,
                    correction="Sufficiency depends on the representation's codomain: a periodic/phase code "
                               "(reduction mod 12) inherits zero divisors; an unreduced real linear code of integer "
                               "exponents with real rank 3 is injective. State the codomain.")

# ---------------------------------------------------------------- P04 §1 / C06: single-row countermodel construction
# Claim: if D v = e_i (mod 2) then b' = b + 6v changes row i only (mod 12).
rng = np.random.default_rng(0)
ok_rows, tried = 0, 0
for trial in range(200):
    D = rng.integers(0, 12, size=(10, 6))
    b = rng.integers(0, 12, size=6)
    for i in range(10):
        # search v in {0,1}^6 with D v = e_i mod 2
        for v in itertools.product((0, 1), repeat=6):
            v = np.array(v)
            if np.array_equal((D @ v) % 2, np.eye(10, dtype=int)[i]):
                tried += 1
                d = (D @ ((b + 6 * v) % 12) - D @ b) % 12
                ok_rows += int(d[i] == 6 and (np.delete(d, i) == 0).all())
                break
R["P04_C06_construction"] = dict(solvable_cases=tried, verified=ok_rows, holds=tried == ok_rows,
                                 note="Valid whenever e_i is in the GF(2) column space of D; the count 391 is not re-verified here.")

# ---------------------------------------------------------------- P07 §2: Kronecker rank of the centred logit chart
rk = []
for n_active in (13, 5, 0):
    A = rng.normal(size=(400, 13)); A[:, n_active:] = 0
    P = np.eye(13) - np.ones((13, 13)) / 13
    J = np.kron(P.T, A)                                         # vec(A W P) = (P^T kron A) vec(W)
    rk.append(int(np.linalg.matrix_rank(J)))
R["P07_kron_rank"] = dict(ranks_for_13_5_0_active=rk, expected=[156, 60, 0], holds=rk == [156, 60, 0],
                          caveat="Rank of the outgoing-coefficient chart with incoming weights and activations fixed; "
                                 "not a whole-network or reachable-set statement.")

# ---------------------------------------------------------------- P08 §2: decision-margin preservation
viol = 0
for t in range(20000):
    l = rng.normal(size=13); w = l.argmax(); m = l[w] - np.max(np.delete(l, w))
    e = rng.uniform(-1, 1, 13); e *= (0.499 * m) / np.abs(e).max()
    viol += int((l + e).argmax() != w)
tight = np.array([1.0, 0.0]); tight_e = np.array([-0.5, 0.5])          # m = 1, ||e||_inf = 0.5 -> exact tie
R["P08_margin"] = dict(violations_when_m_gt_2e=viol, holds=viol == 0,
                       tight_at_equality=bool((tight + tight_e)[0] == (tight + tight_e)[1]))

# ---------------------------------------------------------------- P08 §1: recursive error bound needs an invariance hypothesis
# T is 1-Lipschitz on the verified domain [0,1] but expands outside it. The implementation error eps pushes the
# trajectory out of the domain and the stated bound e_t <= L^t e_0 + eps * sum L^k (= t*eps) fails.
def T(z): return z if z <= 1.0 else 1.0 + 10.0 * (z - 1.0)
eps, z_ref, z_imp, errs = 1e-3, 1.0, 1.0, []
for t in range(1, 9):
    z_ref = T(z_ref); z_imp = T(z_imp) + eps; errs.append(abs(z_imp - z_ref))
bound = [t * eps for t in range(1, 9)]
R["P08_lipschitz_needs_invariance"] = dict(errors=[round(x, 6) for x in errs], stated_bound=bound,
                                           bound_violated=any(e > b + 1e-15 for e, b in zip(errs, bound)),
                                           correction="Add: the implemented trajectory remains in the domain on which "
                                                      "L_a and eps_a are certified (or use a global L).")

# ---------------------------------------------------------------- P10 §1: break-even count
for C, D_ in ((10.0, 3.0), (9.0, 3.0), (1000.0, 0.7)):
    n = int(np.floor(C / D_)) + 1
    assert n * D_ > C and (n - 1) * D_ <= C
R["P10_break_even"] = dict(holds=True, caveat="Valid for deterministic per-call saving; with random savings use a "
                           "registered probability or expectation; compare against the best alternative policy, not no-op.")

# ---------------------------------------------------------------- P12 §2: two-generation comparison under stochastic improvers
# (a) identical stochastic improvers M0 == M1: one paired comparison "shows" improvement ~50% of the time.
wins = 0; n_rep = 20000
for r in range(n_rep):
    j1 = rng.normal(0, 1); j0 = rng.normal(0, 1)               # same distribution: no real improvement
    wins += j1 > j0
# (b) winner's curse: select D1 as best of k=8 zero-effect candidates on the challenge set, re-score on the same set.
k, sel_same, sel_fresh = 8, [], []
for r in range(5000):
    true = np.zeros(k); dev = true + rng.normal(0, 1, k); best = dev.argmax()
    sel_same.append(dev[best]); sel_fresh.append(true[best] + rng.normal(0, 1))
R["P12_attribution"] = dict(
    single_pair_false_improvement_rate=round(wins / n_rep, 3),
    winners_curse_mean_gain_same_set=round(float(np.mean(sel_same)), 3),
    winners_curse_mean_gain_fresh_set=round(float(np.mean(sel_fresh)), 3),
    correction="J must be compared as distributions over each improver's internal randomness, with fresh, "
               "never-selected-on challenge families per generation and a registered replicate count.")

out = Path(__file__).with_name("math_checks.json")
out.write_text(json.dumps(R, indent=1))
for k_, v in R.items():
    print(k_, {a: b for a, b in v.items() if a not in ("correction", "caveat", "note")})
