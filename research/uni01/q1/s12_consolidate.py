"""S12 consolidation, measurement only (no promotion): how many coefficients of the canonical state
can be reclaimed by truncated-SVD factorization of the two largest matrices (E 2048x48, W1 343x128)
while leaving every incumbent decision unchanged? Dev panels are reported, not used to choose."""
import copy, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io, suite, diagnose                    # noqa: E402
from episodes import Gen, Names, lexicon            # noqa: E402
from develop import q0_panels, decisions            # noqa: E402
from run import eval_panel                          # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "q1_b100"
r = state_io.load(os.path.join(HERE, "..", "state", name)).theta
names = Names(100, lexicon()); panels, _ = suite.build("dev"); devA, devB = q0_panels(names)
inc = diagnose.sents_of(panels["A"]) + diagnose.sents_of(devA) + diagnose.sents_of(devB) + \
      Gen(31337, Names(100, lexicon())).train_sentences(512, ["A", "B"])
_, rp, vp, ip = decisions(r, inc)


def trunc(M, k):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k], k * (M.shape[0] + M.shape[1]), M.size


R = {"state": name, "params": r.n_params(), "rows": []}
for mat, ranks in (("E", [48, 40, 32, 24, 16, 12, 8]), ("W1", [128, 96, 64, 48, 32, 24, 16])):
    for k in ranks:
        c = copy.deepcopy(r); c.p[mat], new, old = trunc(r.p[mat], k)
        _, rc, vc, ic = decisions(c, inc)
        ch = int((rp != rc).sum() + (vp != vc).sum() + (ip != ic).sum())
        row = {"matrix": mat, "rank": k, "coefficients_saved": int(old - new), "incumbent_changes": ch}
        if ch == 0:
            row["dev"] = {p: eval_panel(c, panels[p])[0]["correct"] for p in "CDEFG"}
        R["rows"].append(row); print(row)
json.dump(R, open(os.path.join(HERE, "results", "s12_consolidation.json"), "w"), indent=1)
