"""A11.10a (amend-9): read-only causal dose check of the workspace read.  REGISTRATION_A11.md.

    python a11_wsdose.py <arm> <b>
Scales the WS read by beta in {0, .1, .25, .5, 1} and replaces it by a norm-matched random vector; measures
G2 MRR (400 trained words), R6 (600 contrast items) and the focus-half centroid probe (amend-5 subsample).
Output: results/a11/wsdose/<arm>_b<b>.json
"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import run_a11, s_sense                         # noqa: E402
from a9lex import load_lex2                     # noqa: E402
from a10tasks import GenTasks                   # noqa: E402
from a10qual import FastJudge                   # noqa: E402
from a11_loc import Ladder, probes, pick        # noqa: E402
from a11_inspect import subsample               # noqa: E402

BETAS = (0.0, 0.1, 0.25, 0.5, 1.0)
_ws0 = run_a11.ws_forward
MODE = {"beta": 1.0, "rand": False, "rng": None}


def ws_scaled(p, trh, starts, lens, focus):
    R, cache = _ws0(p, trh, starts, lens, focus)
    if MODE["rand"]:
        Z = MODE["rng"].standard_normal(R.shape)
        R = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12) * np.linalg.norm(R, axis=1, keepdims=True)
    return MODE["beta"] * R, cache


run_a11.ws_forward = ws_scaled


def main():
    arm, b = sys.argv[1], int(sys.argv[2])
    r, cs, _ = pickle.load(open(os.path.join(HERE, ".tmp", "a11", arm, f"b{b}.pkl"), "rb"))
    assert "WS_q" in r.p
    run_a11.WS["p"] = r.p
    lx = load_lex2(); lx.rel_sets(False); T = GenTasks(lx); J = FastJudge(lx); L = Ladder(r, cs, lx)
    rg = np.random.default_rng(1115); g2w = list(rg.choice(sorted(T.def_words), 400, replace=False))
    sets = s_sense.build(lx, np.random.default_rng(2026))
    test = [(si, x) for si, s in enumerate(sets) for x in s["test"]]
    sel = np.random.default_rng(1116).choice(len(test), 600, replace=False); test = [test[i] for i in sorted(sel)]
    yt = np.array([sets[si]["senses"].index(x["concept"]) for si, x in test])
    sub = subsample(lx); smem = [x for s in sub for c in s["senses"] for x in s["mem"][c]]; stest = [x for s in sub for x in s["test"]]
    import gen10

    def evaluate():
        tr = L.o.trunk([["define", lx.words[w]] for w in g2w])
        outs = L.generate(gen10.Decoder.condition(tr.h, tr.starts, tr.lens, [1] * len(g2w)))
        mrr = float(np.mean([1.0 / J.rank(o, T.mfs[w]) for o, w in zip(outs, g2w)]))
        o6 = L.generate(L.states([x for _, x in test], None)["c"])
        pk = np.array([pick(J, lx, o, sets[si]["senses"]) for o, (si, _) in zip(o6, test)])
        pr = probes(sub, L.states(smem, None)["h"], L.states(stest, None)["h"])["centroid"]
        return {"G2_mrr": mrr, "R6": float((pk == yt).mean()), "R6_nocontent": float((pk < 0).mean()), "R3f_probe": pr,
                "sample": " ".join(outs[0])}
    res = {"arm": arm, "b": b, "dose": {}}
    for be in BETAS:
        MODE.update(beta=be, rand=False); res["dose"][str(be)] = evaluate(); print(arm, b, be, res["dose"][str(be)], flush=True)
    MODE.update(beta=1.0, rand=True, rng=np.random.default_rng(1114)); res["random_read"] = evaluate()
    print(arm, b, "random", res["random_read"], flush=True)
    od = os.path.join(HERE, "results", "a11", "wsdose"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, f"{arm}_b{b}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
