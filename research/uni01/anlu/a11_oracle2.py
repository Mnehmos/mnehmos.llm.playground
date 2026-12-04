"""A11.1-amend-2: strong synonym oracle (O-syn) and its causal transfer. REGISTRATION_A11.md.

    python a11_oracle2.py <label> <state.pkl>
Output: results/a11/loc/<label>_osyn.json
"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import gen10, s_sense                          # noqa: E402
from a9lex import load_lex2                    # noqa: E402
from a10tasks import GenTasks                  # noqa: E402
from a10qual import FastJudge                  # noqa: E402
from a11_loc import Ladder, pick               # noqa: E402


def main():
    label, path = sys.argv[1], sys.argv[2]
    r, cs, _ = pickle.load(open(path, "rb"))
    lx = load_lex2(); lx.rel_sets(False); T = GenTasks(lx); J = FastJudge(lx)
    sets = s_sense.build(lx, np.random.default_rng(2026))
    L = Ladder(r, cs, lx)

    def syn(c, word):
        ci = lx.ci[c]
        for v in lx.lemmas[ci]:
            if lx.words[v] != word and T.mfs.get(v) == ci:
                return lx.words[v]
        return None
    rng = np.random.default_rng(1107)
    items = []
    for si, s in enumerate(sets):
        for x in s["test"]:
            g = syn(x["concept"], x["word"])
            others = [c for c in s["senses"] if c != x["concept"] and syn(c, x["word"])]
            if g and others:
                d = others[rng.integers(len(others))]
                items.append((si, x, g, d, syn(d, x["word"])))
    xs = [x for _, x, _, _, _ in items]
    gold = np.array([sets[si]["senses"].index(x["concept"]) for si, x, _, _, _ in items])
    don = np.array([sets[si]["senses"].index(d) for si, _, _, d, _ in items])
    sen = [sets[si]["senses"] for si, *_ in items]
    real = L.generate(L.states(xs, None)["c"]); lex = L.generate(L.states(xs, "lex")["c"])

    def cdef(words):
        tr = L.o.trunk([["define", w] for w in words])
        return gen10.Decoder.condition(tr.h, tr.starts, tr.lens, [1] * len(words))
    og = L.generate(cdef([g for _, _, g, _, _ in items])); od = L.generate(cdef([v for *_, v in items]))
    P = lambda outs: np.array([pick(J, lx, o, s) for o, s in zip(outs, sen)])
    pr, pl, pg, pd = P(real), P(lex), P(og), P(od)
    dids = [lx.ci[d] for _, _, _, d, _ in items]
    s_new = np.array([J.sims(o, [c])[0] for o, c in zip(od, dids)]); s_old = np.array([J.sims(o, [c])[0] for o, c in zip(real, dids)])
    res = {"label": label, "n_subset": len(items),
           "chance": float(np.mean([1 / len(s) for s in sen])),
           "real_pick_gold": float((pr == gold).mean()), "lex_floor_pick_gold": float((pl == gold).mean()),
           "real_pick_donor": float((pr == don).mean()),
           "O-syn_pick_gold": float((pg == gold).mean()), "O-syn_no_content": float((pg < 0).mean()),
           "O-syn_donor_follows": float((pd == don).mean()),
           "O-syn_donor_follows_meaningful": float(((pd == don) & (s_new - s_old >= 0.05)).mean()),
           "samples": [f"{x['word']}: gold={x['concept']} via '{g}' -> {' '.join(a)} | donor={d} via '{v}' -> {' '.join(b)}"
                       for (si, x, g, d, v), a, b in list(zip(items, og, od))[:10]]}
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}), flush=True)
    for s in res["samples"]:
        print("  ", s)
    json.dump(res, open(os.path.join(HERE, "results", "a11", "loc", f"{label}_osyn.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
