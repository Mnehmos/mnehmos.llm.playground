"""A10.4 diagnostic D1: does the stall come from too few exposures, too little decoder capacity, or no
access to the concept?  REGISTRATION_A10.md §11.

    NLTK_DATA=... python a10_diag.py <label> <state.pkl> [K] [N]

It reads an arm state and never writes it back. The trunk is frozen and only the decoder trains, on
a fixed set S of K 'define <word>' items (disjoint from the dev G2 words), for N updates of 64 items.
Every 100 updates it measures, on S itself:
  - free-running greedy definitions, scored by the learner-free judge (rank of the true concept among
    all concepts, top1/top10, F1 against the gold definition);
  - teacher-forced NLL.
It also measures the dev G2 MRR (trained concepts outside S), to show interference.
Output: results/a10/diag/<label>_K<K>.json
"""
import json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import gen10                                  # noqa: E402
from onto2 import Onto2                       # noqa: E402
from a9lex import load_lex2                   # noqa: E402
from a10tasks import GenTasks                 # noqa: E402
from a10qual import Qual, f1, nll             # noqa: E402
import run_a9 as R                            # noqa: E402

TRUNK = ("E", "W1", "b1", "W1x", "W2", "b2")
CLIP = 5.0


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fresh = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--fresh-hd=")]
    label, path = args[0], args[1]
    K = int(args[2]) if len(args) > 2 else 128
    N = int(args[3]) if len(args) > 3 else 600
    out = os.path.join(HERE, "results", "a10", "diag"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"{label}_K{K}.json")
    r, cs, _ = pickle.load(open(path, "rb"))
    spec = cs["spec"]
    lx = load_lex2(); lx.rel_sets(False)
    T = GenTasks(lx); Q = Qual(lx, None); J = Q.J
    dev_words = {it["word"] for it in Q.D["G2"]}
    rng = np.random.default_rng(4104)                    # S is the same for every state
    pool = [w for w in T.def_words if lx.words[w] not in dev_words]
    S = [{"prompt": ["define", lx.words[w]], "focus": 1, "resp": list(lx.defs[T.mfs[w]]),
          "target": T.mfs[w], "task": "define"} for w in rng.choice(pool, K, replace=False)]
    if fresh:                                            # A10.4c: replace D by a fresh decoder of width Hd
        for k in [k for k in r.p if k.startswith("G_")]:
            del r.p[k]; r.opt["m"].pop(k, None); r.opt["v"].pop(k, None)
        _, cnt = T.vocab_counts(np.random.default_rng(0), 200000)
        gen10.insert_decoder(r, cnt, Hd=fresh[0], cond=spec["cond"])
    o = Onto2(r, lx, cs["cfg"], 0)
    dec = gen10.Decoder(r, cs["vocab"], spec["cond"])
    for k in r.opt["m"]:                                 # fresh optimizer moments for the decoder: the
        if k in gen10.DEC_KEYS:                          # diagnostic does not inherit the arm's Adam state
            r.opt["m"][k] = np.zeros_like(r.opt["m"][k]); r.opt["v"][k] = np.zeros_like(r.opt["v"][k])
    r.opt["t"] = 0

    def measure(u):
        outs = gen10.respond(o, dec, S)
        rk = np.array([J.rank(x, it["target"]) for it, x in zip(S, outs)])
        dv = gen10.respond(o, dec, Q.D["G2"])
        rd = np.array([J.rank(x, it["target"]) for it, x in zip(Q.D["G2"], dv)])
        m = {"u": u, "S_top1": float((rk == 1).mean()), "S_top10": float((rk <= 10).mean()),
             "S_mrr": float((1 / rk).mean()),
             "S_f1": float(np.mean([f1(x, lx.true_defs[it["target"]]) for it, x in zip(S, outs)])),
             "S_exact": float(np.mean([x == it["resp"] for it, x in zip(S, outs)])),
             "S_nll": float(nll(o, dec, S)), "dev_G2_mrr": float((1 / rd).mean()),
             "samples": [" ".join(it["prompt"]) + " -> " + " ".join(x) for it, x in zip(S[:4], outs[:4])]}
        print(label, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "samples"}), flush=True)
        return m

    hist = [measure(0)]
    t0 = time.time()
    for u in range(1, N + 1):
        g = {}
        idx = rng.integers(K, size=64)
        gen10.gen_objective(o, dec, [S[i] for i in idx], g, 1.0, train_trunk=False)
        for k in TRUNK:
            g.pop(k, None)
        tn = float(np.sqrt(sum(float((v ** 2).sum()) for v in g.values())))
        if tn > CLIP:
            g = {k: v * (CLIP / tn) for k, v in g.items()}
        R.adam(r, g)
        if u % 100 == 0:
            hist.append(measure(u)); hist[-1]["sec"] = time.time() - t0
            # in-progress results stay in .tmp; the committed file is written once, at the end
            dst = fn if u == N else os.path.join(HERE, ".tmp", "a10", "diag", os.path.basename(fn))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            json.dump({"label": label, "hd": dec.Hd, "dec_params": int(sum(r.p[k].size for k in r.p if k.startswith("G_"))), "state": os.path.relpath(path, HERE), "arm": cs["arm"], "t": cs["t"],
                       "cond": spec["cond"], "K": K, "N": N, "hist": hist}, open(dst, "w"), indent=1)


if __name__ == "__main__":
    main()
