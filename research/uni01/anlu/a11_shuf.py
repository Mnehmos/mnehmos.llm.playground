"""A11.3 corrected shuffled-definition protocol (REGISTRATION_A11.md §6).

    python a11_shuf.py

Three separate measures per state:
  1. assigned-association recall: G2 (dev 'define w') judged against the dictionary the arm was TAUGHT
     (shuffled for G-shuf, true for G-L);
  2. correct semantic generalization: G2u against the true dictionary (held-out-definition concepts,
     never shuffled, never trained);
  3. unfamiliar composition: G4 head top-10 against the true heads (from the arm's committed result).
Output: results/a11/shuf.json
"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import gen10                                   # noqa: E402
from onto2 import Onto2                        # noqa: E402
from a9lex import load_lex2                    # noqa: E402
from a10qual import FastJudge, dev_items       # noqa: E402

STATES = {"G-shuf_b20": ("G-shuf", 20, True), "G-L_b40": ("G-L", 40, False), "G-orig_b40": ("G-orig", 40, False)}


def mrr(J, outs, items):
    rk = np.array([J.rank(o, it["target"]) for o, it in zip(outs, items)])
    return {"mrr": float((1 / rk).mean()), "top1": float((rk == 1).mean()), "top10": float((rk <= 10).mean())}


def main():
    lx_true = load_lex2(); lx_true.rel_sets(False)
    D = dev_items(lx_true); Jt = FastJudge(lx_true)
    lx_s = load_lex2(shuffle=True); lx_s.true_defs = list(lx_s.defs)      # judge over the taught (shuffled) dictionary
    Js = FastJudge(lx_s)
    res = {}
    for name, (arm, b, shuf) in STATES.items():
        r, cs, _ = pickle.load(open(os.path.join(HERE, ".tmp", "a10_5", arm, f"b{b}.pkl"), "rb"))
        o = Onto2(r, lx_true, cs["cfg"], 0); dec = gen10.Decoder(r, cs["vocab"], cs["spec"]["cond"])
        g2 = gen10.respond(o, dec, D["G2"]); g2u = gen10.respond(o, dec, D["G2u"])
        committed = json.load(open(os.path.join(HERE, "results", "a10_5", arm, f"b{b}.json")))["gen"]
        res[name] = {"taught_dictionary": "shuffled" if shuf else "true",
                     "M1_recall_taught": mrr(Js if shuf else Jt, g2, D["G2"]),
                     "M1x_G2_vs_true": mrr(Jt, g2, D["G2"]),
                     "M1x_G2_vs_shuffled": mrr(Js, g2, D["G2"]),
                     "M2_G2u_true": mrr(Jt, g2u, D["G2u"]),
                     "M3_G4_head_top10": committed["G4_head_top10"],
                     "samples": [" ".join(it["prompt"]) + " -> " + " ".join(x) + "  ||taught: " + " ".join((lx_s if shuf else lx_true).defs[it["target"]])
                                 for it, x in zip(D["G2"][:6], g2[:6])]}
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "samples"}), flush=True)
    os.makedirs(os.path.join(HERE, "results", "a11"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "a11", "shuf.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
