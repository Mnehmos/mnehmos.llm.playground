"""S-sense step 4 (part): the A9 learners on the balanced same-POS contrast sets of s_sense.py.
Readouts, all restricted to each word's contrast senses (chance = 1/k):
  defmatch   - A9 readout: sense whose definition encoding is closest to the token state (z space)
  cent_z     - nearest centroid of train token states (z space) per sense: representation probe
  cent_h     - nearest centroid on the raw trunk state h at the target (128-d)
  *_ablate   - the same with every context token zeroed (lexical identity only; must be chance)
Memory = all train examples of the sense (both sources); tests are unseen dev sentences."""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
from a9lex import load_lex2
from onto2 import nrm
import a9qual, s_sense

STATES = {"L_b41": "a9p2/L/b41", "Cshuffle_b11": "a9p2/C-shuffle/b11", "Cfrozen_b41": "a9p2/C-frozen/b41",
          "Cconv_last": None}


def states(en, xs, ablate=False):
    toks = [x["tokens"] for x in xs]; pos = [x["pos"] for x in xs]
    zero = None
    if ablate:
        st = np.concatenate([[0], np.cumsum([len(t) for t in toks])[:-1]])
        zero = [int(st[i] + j) for i, t in enumerate(toks) for j in range(len(t)) if j != pos[i]]
    Z, H = [], []
    for i in range(0, len(xs), 512):
        tr = en.sents(toks[i:i + 512], None if zero is None else [z - int(np.sum([len(t) for t in toks[:i]])) for z in zero
                                                                   if np.sum([len(t) for t in toks[:i]]) <= z < np.sum([len(t) for t in toks[:i + 512]])])
        idx = [tr.starts[j] + p for j, p in enumerate(pos[i:i + 512])]
        Z.append(nrm(en.o.zh(tr, idx))[0]); H.append(nrm(tr.h[idx])[0])
    return np.vstack(Z), np.vstack(H)


def run(name, path, lx, sets):
    r, cs, _ = pickle.load(open(os.path.join(HERE, ".tmp", path + ".pkl"), "rb"))
    en = a9qual.Enc2(r, lx, cs["cfg"])
    test = [x for s in sets for x in s["test"]]
    mem = [(si, c, x) for si, s in enumerate(sets) for c in s["senses"] for x in s["mem"][c]]
    out = {}
    for abl in (False, True):
        Zt, Ht = states(en, test, abl)
        Zm, Hm = states(en, [x for _, _, x in mem], abl)
        cz, ch = {}, {}
        for j, (si, c, _) in enumerate(mem):
            cz.setdefault((si, c), []).append(Zm[j]); ch.setdefault((si, c), []).append(Hm[j])
        hits = {"defmatch": 0, "cent_z": 0, "cent_h": 0}; n = 0; chance = 0.0; i = 0
        for si, s in enumerate(sets):
            ids = [lx.ci[c] for c in s["senses"]]
            Cz = nrm(np.stack([np.mean(cz[(si, c)], 0) for c in s["senses"]]))[0]
            Ch = nrm(np.stack([np.mean(ch[(si, c)], 0) for c in s["senses"]]))[0]
            for x in s["test"]:
                g = x["concept"]
                hits["defmatch"] += s["senses"][int(np.argmax(en.Zd[ids] @ Zt[i]))] == g
                hits["cent_z"] += s["senses"][int(np.argmax(Cz @ Zt[i]))] == g
                hits["cent_h"] += s["senses"][int(np.argmax(Ch @ Ht[i]))] == g
                n += 1; chance += 1 / len(s["senses"]); i += 1
        for k, v in hits.items():
            out[k + ("_ablate" if abl else "")] = v / n
        out["chance"] = chance / n; out["n"] = n
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()})
    return out


def main():
    lx = load_lex2(); lx.rel_sets(False)
    sets = s_sense.build(lx, np.random.default_rng(2026))
    res = {}
    for name, path in STATES.items():
        if path is None:
            import glob, re
            fs = glob.glob(os.path.join(HERE, ".tmp", "a9p2", "C-conv", "b*.pkl"))
            path = "a9p2/C-conv/b%d" % max(int(re.findall(r"b(\d+)", f)[-1]) for f in fs)
            name = "Cconv_" + path.split("/")[-1]
        res[name] = run(name, path, lx, sets)
    json.dump(res, open(os.path.join(HERE, "results", "a10", "s_sense", "learners.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
