"""A11.6 property diagnostic and A11.7 dialogue / native-computation diagnostics (REGISTRATION_A11.md §8-9).
Inference only; reads a state, never writes it.

    python a11_diag.py <label> <state.pkl>

A11.6: a ridge map (lambda 1) from a concept's trunk state ('define w', focus) to its genus's state
('define <genus lemma>', focus), fit on trained concepts and scored on held-out-definition (G2u)
concepts by the rank of the true genus among all candidate genera (cosine). The control refits
on shuffled genus assignments.
A11.7a: two-turn dialogue. Turn 1 'define w' (free-running); turn 2 '<turn-1 history> is it a kind of
x ?'; the first generated token is the answer. It is compared with single-turn G5 and with a
history-ablated turn 2 ('is it a kind of x ?').
A11.7b: 'what is a plus b ?' for single digits, free-running; hit = the sum appears as a numeral or number word.
Output: results/a11/diag/<label>.json
"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import gen10                                   # noqa: E402
from onto2 import Onto2                        # noqa: E402
from a9lex import load_lex2                    # noqa: E402
from a10tasks import GenTasks, dev_items       # noqa: E402

NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen".split()


def unit(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def focus_states(o, prompts, focus):
    H = []
    for i in range(0, len(prompts), 256):
        tr = o.trunk(prompts[i:i + 256])
        H.append(tr.h[np.asarray(tr.starts) + np.asarray(focus[i:i + 256])])
    return np.vstack(H)


def bal(first, items):
    ok = np.array([f == it["ans"] for f, it in zip(first, items)]); k = np.array([it["kind"] for it in items])
    neg = (k == "reversed") | (k == "random")
    return {"bal_direct": float((ok[k == "direct"].mean() + ok[neg].mean()) / 2),
            "yes_rate": float(np.mean([f == "yes" for f in first])),
            "wellformed": float(np.mean([f in ("yes", "no") for f in first]))}


def main():
    label, path = sys.argv[1], sys.argv[2]
    r, cs, _ = pickle.load(open(path, "rb"))
    lx = load_lex2(); lx.rel_sets(False); T = GenTasks(lx); D = dev_items(lx)
    o = Onto2(r, lx, cs["cfg"], 0); dec = gen10.Decoder(r, cs["vocab"], cs["spec"]["cond"])
    rng = np.random.default_rng(1106)
    res = {"label": label}

    # ---- A11.6 properties -------------------------------------------------------------------
    def word(c):
        return lx.words[lx.lemmas[c][0]] if lx.lemmas[c] else None
    train = [(lx.words[w], T.mfs[w]) for w in T.def_words if lx.parents.get(T.mfs[w]) and T.mfs[w] not in lx.HD]
    test = [(it["word"], it["target"]) for it in D["G2u"] if lx.parents.get(it["target"])]
    gen_ids = sorted({g for _, c in train + test for g in lx.parents[c] if word(g)})
    Gs = unit(focus_states(o, [["define", word(g)] for g in gen_ids], [1] * len(gen_ids))); gi = {g: i for i, g in enumerate(gen_ids)}
    tr = [(w, c, [gi[g] for g in lx.parents[c] if g in gi]) for w, c in train]; tr = [x for x in tr if x[2]]
    te = [(w, c, [gi[g] for g in lx.parents[c] if g in gi]) for w, c in test]; te = [x for x in te if x[2]]
    Xtr = unit(focus_states(o, [["define", w] for w, _, _ in tr], [1] * len(tr)))
    Xte = unit(focus_states(o, [["define", w] for w, _, _ in te], [1] * len(te)))

    def fit_eval(targets):
        Y = np.stack([Gs[t].mean(0) for t in targets])
        W = np.linalg.solve(Xtr.T @ Xtr + np.eye(Xtr.shape[1]), Xtr.T @ Y)
        S = unit(Xte @ W) @ Gs.T
        rk = np.array([min(int((S[i] > S[i, g]).sum()) + 1 for g in gs) for i, (_, _, gs) in enumerate(te)])
        return {"mrr": float((1 / rk).mean()), "top10": float((rk <= 10).mean()), "n_test": len(te), "n_train": len(tr),
                "n_genera": len(gen_ids)}
    res["A11_6"] = {"real": fit_eval([gs for _, _, gs in tr]),
                    "shuffled_genus": fit_eval([tr[j][2] for j in rng.permutation(len(tr))])}
    # learner-free reference: the unseen word's own state against genera, no map
    S0 = Xte @ Gs.T
    rk0 = np.array([min(int((S0[i] > S0[i, g]).sum()) + 1 for g in gs) for i, (_, _, gs) in enumerate(te)])
    res["A11_6"]["no_map_identity"] = {"mrr": float((1 / rk0).mean()), "top10": float((rk0 <= 10).mean())}
    print(label, "A11.6", res["A11_6"], flush=True)

    # ---- A11.7a two-turn dialogue -------------------------------------------------------------
    G5 = D["G5"]
    single = [x[0] if x else "" for x in gen10.respond(o, dec, G5)]
    t1 = gen10.respond(o, dec, [{"prompt": ["define", it["prompt"][1]], "focus": 1} for it in G5])
    two = [{"prompt": ["define", it["prompt"][1]] + h + ["is", "it", "a", "kind", "of", it["prompt"][5], "?"], "focus": 1} for it, h in zip(G5, t1)]
    abl = [{"prompt": ["is", "it", "a", "kind", "of", it["prompt"][5], "?"], "focus": 1} for it in G5]
    t2 = [x[0] if x else "" for x in gen10.respond(o, dec, two)]
    ta = [x[0] if x else "" for x in gen10.respond(o, dec, abl)]
    res["A11_7a"] = {"single_turn": bal(single, G5), "two_turn": bal(t2, G5), "history_ablated": bal(ta, G5),
                     "n": len(G5), "samples": [" ".join(q["prompt"]) + " -> " + a for q, a in zip(two[:6], t2[:6])]}
    print(label, "A11.7a", {k: v for k, v in res["A11_7a"].items() if k != "samples"}, flush=True)

    # ---- A11.7b native computation ------------------------------------------------------------
    items = [(a, b) for a in range(10) for b in range(10)]
    outs = gen10.respond(o, dec, [{"prompt": ["what", "is", str(a), "plus", str(b), "?"], "focus": 2} for a, b in items])
    hit = [str(a + b) in x or NUM[a + b] in x for (a, b), x in zip(items, outs)]
    anynum = [any(t.isdigit() or t in NUM for t in x) for x in outs]
    res["A11_7b"] = {"hit": float(np.mean(hit)), "any_number": float(np.mean(anynum)),
                     "samples": [f"what is {a} plus {b} ? -> " + " ".join(x) for (a, b), x in zip(items[::17], outs[::17])]}
    print(label, "A11.7b", res["A11_7b"], flush=True)
    od = os.path.join(HERE, "results", "a11", "diag"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, f"{label}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
