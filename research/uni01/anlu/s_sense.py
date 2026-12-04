"""REGISTRATION_A10.md §5.3 S-sense, steps 1-3 (learner-free; dev sentences only as test).

1. Balanced same-POS contrast sets: words with >= 2 same-POS senses, each with >= MINTR train
   examples and >= 1 dev example; test items balanced per sense (equal count per sense of a word),
   so lexical identity, grammatical type and sense frequency cannot solve them (chance = 1/k).
2. Information sufficiency: learner-free references on unseen sentences -
   kNN / centroid on context-word TF-IDF against a memory of train sentences of the same word,
   and gloss overlap (context vs each sense's gold definition).
3. Memorization separated from discrimination: every test sentence is a dev sentence (never in
   memory); exact-duplicate sentences between memory and test are removed.
Varied: context width, memory per sense, source (WordNet examples / SemCor / both).
"""
import json, math, os, sys
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
from a9lex import load_lex2
from a10tasks import STOP

MINTR = 3


def pool(lx, split):
    out = []
    for s in lx.__dict__[split]["semcor"]:
        for t in s["targets"]:
            out.append({"word": t["word"], "concept": t["concept"], "tokens": s["tokens"], "pos": t["pos"], "src": "semcor"})
    for x in lx.__dict__[split]["contexts"]:
        out.append({"word": x["word"], "concept": x["concept"], "tokens": x["tokens"], "pos": x["pos"], "src": "wordnet"})
    return [x for x in out if lx.ci.get(x["concept"]) is not None and lx.ci[x["concept"]] not in lx.HD]


def ctx(x, W):
    toks = x["tokens"]; p = x["pos"]
    lo, hi = (0, len(toks)) if W is None else (max(0, p - W), min(len(toks), p + W + 1))
    return [t for i, t in enumerate(toks[lo:hi], lo) if i != p and t not in STOP and t.isalpha()]


def build(lx, rng):
    tr, dv = pool(lx, "tr"), pool(lx, "dev")
    trs = {tuple(x["tokens"]) for x in tr}
    dv = [x for x in dv if tuple(x["tokens"]) not in trs]              # step 3: no duplicate sentences
    by = defaultdict(lambda: defaultdict(list)); byd = defaultdict(lambda: defaultdict(list))
    for x in tr:
        by[x["word"]][x["concept"]].append(x)
    for x in dv:
        byd[x["word"]][x["concept"]].append(x)
    sets = []
    for w in byd:
        pos_groups = defaultdict(list)
        for c in byd[w]:
            if len(by[w][c]) >= MINTR:
                pos_groups[lx.cpos[lx.ci[c]]].append(c)
        for pos, cs in pos_groups.items():
            if len(cs) < 2:
                continue
            n = min(len(byd[w][c]) for c in cs)
            test = [x for c in cs for x in rng.permutation(byd[w][c])[:n].tolist()]
            sets.append({"word": w, "pos": pos, "senses": cs, "test": test, "mem": {c: by[w][c] for c in cs}})
    return sets


class Tfidf:
    def __init__(self, docs):
        df = Counter(t for d in docs for t in set(d)); N = len(docs)
        self.idf = {t: math.log((N + 1) / (n + 1)) + 1 for t, n in df.items()}; self.unk = math.log(N + 1) + 1

    def vec(self, toks):
        v = {t: (1 + math.log(n)) * self.idf.get(t, self.unk) for t, n in Counter(toks).items()}
        nv = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / nv for t, x in v.items()}


def cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def evaluate(lx, sets, W, k_mem, src, tf, rng, gloss_only=False):
    hits, n, chance, glh = 0, 0, 0.0, 0
    per_k = Counter(); per_kn = Counter()
    for s in sets:
        mem = {}
        for c in s["senses"]:
            m = [x for x in s["mem"][c] if src == "both" or x["src"] == src]
            m = rng.permutation(m)[:k_mem].tolist() if k_mem else m
            mem[c] = m
        if any(len(m) == 0 for m in mem.values()):
            continue
        cent = {}
        for c, m in mem.items():
            acc = Counter()
            for x in m:
                for t, v in tf.vec(ctx(x, W)).items():
                    acc[t] += v / len(m)
            cent[c] = dict(acc)
        gl = {c: tf.vec([t for t in lx.true_defs[lx.ci[c]] if t not in STOP]) for c in s["senses"]}
        for x in s["test"]:
            v = tf.vec(ctx(x, W))
            sc = np.array([cos(v, cent[c]) for c in s["senses"]])
            g = np.array([cos(v, gl[c]) for c in s["senses"]])
            pred = s["senses"][int(np.argmax(sc + 1e-9 * rng.random(len(sc))))]
            gp = s["senses"][int(np.argmax(g + 1e-9 * rng.random(len(g))))]
            hits += pred == x["concept"]; glh += gp == x["concept"]; n += 1; chance += 1 / len(s["senses"])
            per_k[len(s["senses"])] += pred == x["concept"]; per_kn[len(s["senses"])] += 1
    return {"n": n, "acc_centroid": hits / max(1, n), "acc_gloss": glh / max(1, n), "chance": chance / max(1, n),
            "words": len(sets)}


def main():
    lx = load_lex2()
    rng = np.random.default_rng(2026)
    sets = build(lx, rng)
    allc = [ctx(x, None) for x in pool(lx, "tr")] + [[t for t in d if t not in STOP] for d in lx.true_defs]
    tf = Tfidf(allc)
    out = {"n_words": len(sets), "n_test": sum(len(s["test"]) for s in sets),
           "senses_per_word": Counter(len(s["senses"]) for s in sets), "by_pos": Counter(s["pos"] for s in sets),
           "test_src": Counter(x["src"] for s in sets for x in s["test"]), "grid": []}
    for W in (3, 6, 10, None):
        for k in (1, 3, 10, 0):
            for src in ("both", "semcor", "wordnet"):
                r = evaluate(lx, sets, W, k, src, tf, np.random.default_rng(7))
                r.update({"window": W if W else "sentence", "mem_per_sense": k if k else "all", "source": src})
                out["grid"].append(r)
                print(f"W={str(W):8s} k={str(k):3s} src={src:7s} n={r['n']:4d} centroid={r['acc_centroid']:.3f} gloss={r['acc_gloss']:.3f} chance={r['chance']:.3f}")
    json.dump(out, open(os.path.join(HERE, "results", "a10", "s_sense", "info_sufficiency.json"), "w"), indent=1, default=str)
    print({k: v for k, v in out.items() if k != "grid"})


if __name__ == "__main__":
    main()
