"""UNI01-ANLU Amendment 9 (revised): dictionary v2 on tier T2.

    NLTK_DATA=<dir with corpora/wordnet, corpora/semcor, taggers/...> python lexicon2.py

Builds on lexicon.build("T2"). Relation instances keep their per-item hash split, so every T1 dev
item is still dev and every T1 test item still sealed. Adds:

  semcor        SemCor 3.0 sentences (<= 40 tokens) with every single-token occurrence of a
                dictionary word whose gold synset is one of that word's dictionary senses.
                Split by sentence (0.70 / 0.15 / 0.15). Teacher types per token.
  heldout_defs  HD: 30 % of the concepts that are new in T2 (not in T1) and have an in-vocabulary
                lemma. Their definitions never enter training. Half dev, half test.
  antonyms      concept pairs from WordNet lemma antonymy, extended through adjective similar-to
                clusters, both concepts in the dictionary.
  attributes    (adjective concept, attribute noun concept) pairs.
  parts         (part, whole) concept pairs from part / member / substance meronymy and holonymy.
  inherited     (part, x) where x is-a y (a train edge) and (part, y) is a train part fact, with
                no direct (part, x) fact: never trained, inferred through the hierarchy.
  compositions  two-token WordNet noun compounds "m h" that are not dictionary words, where h is a
                dictionary word and one of h's noun senses is a hypernym-closure ancestor of the
                compound. Never trained. Half dev, half test.
  transfer      counterfactual sense transfer: a SemCor dev/test occurrence of a lemma u tagged
                with concept s, with u replaced by a different dictionary word w that also has
                sense s (w polysemous). The correct reading is s, in a context w never had.

Writes data/dictionary2.json (train + dev) and appends digests to SEALED.json (test never written).
"""
import hashlib, json, os, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lexicon as L

SEED = 2026


def u01(key):
    return int(hashlib.sha256((str(SEED) + json.dumps(key, sort_keys=True)).encode()).hexdigest()[:8], 16) / 16 ** 8


def split(items, fr, key=lambda x: x):
    out = tuple([] for _ in fr)
    for it in sorted(items, key=lambda x: json.dumps(key(x), sort_keys=True)):
        u, acc = u01(key(it)), 0.0
        for i, f in enumerate(fr):
            acc += f
            if u < acc or i == len(fr) - 1:
                out[i].append(it); break
    return out


def build():
    from nltk.corpus import wordnet as wn, semcor
    import nltk
    d1, _ = L.build("T1")
    d, sp = L.build("T2")
    W, C = d["words"], d["concepts"]
    t1c = set(d1["concepts"])
    # ---- held-out definitions -------------------------------------------------------------
    new = sorted(c for c in C if c not in t1c and any(l in W for l in C[c]["lemmas"]))
    hd_rest, hd_dev, hd_te = split(new, (0.70, 0.15, 0.15), key=lambda c: ["hd", c])
    HD = set(hd_dev) | set(hd_te)
    # ---- SemCor -------------------------------------------------------------------------------
    sents = []
    for si, s in enumerate(semcor.tagged_sents(tag="sem")):
        toks, targets = [], []
        for ch in s:
            if hasattr(ch, "label"):          # nltk Tree (a list subclass): check first
                leaves, lab = ch.leaves(), ch.label()
            else:
                leaves, lab = ch, None
            tt = L.tokenize(" ".join(leaves))
            if lab is not None and not isinstance(lab, str) and len(tt) == 1:
                lw, syn = lab.name().lower(), lab.synset().name()
                if lw in W and syn in W[lw]["senses"]:
                    targets.append({"pos": len(toks), "word": lw, "concept": syn})
            toks += tt
        if targets and 4 <= len(toks) <= 40:
            sents.append({"id": si, "tokens": toks, "targets": targets})
    tags = nltk.pos_tag_sents([x["tokens"] for x in sents])
    for x, tg in zip(sents, tags):
        x["types"] = [L.TYPES.index(L.ttype(t, g)) for t, g in tg]
    sc_tr, sc_dev, sc_te = split(sents, (0.70, 0.15, 0.15), key=lambda x: ["semcor", x["id"]])
    # ---- relations ----------------------------------------------------------------------------
    ant = set()          # lemma antonymy, extended through adjective similar-to clusters
    for c in C:
        s0 = wn.synset(c)
        for h in [s0] + (s0.similar_tos() if s0.pos() == "s" else []):
            for l in h.lemmas():
                for a in l.antonyms():
                    A = a.synset()
                    for x in [A] + A.similar_tos():
                        if x.name() in C and x.name() != c:
                            ant.add(tuple(sorted((c, x.name()))))
    ant = sorted(ant)
    parts = set()
    for c in C:
        s0 = wn.synset(c)
        for m in s0.part_meronyms() + s0.member_meronyms() + s0.substance_meronyms():
            if m.name() in C:
                parts.add((m.name(), c))
        for h in s0.part_holonyms() + s0.member_holonyms() + s0.substance_holonyms():
            if h.name() in C:
                parts.add((c, h.name()))
    attrs = sorted({(c, a.name()) for c in C for a in wn.synset(c).attributes() if a.name() in C})
    at_tr, at_dev, at_te = split(attrs, (0.6, 0.2, 0.2), key=lambda x: ["attr", x])
    parts = sorted(parts)
    a_tr, a_dev, a_te = split(ant, (0.6, 0.2, 0.2), key=lambda x: ["ant", x])
    p_tr, p_dev, p_te = split(parts, (0.6, 0.2, 0.2), key=lambda x: ["part", x])
    e_tr = sp["train"]["edges"]
    kids = defaultdict(set)
    for a, b in e_tr:
        kids[b].add(a)
    pset = set(parts)
    inh = sorted({(pt, x) for pt, y in p_tr for x in kids.get(y, ()) if (pt, x) not in pset and x != pt})
    i_dev, i_te = split(inh, (0.5, 0.5), key=lambda x: ["inh", x])
    # ---- compositions ------------------------------------------------------------------------
    comp = []
    seen = set()
    for s in wn.all_synsets("n"):
        anc = {a.name() for p in s.hypernym_paths() for a in p}
        for l in s.lemmas():
            n = l.name().lower()
            if n in W or n in seen or not re.fullmatch(r"[a-z]+_[a-z]+", n):
                continue
            m, h = n.split("_")
            if h not in W or m not in W:
                continue
            heads = [c for c in W[h]["senses"] if c in anc and C[c]["pos"] == "NOUN"]
            if heads:
                seen.add(n)
                comp.append({"phrase": [m, h], "head": heads[0], "compound": s.name()})
    comp = sorted(comp, key=lambda x: x["phrase"])
    co_dev, co_te = split(comp, (0.5, 0.5), key=lambda x: ["comp", x["phrase"]])
    # ---- counterfactual sense transfer -------------------------------------------------------------
    lem = defaultdict(set)        # concept -> polysemous dictionary words having it as a sense
    for w, v in W.items():
        if len(v["senses"]) >= 2:
            for c in v["senses"]:
                lem[c].add(w)

    def transfer(pool):
        out = []
        for x in pool:
            for t in x["targets"]:
                for w in sorted(lem.get(t["concept"], ())):
                    if w != t["word"] and x["tokens"][t["pos"]] not in (w,):
                        tk = list(x["tokens"]); tk[t["pos"]] = w
                        out.append({"id": x["id"], "tokens": tk, "types": x["types"], "pos": t["pos"],
                                    "word": w, "concept": t["concept"], "from": t["word"]})
        return out
    tf_dev, tf_te = transfer(sc_dev), transfer(sc_te)
    # ---- remove held-out definitions from the training material ------------------------------
    tr = dict(sp["train"]); dv = dict(sp["dev"]); te = dict(sp["test"])
    tr["paraphrases"] = [x for x in tr["paraphrases"] if x["concept"] not in HD]
    tr["contexts"] = [x for x in tr["contexts"] if x["concept"] not in HD]
    tr.update({"semcor": sc_tr, "antonyms": a_tr, "parts": p_tr, "attributes": at_tr})
    dv.update({"semcor": sc_dev, "antonyms": a_dev, "parts": p_dev, "attributes": at_dev, "inherited": i_dev,
               "compositions": co_dev, "transfer": tf_dev, "heldout_defs": hd_dev})
    te.update({"semcor": sc_te, "antonyms": a_te, "parts": p_te, "attributes": at_te, "inherited": i_te,
               "compositions": co_te, "transfer": tf_te, "heldout_defs": hd_te})
    meta = {"heldout_all": sorted(HD), "t1_concepts": sorted(t1c), "t1_words": sorted(d1["words"])}
    return d, tr, dv, te, meta


def main():
    d, tr, dv, te, meta = build()
    D = {"T2": {"dictionary": d, "train": tr, "dev": dv, "meta": meta,
                "test_digest": L.digest(te), "test_sizes": {k: len(v) for k, v in te.items()}}}
    with open(os.path.join(HERE, "data", "dictionary2.json"), "w") as f:
        json.dump(D, f, separators=(",", ":"))
    p = os.path.join(HERE, "SEALED.json"); S = json.load(open(p))
    S["dictionary2_T2"] = {"test_digest": D["T2"]["test_digest"], "test_sizes": D["T2"]["test_sizes"],
                           "note": "test split of dictionary v2 (Amendment 9); generated in memory, never written"}
    json.dump(S, open(p, "w"), indent=1)
    print("words", len(d["words"]), "concepts", len(d["concepts"]))
    print("train", {k: len(v) for k, v in tr.items()})
    print("dev", {k: len(v) for k, v in dv.items()})
    print("test", D["T2"]["test_sizes"])
    print("heldout (dev+test)", len(meta["heldout_all"]))


if __name__ == "__main__":
    main()
