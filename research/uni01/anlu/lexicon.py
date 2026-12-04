"""UNI01-ANLU Stage O: the learner's dictionary, built from Princeton WordNet 3.0.

    NLTK_DATA=<dir with corpora/wordnet, taggers/averaged_perceptron_tagger_eng> python lexicon.py

Writes data/dictionary.json (train + dev) and SEALED.json (the test digest only).
The test split is generated deterministically by build(), but this script never writes it and no
evaluation code reads it.

Contents, per tier (T1 300, T2 800, T3 1500 core lemmas by SemCor frequency):
  words     core lemmas plus genus words (single-token lemmas of ancestor concepts) plus a
            closed-class lexicon. Each word carries its functional types: the POS set of its senses,
            or a rule-based closed-class type.
  concepts  synsets: up to 3 most frequent senses of each core lemma, plus hypernym ancestors up to
            2 levels (genus concepts). Each has a definition (tokenized gloss), lemmas, and teacher
            types per definition token (perceptron tagger mapped to the ANLU schema).
  relations synonym pairs (lemmas sharing a concept); is-a edges between concepts; 2-hop
            transitive pairs; sense-tagged contexts (WordNet examples containing the lemma);
            paraphrased definitions (one content word replaced by a core synonym).
Splits are seeded and disjoint by relation instance: train / dev / test.
"""
import hashlib, json, os, re
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TIERS = {"T1": 300, "T2": 800, "T3": 1500}
TYPES = ["NOUN", "VERB", "ADJ", "ADV", "DET", "PRON", "PREP", "CONJ", "NUM", "PART", "AUX", "WH",
         "PUNCT", "OTHER"]
POS2T = {"n": "NOUN", "v": "VERB", "a": "ADJ", "s": "ADJ", "r": "ADV"}
CLOSED = {
    "DET": "the a an this that these those each every some any no another such all both either neither".split(),
    "PRON": "it its they them their he him his she her we us our you your i me my one oneself someone something anyone anything everyone everything nobody nothing itself themselves himself herself there".split(),
    "PREP": "of in on at by for with from to into onto over under about after before between through during without within against among along around across behind beyond below above near toward towards upon than as like".split(),
    "CONJ": "and or but nor so yet because if although though while whereas unless whether".split(),
    "AUX": "is are was were be been being am has have had having do does did can could will would shall should may might must".split(),
    "PART": "not to".split(),
    "WH": "which who whom whose what when where why how that".split(),
    "NUM": "zero one two three four five six seven eight nine ten hundred thousand million first second third".split(),
}
PENN = {"DT": "DET", "PDT": "DET", "PRP": "PRON", "PRP$": "PRON", "EX": "PRON", "IN": "PREP",
        "CC": "CONJ", "CD": "NUM", "TO": "PART", "RP": "PART", "POS": "PART", "MD": "AUX",
        "WDT": "WH", "WP": "WH", "WP$": "WH", "WRB": "WH"}


def tokenize(text):
    return re.findall(r"[a-z]+(?:_[a-z]+)*|[0-9]+|[^\sa-z0-9]", text.lower())


def ttype(tok, tag):
    if not re.match(r"[a-z0-9]", tok):
        return "PUNCT"
    if tok == "not":
        return "PART"
    for p, t in (("NN", "NOUN"), ("VB", "VERB"), ("JJ", "ADJ"), ("RB", "ADV")):
        if tag.startswith(p):
            return t
    return PENN.get(tag, "OTHER")


def wn_digest(wn_dir):
    h = hashlib.sha256()
    for f in sorted(os.listdir(wn_dir)):
        if f.startswith("data.") or f.startswith("index."):
            h.update(open(os.path.join(wn_dir, f), "rb").read())
    return h.hexdigest()


def build(tier="T3", seed=2026):
    from nltk.corpus import wordnet as wn
    import nltk
    cnt = Counter()
    for s in wn.all_synsets():
        for l in s.lemmas():
            n = l.name()
            if n.isalpha() and n.islower() and len(n) > 1:
                cnt[n] += l.count()
    ranked = [w for w, c in cnt.most_common() if c > 0]
    closed = {w: t for t, ws in CLOSED.items() for w in ws}
    ranked = [w for w in ranked if w not in closed]
    out = {}
    for tname, N in TIERS.items():
        core = ranked[:N]
        senses = {}
        for w in core:
            ss = sorted(((l.count(), s.name()) for s in wn.synsets(w) for l in s.lemmas() if l.name() == w),
                        key=lambda x: (-x[0], x[1]))
            senses[w] = [s for c, s in ss[:3] if c > 0]
        concepts = {s for v in senses.values() for s in v}
        genus = set()
        for s in list(concepts):
            for h in wn.synset(s).hypernyms() + wn.synset(s).instance_hypernyms():
                genus.add(h.name())
                for g in h.hypernyms():
                    genus.add(g.name())
        concepts |= genus
        out[tname] = (core, senses, sorted(concepts))
        if tname == tier:
            break
    core, senses, concepts = out[tier]
    C = {}
    defs = [tokenize(wn.synset(c).definition()) for c in concepts]
    tags = nltk.pos_tag_sents(defs)
    for c, d, tg in zip(concepts, defs, tags):
        s = wn.synset(c)
        C[c] = {"def": d, "types": [TYPES.index(ttype(t, g)) for t, g in tg],
                "lemmas": [l.name().lower() for l in s.lemmas() if re.fullmatch(r"[a-z]+(_[a-z]+)*", l.name().lower())],
                "pos": POS2T[s.pos()], "core": any(c in v for v in senses.values()),
                "parents": sorted(h.name() for h in s.hypernyms() + s.instance_hypernyms() if h.name() in concepts)}
    # words: core lemmas + single-token lemmas of genus concepts + closed class
    words = {}
    for w in core:
        words[w] = {"tier": "core", "senses": senses[w]}
    for c, v in C.items():
        for l in v["lemmas"]:
            words.setdefault(l, {"tier": "genus", "senses": []})
            if c not in words[l]["senses"] and not v["core"]:
                words[l]["senses"].append(c)
    for w in words:
        words[w]["types"] = sorted({TYPES.index(C[c]["pos"]) for c in words[w]["senses"]}
                                   | ({TYPES.index(closed[w])} if w in closed else set()))
    for w, t in closed.items():
        words.setdefault(w, {"tier": "closed", "senses": [], "types": [TYPES.index(t)]})
    words = {w: v for w, v in words.items() if v["types"]}

    def split3(items, fr=(0.6, 0.2, 0.2), key=lambda x: x):
        """Per-item hash split: an item's split does not depend on the tier or on other items."""
        out = ([], [], [])
        for it in sorted(items, key=lambda x: json.dumps(key(x), sort_keys=True)):
            u = int(hashlib.sha256((str(seed) + json.dumps(key(it), sort_keys=True)).encode()).hexdigest()[:8], 16) / 16 ** 8
            out[0 if u < fr[0] else 1 if u < fr[0] + fr[1] else 2].append(it)
        return out

    # synonym pairs: two vocabulary lemmas of one concept
    syn = sorted({(min(a, b), max(a, b), c) for c, v in C.items() for a in v["lemmas"] for b in v["lemmas"]
                  if a != b and a in words and b in words})
    # is-a edges and 2-hop pairs
    edges = sorted((c, p) for c, v in C.items() for p in v["parents"])
    e_tr, e_dev, e_te = split3(edges)
    tr = set(e_tr); par = defaultdict(set)
    for a, b in e_tr:
        par[a].add(b)
    hop2 = sorted({(a, c) for a in par for b in par[a] for c in par.get(b, ()) if (a, c) not in set(edges)})
    h_dev, h_te, _ = split3(hop2, (0.5, 0.5, 0.0))
    # sense-tagged contexts: WordNet examples containing a lemma of a polysemous core word
    ctx = []
    for w in core:
        if len(senses[w]) < 2:
            continue
        for c in senses[w]:
            for ex in wn.synset(c).examples():
                toks = tokenize(ex)
                pos = [i for i, t in enumerate(toks) if t == w or wn.morphy(t) == w]
                if pos:
                    ctx.append({"word": w, "concept": c, "tokens": toks, "pos": pos[0]})
    ctx = sorted(ctx, key=lambda x: (x["word"], x["concept"], " ".join(x["tokens"])))
    c_tr, c_dev, c_te = split3(ctx, (0.5, 0.25, 0.25), key=lambda x: [x["concept"], x["tokens"]])
    # paraphrased definitions
    para = []
    for c in sorted(C):
        d = C[c]["def"]
        for i, t in enumerate(d):
            b = wn.morphy(t) or t
            ss = wn.synsets(b)
            if not ss or t in CLOSED["DET"] + CLOSED["PREP"]:
                continue
            alts = [l.name().lower() for l in ss[0].lemmas() if l.name().lower() != b and l.name().lower() in words
                    and words[l.name().lower()]["tier"] != "closed"]
            if alts:
                para.append({"concept": c, "tokens": d[:i] + [alts[0]] + d[i + 1:], "replaced": [t, alts[0]]})
                break
    p_tr, p_dev, p_te = split3(para, key=lambda x: x["concept"])
    s_tr, s_dev, s_te = split3(syn)
    dictionary = {"tier": tier, "types": TYPES, "words": words, "concepts": C}
    splits = {
        "train": {"synonyms": s_tr, "edges": e_tr, "contexts": c_tr, "paraphrases": p_tr},
        "dev": {"synonyms": s_dev, "edges": e_dev, "hop2": h_dev, "contexts": c_dev, "paraphrases": p_dev},
        "test": {"synonyms": s_te, "edges": e_te, "hop2": h_te, "contexts": c_te, "paraphrases": p_te},
    }
    return dictionary, splits


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def main():
    from nltk.data import find
    wn_dir = str(find("corpora/wordnet"))
    allt = {}
    for tier in TIERS:
        d, sp = build(tier)
        allt[tier] = {"dictionary": d, "train": sp["train"], "dev": sp["dev"],
                      "test_digest": digest(sp["test"]),
                      "test_sizes": {k: len(v) for k, v in sp["test"].items()}}
    allt["wordnet_digest"] = wn_digest(wn_dir)
    with open(os.path.join(HERE, "data", "dictionary.json"), "w") as f:
        json.dump(allt, f, separators=(",", ":"))
    sealed = {"wordnet_3.0_data_digest": allt["wordnet_digest"],
              "tiers": {t: {"test_digest": allt[t]["test_digest"], "test_sizes": allt[t]["test_sizes"]} for t in TIERS}}
    json.dump(sealed, open(os.path.join(HERE, "SEALED.json"), "w"), indent=1)
    for t in TIERS:
        d = allt[t]["dictionary"]; tr, dv = allt[t]["train"], allt[t]["dev"]
        print(t, "words", len(d["words"]), "concepts", len(d["concepts"]),
              "| train", {k: len(v) for k, v in tr.items()}, "| dev", {k: len(v) for k, v in dv.items()},
              "| test", allt[t]["test_sizes"])


if __name__ == "__main__":
    main()
