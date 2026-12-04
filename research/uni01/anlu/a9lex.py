"""Amendment 9 (revised): the T2 dictionary v2 as the learner's lexicon, with samplers."""
import json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def ctx_types2(D):
    f = os.path.join(HERE, ".tmp", "ctx_types2.json")
    if os.path.exists(f):
        return json.load(open(f))
    from nltk import pos_tag_sents
    import lexicon
    T = D["dictionary"]["types"]
    sents = sorted({" ".join(x["tokens"]) for sp in ("train", "dev") for k in ("contexts", "paraphrases") for x in D[sp][k]})
    tags = pos_tag_sents([s.split() for s in sents])
    out = {s: [T.index(lexicon.ttype(t, g)) for t, g in tg] for s, tg in zip(sents, tags)}
    os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(out, open(f, "w"))
    return out


class Lex2:
    def __init__(self, D, shuffle=False):
        d = D["dictionary"]; Cd = d["concepts"]
        self.types = d["types"]
        self.words = sorted(d["words"]); self.wi = {w: i for i, w in enumerate(self.words)}
        self.wtypes = [d["words"][w]["types"] for w in self.words]
        self.wtier = [d["words"][w]["tier"] for w in self.words]
        self.concepts = sorted(Cd); self.ci = {c: i for i, c in enumerate(self.concepts)}
        self.defs = [Cd[c]["def"] for c in self.concepts]
        self.dtypes = [Cd[c]["types"] for c in self.concepts]
        self.true_defs = list(self.defs); self.true_dtypes = list(self.dtypes)
        self.lemmas = [[self.wi[l] for l in Cd[c]["lemmas"] if l in self.wi] for c in self.concepts]
        self.senses = [[self.ci[c] for c in d["words"][w]["senses"] if c in self.ci] for w in self.words]
        self.cpos = [Cd[c]["pos"] for c in self.concepts]
        self.core_c = [i for i, c in enumerate(self.concepts) if Cd[c]["core"]]
        self.tr, self.dev, self.meta = D["train"], D["dev"], D["meta"]
        self.HD = {self.ci[c] for c in self.meta["heldout_all"]}
        self.HD_dev = [self.ci[c] for c in self.dev["heldout_defs"]]
        self.t1c = {self.ci[c] for c in self.meta["t1_concepts"] if c in self.ci}
        self.t1w = {self.wi[w] for w in self.meta["t1_words"] if w in self.wi}
        self.senses_nh = [[c for c in s if c not in self.HD] for s in self.senses]
        self.defd_train = [i for i in range(len(self.concepts)) if self.lemmas[i] and i not in self.HD]
        self.word_concept_lemma = {(w, c) for c, ls in enumerate(self.lemmas) for w in ls}
        self.lemmas_tok = [[self.words[l] for l in ls[:1]] for ls in self.lemmas]
        self.synset_pairs = {(self.wi[x], self.wi[y]) for x, y, _ in self.tr["synonyms"]} | \
                            {(self.wi[y], self.wi[x]) for x, y, _ in self.tr["synonyms"]}
        self.parents = defaultdict(set)
        for a, b in self.tr["edges"]:
            self.parents[self.ci[a]].add(self.ci[b])
        self.semtr = self.tr["semcor"]
        self.tok_of = defaultdict(list)
        for si, s in enumerate(self.semtr):
            for t in s["targets"]:
                self.tok_of[self.ci[t["concept"]]].append((si, t["pos"]))
        self.ctx_types = ctx_types2(D)
        if shuffle:     # C-shuffle: training definitions permuted among non-held-out concepts of one POS
            rng = np.random.default_rng(31337)
            for pos in sorted(set(self.cpos)):
                ks = [i for i in range(len(self.concepts)) if self.cpos[i] == pos and i not in self.HD]
                perm = rng.permutation(len(ks)); vals = [(self.defs[k], self.dtypes[k]) for k in ks]
                moved = {}
                for k, j in zip(ks, perm):
                    self.defs[k], self.dtypes[k] = vals[j]; moved[ks[j]] = k
                for sp in (self.tr, self.dev):
                    for x in sp["paraphrases"]:
                        c = self.ci[x["concept"]]
                        if c in moved and self.cpos[c] == pos and not x.get("_moved"):
                            x["concept"] = self.concepts[moved[c]]; x["_moved"] = True

    def rel_sets(self, concept_mode):
        """Training facts as concept-index pairs. Without concept conditioning, facts touching a
        held-out concept cannot be represented (its definition is unavailable) and are dropped."""
        out = {}
        for rel, key in (("isa", "edges"), ("ant", "antonyms"), ("part", "parts"), ("attr", "attributes")):
            fs = [(self.ci[a], self.ci[b]) for a, b in self.tr[key]]
            if not concept_mode:
                fs = [(a, b) for a, b in fs if a not in self.HD and b not in self.HD]
            out[rel] = fs
        self.rel_train = out
        return out

    def ctype(self, toks):
        return self.ctx_types[" ".join(toks)]


def load_lex2(shuffle=False):
    D = json.load(open(os.path.join(HERE, "data", "dictionary2.json")))["T2"]
    return Lex2(D, shuffle)
