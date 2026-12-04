"""UNI01-ANLU Amendment 10: generative curriculum (train), dev item builders, and the learner-free judge.
REGISTRATION_A10.md §2-3. Items are dicts: prompt (tokens), focus (index into prompt), resp (tokens,
without </s>), task, plus scoring fields for dev items."""
import math
from collections import Counter, defaultdict
import numpy as np
from gen10 import EOS
import a9qual

MIX = (("define", .25), ("define_ctx", .20), ("synonym", .15), ("kind", .15), ("yesno", .10),
       ("use", .05), ("opposite", .04), ("part", .03), ("attribute", .03))
STOP = set("a an the of or and to in on for with by as at from that which who is are be been being it its "
           "this these those into than then so such not no any some".split())


def lemma(lx, c):
    return lx.words[lx.lemmas[c][0]] if lx.lemmas[c] else None


class GenTasks:
    def __init__(self, lx):
        self.lx = lx
        self.cycle = None                                  # A10.5 define-cycle position (None: i.i.d. sampling)
        self.mfs = a9qual.mfs_table(lx)
        L = lx
        # define: words whose MFS sense has a trained definition
        self.def_words = [w for w in range(len(L.words)) if w in self.mfs and self.mfs[w] not in L.HD]
        # define in context: WordNet examples + SemCor train targets (gold sense not held out)
        self.ctx = [(x["tokens"], x["pos"], x["word"], L.ci[x["concept"]]) for x in L.tr["contexts"]
                    if L.ci[x["concept"]] not in L.HD]
        for s in L.semtr:
            for t in s["targets"]:
                c = L.ci[t["concept"]]
                if c not in L.HD:
                    self.ctx.append((s["tokens"], t["pos"], t["word"], c))
        self.syn = [(x, y) for x, y, c in L.tr["synonyms"]] + [(y, x) for x, y, c in L.tr["synonyms"]]
        self.kind = self.fact_pairs(L.tr["edges"])
        self.part = self.fact_pairs(L.tr["parts"])
        self.attr = self.fact_pairs(L.tr["attributes"], head_mfs=False)
        self.opp = self.fact_pairs(L.tr["antonyms"], head_mfs=False)
        self.opp += [(wb, wa, cb, ca) for wa, wb, ca, cb in self.opp]
        self.anc = defaultdict(set)                      # train ancestors, for negatives
        for a, b in L.tr["edges"]:
            self.anc[L.ci[a]].add(L.ci[b])
        self.use = [(x["word"], L.ci[x["concept"]], x["tokens"]) for x in L.tr["contexts"]
                    if L.ci[x["concept"]] not in L.HD]
        self.bypos = defaultdict(list)
        for c in range(len(L.concepts)):
            if L.lemmas[c] and c not in L.HD:
                self.bypos[L.cpos[c]].append(c)

    def fact_pairs(self, pairs, head_mfs=True):
        """(word of a, word of b) for concept facts; with head_mfs, only when a is its word's MFS
        (so `w` in the prompt unambiguously means a)."""
        L, out = self.lx, []
        for a, b in pairs:
            ca, cb = L.ci[a], L.ci[b]
            if ca in L.HD or cb in L.HD:
                continue
            wa = next((L.words[w] for w in L.lemmas[ca] if not head_mfs or self.mfs.get(w) == ca), None)
            wb = lemma(L, cb)
            if wa and wb and wa != wb:
                out.append((wa, wb, ca, cb))
        return out

    # one item per task ----------------------------------------------------------------------------
    def item(self, task, rng):
        L = self.lx
        if task == "define":
            if self.cycle is not None:                     # A10.5: guaranteed cyclic coverage
                n = len(self.def_words); ep, k = divmod(self.cycle, n)
                w = self.def_words[np.random.default_rng(5005 + ep).permutation(n)[k]]; self.cycle += 1
            else:
                w = self.def_words[rng.integers(len(self.def_words))]
            return {"prompt": ["define", L.words[w]], "focus": 1, "resp": list(L.defs[self.mfs[w]]), "task": task}
        if task == "define_ctx":
            toks, pos, word, c = self.ctx[rng.integers(len(self.ctx))]
            pr = ["define", word, "in", ":"] + list(toks)
            return {"prompt": pr, "focus": 4 + pos, "resp": list(L.defs[c]), "task": task}
        if task == "synonym":
            x, y = self.syn[rng.integers(len(self.syn))]
            return {"prompt": ["another", "word", "for", x], "focus": 3, "resp": [y], "task": task}
        if task == "kind":
            wa, wb, *_ = self.kind[rng.integers(len(self.kind))]
            return {"prompt": ["what", "kind", "of", "thing", "is", wa, "?"], "focus": 5,
                    "resp": [wa, "is", "a", "kind", "of", wb], "task": task}
        if task == "yesno":
            wa, wb, ca, cb = self.kind[rng.integers(len(self.kind))]
            k = rng.integers(4)
            if k < 2:
                x, ans = wb, "yes"
            elif k == 2:                                   # reversed
                wa, x, ans = wb, wa, "no"
            else:                                          # random same-POS concept, not an ancestor
                pool = self.bypos[L.cpos[cb]]
                while True:
                    cx = pool[rng.integers(len(pool))]
                    if cx not in self.anc[ca] and cx != ca:
                        break
                x, ans = lemma(L, cx), "no"
            return {"prompt": ["is", wa, "a", "kind", "of", x, "?"], "focus": 1, "resp": [ans], "task": task}
        if task == "use":
            w, c, toks = self.use[rng.integers(len(self.use))]
            return {"prompt": ["use", w, "meaning", ":"] + list(L.defs[c]), "focus": 1, "resp": list(toks), "task": task}
        if task == "opposite":
            wa, wb, *_ = self.opp[rng.integers(len(self.opp))]
            return {"prompt": ["what", "is", "the", "opposite", "of", wa, "?"], "focus": 5, "resp": [wb], "task": task}
        if task == "part":
            wa, wb, *_ = self.part[rng.integers(len(self.part))]
            return {"prompt": ["what", "is", wa, "part", "of", "?"], "focus": 2, "resp": [wa, "is", "part", "of", wb], "task": task}
        if task == "attribute":
            wa, wb, *_ = self.attr[rng.integers(len(self.attr))]
            # attributes are (noun attribute, adjective value): "what does <value> describe ?"
            return {"prompt": ["what", "does", wb, "describe", "?"], "focus": 2, "resp": [wb, "describes", wa], "task": task}
        raise ValueError(task)

    def batch(self, n, rng):
        names = [t for t, _ in MIX]; w = np.array([x for _, x in MIX]); w = w / w.sum()
        return [self.item(names[i], rng) for i in rng.choice(len(names), n, p=w)]

    def vocab_counts(self, rng, n=20000):
        """Output vocabulary: every response token of every task source (exhaustive), plus </s>;
        counts from a large sample (for the b0 unigram prior)."""
        L = self.lx; V = Counter()
        for c in range(len(L.concepts)):
            if c not in L.HD:
                V.update(L.defs[c])
        for x, y in self.syn:
            V[y] += 1
        for src in (self.kind, self.part, self.attr, self.opp):
            for wa, wb, *_ in src:
                V.update([wa, wb])
        for _, _, toks in self.use:
            V.update(toks)
        V.update(["is", "a", "kind", "of", "part", "describes", "yes", "no"])
        S = Counter()
        for it in self.batch(n, rng):
            S.update(it["resp"]); S[EOS] += 1
        vocab = sorted(set(V) | {EOS})
        return vocab, [S.get(t, 0) for t in vocab]


# ---- the learner-free judge (TF-IDF over content words, fitted on train definitions) -------------
class Judge:
    def __init__(self, lx):
        self.lx = lx
        docs = [[t for t in lx.true_defs[c] if t not in STOP] for c in range(len(lx.concepts)) if c not in lx.HD]
        df = Counter(t for d in docs for t in set(d)); N = len(docs)
        self.idf = {t: math.log((N + 1) / (n + 1)) + 1 for t, n in df.items()}
        self.idf_unk = math.log(N + 1) + 1
        self.vocab = {}
        self.D = self.mat([lx.true_defs[c] for c in range(len(lx.concepts))])

    def vec(self, toks):
        tf = Counter(t for t in toks if t not in STOP)
        return {t: (1 + math.log(n)) * self.idf.get(t, self.idf_unk) for t, n in tf.items()}

    def mat(self, docs):
        vs = [self.vec(d) for d in docs]
        for v in vs:
            for t in v:
                self.vocab.setdefault(t, len(self.vocab))
        return vs

    def sims(self, toks, cands):
        """cosine between toks and each candidate concept's gold definition."""
        v = self.vec(toks); nv = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out = np.zeros(len(cands))
        for i, c in enumerate(cands):
            d = self.D[c]
            if not d:
                continue
            nd = math.sqrt(sum(x * x for x in d.values()))
            out[i] = sum(x * d.get(t, 0.0) for t, x in v.items()) / (nv * nd)
        return out

    def rank(self, toks, target):
        """rank (1 = best) of target among all concepts; ties broken pessimistically."""
        s = self.sims(toks, range(len(self.lx.concepts)))
        return int((s > s[target]).sum() + (s == s[target]).sum())


# ---- dev items ------------------------------------------------------------------------------------
def dev_items(lx, seed=2026):
    rng = np.random.default_rng(seed)
    T = GenTasks(lx); L = lx
    out = {}
    tw = rng.choice(T.def_words, 300, replace=False)
    out["G2"] = [{"prompt": ["define", L.words[w]], "focus": 1, "target": T.mfs[w], "word": L.words[w]} for w in tw]
    # unseen definitions: held-out-definition dev concepts whose lemma word has no trained sense
    g2u = []
    for c in L.HD_dev:
        for w in L.lemmas[c]:
            if not L.senses_nh[w]:
                g2u.append({"prompt": ["define", L.words[w]], "focus": 1, "target": c, "word": L.words[w]}); break
    out["G2u"] = g2u
    # contextual concepts (SemCor dev + WordNet dev contexts)
    g3 = []
    for s in L.dev["semcor"]:
        for t in s["targets"]:
            c = L.ci[t["concept"]]; w = L.wi[t["word"]]
            if c not in L.HD and len(L.senses_nh[w]) >= 2:
                g3.append((s["tokens"], t["pos"], t["word"], c))
    for x in L.dev["contexts"]:
        c = L.ci[x["concept"]]; w = L.wi[x["word"]]
        if c not in L.HD and len(L.senses_nh[w]) >= 2:
            g3.append((x["tokens"], x["pos"], x["word"], c))
    idx = rng.choice(len(g3), min(400, len(g3)), replace=False)
    G3 = []
    for i in sorted(idx):
        toks, pos, word, c = g3[i]; w = L.wi[word]; m = T.mfs[w]
        G3.append({"prompt": ["define", word, "in", ":"] + list(toks), "focus": 4 + pos, "target": c, "word": word,
                   "senses": list(L.senses_nh[w]), "mfs": m, "minor": c != m, "samepos": L.cpos[c] == L.cpos[m],
                   "tokens": list(toks), "pos": pos})
    out["G3"] = G3
    # compositions
    G4 = []
    for x in L.dev["compositions"]:
        m, h = x["phrase"][0], x["phrase"][-1]
        hc = L.ci[x["head"]]
        G4.append({"prompt": ["define"] + list(x["phrase"]), "focus": len(x["phrase"]), "target": hc,
                   "head_word": h, "mod": m, "phrase": list(x["phrase"])})
    out["G4"] = G4
    # inference in language
    def word_of(c, mfs_only=True):
        for w in L.lemmas[c]:
            if not mfs_only or T.mfs.get(w) == c:
                return L.words[w]
        return None
    G5 = []
    for kind, pairs in (("direct", L.dev["edges"]), ("hop2", L.dev["hop2"])):
        for a, b in pairs:
            ca, cb = L.ci[a], L.ci[b]
            wa, wb = word_of(ca), word_of(cb, False)
            if wa and wb and wa != wb:
                G5.append({"prompt": ["is", wa, "a", "kind", "of", wb, "?"], "focus": 1, "ans": "yes", "kind": kind})
                if kind == "direct":
                    G5.append({"prompt": ["is", wb, "a", "kind", "of", wa, "?"], "focus": 1, "ans": "no", "kind": "reversed"})
                    pool = T.bypos[L.cpos[cb]]
                    cx = pool[rng.integers(len(pool))]
                    wx = lemma(L, cx)
                    if cx != cb and wx not in (wa, wb):
                        G5.append({"prompt": ["is", wa, "a", "kind", "of", wx, "?"], "focus": 1, "ans": "no", "kind": "random"})
    out["G5"] = G5
    K = []
    for a, b in L.dev["edges"]:
        ca, cb = L.ci[a], L.ci[b]; wa = word_of(ca)
        if wa and L.lemmas[cb]:
            K.append({"prompt": ["what", "kind", "of", "thing", "is", wa, "?"], "focus": 5,
                      "parents": [L.words[w] for w in L.lemmas[cb]]})
    out["kind"] = K
    S = []
    for x, y, c in L.dev["synonyms"]:
        cc = L.ci[c]
        S.append({"prompt": ["another", "word", "for", x], "focus": 3, "ok": [L.words[w] for w in L.lemmas[cc] if L.words[w] != x]})
    out["synonym"] = S
    # G6 probes: 12 on train facts/words, 12 on dev
    P = []
    for it in [T.item(t, np.random.default_rng(100 + i)) for i, t in enumerate(
            ["define", "define", "define", "synonym", "kind", "kind", "yesno", "yesno", "opposite", "part", "define_ctx", "use"])]:
        P.append({"prompt": it["prompt"], "focus": it["focus"], "split": "train", "task": it["task"], "gold": it["resp"]})
    for src, k in (("G2", 2), ("G2u", 2), ("G3", 2), ("G4", 2), ("G5", 2), ("kind", 1), ("synonym", 1)):
        for it in out[src][:k]:
            P.append({"prompt": it["prompt"], "focus": it["focus"], "split": "dev", "task": src})
    out["G6"] = P
    return out
