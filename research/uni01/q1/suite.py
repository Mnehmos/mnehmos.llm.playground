"""UNI01-Q1 factorial novelty suites (dev and test).

Four novelty factors are varied independently:
  V  vocabulary    function words replaced 1:1 by words the reader never saw
  C  construction  new sentence structures built ONLY from the reader's training vocabulary
  I  identifier    names seen in training vs. names never seen
  X  computation   multipliers 6-9 (never trained as multipliers) and depth-5 composition

Panel  V  C  I  X
  A    k  k  k  k
  B    k  k  n  k
  C    k  n  k  k
  D    k  n  n  k
  E    n  k  n  k
  F    n  n  n  k
  G    k  k  n  n

`dev` and `test` suites use disjoint construction frames and disjoint vocabulary maps.
dev may be inspected item by item and used for developmental selection; test is reported
as aggregates only and is not used for selection.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "q0"))
from lang import P, NOVAL, FRAMES, comp_sentence, steps_phrase, refs_phrase, rep_phrase, finish  # noqa
from episodes import Gen, Names, lexicon, comp_steps, oracle_eval, LIMIT  # noqa

N = lambda n, role="NEW": [(n, role, NOVAL)]

# ---- novel constructions from training vocabulary --------------------------------------
CFRAMES = {
    "test": {
        "def": [lambda r, n, s: P("the operation") + N(n) + P(": it") + steps_phrase(r, s),
                lambda r, n, s: P("define the") + N(n) + P("operation : it") + steps_phrase(r, s)],
        "rev": [lambda r, n, s: P("now change the") + N(n) + P("operation so it") + steps_phrase(r, s),
                lambda r, n, s: P("change") + N(n) + P(": now it") + steps_phrase(r, s)],
        "qry": [lambda r, n, x: P("what is the result of") + N(n, "REF") + P("of") + x,
                lambda r, n, x: N(n, "REF") + P("of") + x + P(": what is it ?")],
        "forget": [lambda r, n, _: P("forget the operation") + N(n, "REF"),
                   lambda r, n, _: P("delete") + N(n, "REF")],
        "comp": [(lambda n: P("the operation") + N(n) + P("applies"), ["then"]),
                 (lambda n: P("define") + N(n) + P(": it is"), ["followed by"])],
    },
    "dev": {
        "def": [lambda r, n, s: N(n) + P(": it") + steps_phrase(r, s),
                lambda r, n, s: P("a") + N(n) + P(": an operation that") + steps_phrase(r, s)],
        "rev": [lambda r, n, s: P("change the operation") + N(n) + P("so it") + steps_phrase(r, s),
                lambda r, n, s: P("now") + N(n) + P("is an operation that") + steps_phrase(r, s)],
        "qry": [lambda r, n, x: P("compute the result of") + N(n, "REF") + P("of") + x,
                lambda r, n, x: P("the result of") + N(n, "REF") + P("(") + x + P(") is what ?")],
        "forget": [lambda r, n, _: P("delete the operation") + N(n, "REF"),
                   lambda r, n, _: P("now forget") + N(n, "REF")],
        "comp": [(lambda n: N(n) + P(": it applies"), ["and then"]),
                 (lambda n: P("the") + N(n) + P("operation is"), ["followed by"])],
    },
}

# Q2 sealed suite (written for UNI01-Q2 before any Q2 measurement; training vocabulary only)
CFRAMES["q2test"] = {
    "def": [lambda r, n, s: P("define the operation") + N(n) + P("so it") + steps_phrase(r, s),
            lambda r, n, s: N(n) + P("operation : it") + steps_phrase(r, s)],
    "rev": [lambda r, n, s: P("now change the operation") + N(n) + P(": it") + steps_phrase(r, s),
            lambda r, n, s: P("change the") + N(n) + P("operation : now it") + steps_phrase(r, s)],
    "qry": [lambda r, n, x: P("what is the result of the operation") + N(n, "REF") + P("of") + x + P("?"),
            lambda r, n, x: P("compute the") + N(n, "REF") + P("operation of") + x],
    "forget": [lambda r, n, _: P("forget the") + N(n, "REF") + P("operation"),
               lambda r, n, _: P("now delete") + N(n, "REF")],
    "comp": [(lambda n: P("define the operation") + N(n) + P(": it applies"), ["followed by"]),
             (lambda n: N(n) + P("operation is"), ["then"])],
}

# ---- novel vocabulary: 1:1 substitution of frame function words ------------------------
VMAP = {
    "test": {"operation": "procedure", "define": "declare", "change": "alter", "compute": "calculate",
             "what": "which", "forget": "discard", "delete": "purge", "applies": "uses",
             "followed": "succeeded", "now": "henceforth", "then": "afterwards", "so": "thus"},
    "dev": {"operation": "routine", "define": "specify", "change": "adjust", "compute": "determine",
            "what": "wat", "forget": "ditch", "delete": "scrap", "applies": "employs",
            "followed": "trailed", "now": "presently", "then": "later", "so": "hence"},
    "q2test": {"operation": "function", "define": "establish", "change": "revise", "compute": "evaluate",
               "what": "whats", "forget": "abandon", "delete": "remove", "applies": "invokes",
               "followed": "pursued", "now": "currently", "then": "next", "so": "therefore"},
}

KINDS = ("simple", "comp", "rev", "abl", "unk")
DESIGN = {  # panel: (vocab_novel, construction_novel, identifier_novel, computation_novel)
    "A": (0, 0, 0, 0), "B": (0, 0, 1, 0), "C": (0, 1, 0, 0), "D": (0, 1, 1, 0),
    "E": (1, 0, 1, 0), "F": (1, 1, 1, 0), "G": (0, 0, 1, 1)}


def affine_hi(rng):
    a, b = int(rng.integers(6, 10)), int(rng.integers(0, 10))
    if b == 0:
        return [("mul", a)]
    s = [("mul", a), ("add", b)]
    return s if rng.random() < 0.7 else s[::-1]


class SuiteGen(Gen):
    def __init__(self, seed, names, suite, novel_c, vmap):
        super().__init__(seed, names)
        self.cf = CFRAMES[suite] if novel_c else None
        self.vmap = vmap

    def frame(self, kind, split, *a):
        if self.cf is None:
            return super().frame(kind, "train", *a)
        fs = self.cf[kind]
        return fs[int(self.rng.integers(len(fs)))](self.rng, *a)

    def s_comp(self, split, name, refs, rep, tail):
        if self.cf is None:
            return super().s_comp("train", name, refs, rep, tail)
        head, joiners = self.cf["comp"][int(self.rng.integers(len(self.cf["comp"])))]
        out = head(name) + refs_phrase(self.rng, refs, joiners)
        if rep:
            out += rep_phrase(self.rng, rep)
        if tail:
            out += P("and then") + steps_phrase(self.rng, tail)
        return finish(out, "DEF")

    def episode(self, kind, split, fam="A"):
        ep = super().episode(kind, split, fam)
        if self.vmap:
            for s, _ in ep:
                s["tokens"] = [self.vmap.get(t, t) if r == 0 else t for t, r in zip(s["tokens"], s["roles"])]
        return ep

    # computation novelty (panel G)
    def _ep_simple6(self, split, fam):
        ep, st = [], {}
        for n in self.names.take(split, 2):
            st[n] = affine_hi(self.rng)
            ep.append((self.s_def(split, n, st[n]), None))
        for n in self.rng.permutation(list(st)):
            self._query(ep, st, split, str(n))
        return ep

    def _ep_comp5(self, split, fam):
        ep, st = [], {}
        prims = self.names.take(split, 2)
        for n in prims:
            st[n] = affine_hi(self.rng) if self.rng.random() < 0.5 else [("add", int(self.rng.integers(1, 10)))]
            ep.append((self.s_def(split, n, st[n]), None))
        chain = []
        for d in range(4):  # call depth 5: g4 -> g3 -> g2 -> g1 -> prim
            g = self.names.take(split)[0]
            refs = [chain[-1] if chain else str(self.rng.choice(prims))]
            if self.rng.random() < 0.5:
                refs.append(str(self.rng.choice(prims)))
            st[g] = comp_steps(refs, None, [])
            ep.append((self.s_comp(split, g, refs, None, []), None))
            chain.append(g)
        self._query(ep, st, split, chain[-1])
        self._query(ep, st, split, chain[1])
        return ep


def build(suite, n_per_kind=40, seed0=0):
    """Return {panel: [episodes]} and the shared Names object."""
    names = Names(100, lexicon())          # identical name pools to Q0 (training names known)
    offset = {"dev": 0, "test": 4000, "q2test": 6000}[suite]
    names.i["train"] = offset              # dev/test known-identifier panels draw disjoint names
    names.i["held"] = {"dev": 14000, "test": 19000, "q2test": 21000}[suite]  # held pool: 24,000 names
    out = {}
    for pi, (p, (v, c, i, x)) in enumerate(DESIGN.items()):
        g = SuiteGen(50_000 + 1000 * (suite == "test") + 2000 * (suite == "q2test") + 10 * pi + seed0, names, suite, c, VMAP[suite] if v else None)
        split = "held" if i else "train"
        kinds = ("simple6", "comp5") if x else KINDS
        n = n_per_kind * len(KINDS) // len(kinds)
        out[p] = [g.episode(k, split) for k in kinds for _ in range(n)]
    return out, names


def training_vocabulary():
    """Every token the canonical reader saw in training (Phase A and B train frames, no names)."""
    names = Names(100, lexicon())
    g = Gen(7, names)
    vocab, name_set = set(), set(names.pools["train"])
    for fam in ("A", "B"):
        for s in g.train_sentences(20000, [fam]):
            vocab.update(t for t in s["tokens"] if t not in name_set)
    return vocab


def audit(suite_panels, vocab):
    """Check every factor is what the design says (mechanical, not by inspection)."""
    rep = {}
    for p, eps in suite_panels.items():
        v, c, i, x = DESIGN[p]
        toks = [(t, r) for ep in eps for s, _ in ep for t, r in zip(s["tokens"], s["roles"])]
        fn = [t for t, r in toks if r == 0 and not t.isdigit()]
        unseen = sorted({t for t in fn if t not in vocab})
        sents = [s for ep in eps for s, _ in ep]
        with_novel = sum(any(r == 0 and t not in vocab and not t.isdigit() for t, r in zip(s["tokens"], s["roles"]))
                         for s in sents) / len(sents)
        rep[p] = {"episodes": len(eps), "sentences": len(sents), "unseen_function_words": unseen,
                  "sentences_with_unseen_word": round(with_novel, 3)}
        if not v:
            assert not unseen, (p, unseen)
    return rep
