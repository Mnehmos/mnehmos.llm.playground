"""Episode and training-sentence generation with an independent oracle (scoring only)."""
import numpy as np
from lang import FRAMES, comp_sentence, finish, num, name_pool, tokenize

ABSTAIN = "ABSTAIN"
LIMIT = 2 ** 62


class Names:
    """Globally unique names per split; train and evaluation pools are disjoint."""
    def __init__(self, seed, lexicon):
        rng = np.random.default_rng(seed)
        pool = name_pool(rng, 40000, lexicon)
        self.pools = {"train": pool[:8000], "dev": pool[8000:12000], "held": pool[12000:36000],
                      "filler": pool[36000:]}  # fillers: Amendment-1 curriculum only
        self.i = {k: 0 for k in self.pools}

    def take(self, split, k=1):
        split = "held" if split == "held2" else split
        p = self.pools[split]
        if self.i[split] + k > len(p):
            self.i[split] = 0  # training pool cycles; evaluation pools are large enough
        out = p[self.i[split]:self.i[split] + k]
        self.i[split] += k
        return out


def oracle_eval(store, name, x, depth=0):
    if name not in store or depth > 64:
        raise KeyError(name)
    for op, v in store[name]:
        if op == "call":
            x = oracle_eval(store, v, x, depth + 1)
        else:
            x = x * v if op == "mul" else x + v if op == "add" else x - v
    return x


def affine_steps(rng, fam):
    a, b = int(rng.integers(1, 6)), int(rng.integers(1 if fam == "B" else 0, 10))
    op2 = "sub" if fam == "B" else "add"
    if a == 1:
        return [(op2, max(b, 1))]
    if b == 0:
        return [("mul", a)]
    s = [("mul", a), (op2, b)]
    return s if rng.random() < 0.7 else s[::-1]


def comp_steps(refs, rep, tail):
    return [("call", r) for r in refs] * (rep or 1) + list(tail)


class Gen:
    def __init__(self, seed, names, noise=0.0):
        self.rng = np.random.default_rng(seed)
        self.names = names
        self.noise = noise  # Amendment 1, arm I1/I3: probability of filler insertion

    @staticmethod
    def tsplit(split):
        return "train" if split in ("train", "dev") else split

    def frame(self, kind, split, *a):
        fs = FRAMES[(kind, self.tsplit(split))]
        return fs[int(self.rng.integers(len(fs)))](self.rng, *a)

    def arg(self, x):
        return num(self.rng, x, "ARG")

    def x(self):
        return int(self.rng.integers(0, 1000)) if self.rng.random() < 0.8 else int(self.rng.integers(0, 11))

    # sentence constructors return (sentence, store-mutation)
    def s_def(self, split, name, steps):
        return finish(self.frame("def", split, name, steps), "DEF")

    def s_rev(self, split, name, steps):
        return finish(self.frame("rev", split, name, steps), "REV")

    def s_qry(self, split, name, x):
        return finish(self.frame("qry", split, name, self.arg(x)), "QRY")

    def s_forget(self, split, name):
        return finish(self.frame("forget", split, name, None), "FORGET")

    def s_comp(self, split, name, refs, rep, tail):
        return finish(comp_sentence(self.rng, self.tsplit(split), name, refs, rep, tail), "DEF")

    def comp_args(self, refs_avail, fam):
        k = 1 if self.rng.random() < 0.5 else 2
        refs = list(self.rng.choice(refs_avail, size=k, replace=len(refs_avail) < k))
        rep = int(self.rng.integers(2, 4)) if (k == 1 or self.rng.random() < 0.3) else None
        tail = affine_steps(self.rng, fam)[:1] if self.rng.random() < 0.3 else []
        return [str(r) for r in refs], rep, tail

    # ---- episodes: list of (sentence, expected or None) ------------------------------
    def _query(self, ep, store, split, name, x=None):
        x = self.x() if x is None else x
        try:
            v = oracle_eval(store, name, x)
        except KeyError:
            v = ABSTAIN
        if v != ABSTAIN and abs(v) >= LIMIT:
            raise OverflowError
        ep.append((self.s_qry(split, name, x), v))

    def episode(self, kind, split, fam="A"):
        while True:
            try:
                ep = getattr(self, "_ep_" + kind)(split, fam)
                break
            except OverflowError:
                continue
        # annotate each sentence with which tokens name a procedure in K *before* it
        known = set()
        for s, _ in ep:
            s["known"] = [int(t in known) for t in s["tokens"]]
            nm = [t for t, r in zip(s["tokens"], s["roles"]) if r == 1]   # NEW
            rf = [t for t, r in zip(s["tokens"], s["roles"]) if r == 2]   # REF
            if s["intent"] in (0, 1): known.update(nm)
            if s["intent"] == 3: known.difference_update(rf)
        return ep

    def add_fillers(self, s):
        k = int(self.rng.integers(1, 3))
        for _ in range(k):
            pos = int(self.rng.integers(0, len(s["tokens"]) + 1))
            w = str(self.rng.choice(self.names.pools["filler"]))
            for key, val in (("tokens", w), ("roles", 0), ("values", -1), ("known", 0)):
                s[key].insert(pos, val)
        return s

    def _ep_simple(self, split, fam):
        ep, st = [], {}
        for n in self.names.take(split, 2):
            st[n] = affine_steps(self.rng, fam)
            ep.append((self.s_def(split, n, st[n]), None))
        for n in self.rng.permutation(list(st)):
            self._query(ep, st, split, str(n))
        return ep

    def _ep_comp(self, split, fam):
        ep, st = [], {}
        prims = self.names.take(split, 2)
        for n in prims:
            st[n] = affine_steps(self.rng, fam)
            ep.append((self.s_def(split, n, st[n]), None))
        depth = int(self.rng.integers(2, 5))
        avail, chain = list(prims), []
        for d in range(depth - 1):
            g = self.names.take(split)[0]
            if chain:  # must call the previous composition so call depth grows
                refs, rep, tail = self.comp_args(avail, fam)
                refs[0] = chain[-1]
            else:
                refs, rep, tail = self.comp_args(prims, fam)
            st[g] = comp_steps(refs, rep, tail)
            ep.append((self.s_comp(split, g, refs, rep, tail), None))
            chain.append(g); avail.append(g)
        self._query(ep, st, split, chain[-1])
        self._query(ep, st, split, str(self.rng.choice(chain[:-1] + prims)))
        return ep

    def _ep_rev(self, split, fam):
        ep, st = [], {}
        dax, wug = self.names.take(split, 2)
        st[dax] = affine_steps(self.rng, fam)
        ep.append((self.s_def(split, dax, st[dax]), None))
        rep = int(self.rng.integers(2, 4))
        st[wug] = comp_steps([dax], rep, [])
        ep.append((self.s_comp(split, wug, [dax], rep, []), None))
        x = self.x()
        self._query(ep, st, split, wug, x)
        new = affine_steps(self.rng, fam)
        while new == st[dax]:
            new = affine_steps(self.rng, fam)
        st[dax] = new
        ep.append((self.s_rev(split, dax, new), None))
        self._query(ep, st, split, wug, x)          # same argument: answer must change
        self._query(ep, st, split, dax)
        return ep

    def _ep_abl(self, split, fam):
        ep, st = [], {}
        dax, blick, wug = self.names.take(split, 3)
        for n in (dax, blick):
            st[n] = affine_steps(self.rng, fam)
            ep.append((self.s_def(split, n, st[n]), None))
        rep = int(self.rng.integers(2, 4))
        st[wug] = comp_steps([dax], rep, [])
        ep.append((self.s_comp(split, wug, [dax], rep, []), None))
        xw, xb = self.x(), self.x()
        self._query(ep, st, split, wug, xw)
        self._query(ep, st, split, blick, xb)
        del st[dax]
        ep.append((self.s_forget(split, dax), None))
        self._query(ep, st, split, wug, xw)        # dependent: must abstain
        self._query(ep, st, split, blick, xb)      # independent: unchanged
        self._query(ep, st, split, dax)            # removed: must abstain
        return ep

    def _ep_unk(self, split, fam):
        ep, st = [], {}
        f, ghost = self.names.take(split, 2)
        st[f] = affine_steps(self.rng, fam)
        ep.append((self.s_def(split, f, st[f]), None))
        self._query(ep, st, split, ghost)
        self._query(ep, st, split, f)
        return ep

    # ---- training stream ---------------------------------------------------------------
    def train_sentences(self, n, fam_mix):
        """fam_mix: list of families to draw affine content from."""
        out = []
        while len(out) < n:
            kind = self.rng.choice(["simple", "comp", "rev", "abl", "unk"], p=[.3, .3, .2, .1, .1])
            fam = str(self.rng.choice(fam_mix))
            for s, _ in self.episode(str(kind), "train", fam):
                out.append(self.add_fillers(s) if self.noise and self.rng.random() < self.noise else s)
        return out[:n]


def lexicon():
    """Every non-name token any frame can emit (names must avoid these)."""
    g = Gen(0, None)

    class Fixed:
        def take(self, split, k=1):
            return ["zzq"] * k if k > 1 else ["zzq"]
    g.names = Fixed()
    words = set()
    for _ in range(3000):
        for split in ("train", "held"):  # Run-1 lexicon; H2 collisions checked in amend1.py
            for kind in ("simple", "comp", "rev", "abl", "unk"):
                for fam in ("A", "B"):
                    try:
                        ep = getattr(g, "_ep_" + kind)(split, fam)
                    except (OverflowError, ValueError):
                        continue
                    for s, _ in ep:
                        words.update(s["tokens"])
        if len(words) > 120 and _ > 300:
            break
    return words - {"zzq"}
