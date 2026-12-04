"""UNI01-ANLU Stage O runner: one supervised boundary (25 updates) per invocation.

    NLTK_DATA=... python run_o.py <t> [--branch canonical|shuffle|frozen]

t = 0 inserts the heads into q1_b100 and measures (no training). Each t ≥ 1 trains 25 updates under
the curriculum state left by boundary t-1, measures, and applies the registered advancement rules.
The rules' decision is written to the results file, and I inspect it before running t+1.
State is kept in .tmp/<branch>/; results go to results/<branch>/b<t>.json.
"""
import json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import state_io                                           # noqa: E402
import onto                                               # noqa: E402
from onto import Onto, Lex, nrm                           # noqa: E402

UPD, PARENT, TIER = 25, "q1_b100", "T1"
GATES = {1: ("G1a", "G1b", "G1c"), 2: ("G2a", "G2b"), 3: ("G3a_dom", "G3b"), 4: ("G4a", "G4b"), 5: ("G5", "G3a_minor")}  # Amendment 7
CRIT = {"G1a": .90, "G1b": .95, "G1c": .90, "G2a": .80, "G2b": .60, "G3a": .60, "G3b": .80,
        "G4a": .90, "G4b": .80, "G5": .65, "G3a_dom": .60, "G3a_minor": .60}
MFS = 0.393
REL = {3: ("syn", "eq"), 4: ("isa",), 5: ("sense",)}
PARENT_KEYS = ["E", "W1", "Wi", "Wr", "Wt", "Wv", "Wve", "b1", "bi", "br", "bt", "bv"]   # sorted, as in Flat


def load_proj():
    """Amendment 5: C5's block-local bases at q1_b100 (q2/.c5_tmp/blocks.pkl), keyed by tensor."""
    B = pickle.load(open(os.path.join(HERE, "..", "q2", ".c5_tmp", "blocks.pkl"), "rb"))
    return {k: Q for k, (i, n, Q) in zip(PARENT_KEYS, B) if Q is not None}


PROJ = None


def ctx_types(D):
    """Teacher types (averaged-perceptron tagger → ANLU schema) for every context and paraphrase."""
    f = os.path.join(HERE, ".tmp", "ctx_types.json")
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


def load_lex(branch):
    D = json.load(open(os.path.join(HERE, "data", "dictionary.json")))[TIER]
    if branch == "shuffle":   # C-shuffle: definitions permuted among concepts of the same POS
        C = D["dictionary"]["concepts"]; rng = np.random.default_rng(31337)
        for pos in sorted({v["pos"] for v in C.values()}):
            ks = sorted(c for c, v in C.items() if v["pos"] == pos)
            perm = rng.permutation(len(ks)); vals = [(C[k]["def"], C[k]["types"]) for k in ks]
            moved = {}
            for k, j in zip(ks, perm):
                C[k]["def"], C[k]["types"] = vals[j]; moved[ks[j]] = k
            for sp in ("train", "dev"):     # a paraphrase moves with the definition it paraphrases
                for x in D[sp]["paraphrases"]:
                    if x["concept"] in moved and C[x["concept"]]["pos"] == pos and not x.get("_moved"):
                        x["concept"] = moved[x["concept"]]; x["_moved"] = True
    lx = Lex(D, ctx_types(D))
    lx.contrast = contrast_items(lx)
    return lx


def contrast_items(lx):
    """Amendment 1: for each dev paraphrase, a minimal change at the same position by a same-type
    vocabulary word that shares no concept with the replaced word."""
    rng = np.random.default_rng(4242); out = []
    by_type = {}
    for w, ts in enumerate(lx.wtypes):
        if lx.wtier[w] != "closed" and "_" not in lx.words[w]:
            for t in ts:
                by_type.setdefault(t, []).append(w)
    for x in lx.dev["paraphrases"]:
        c = lx.ci[x["concept"]]; orig = lx.defs[c]
        i = next(j for j, (a, b) in enumerate(zip(orig, x["tokens"])) if a != b)
        t = lx.dtypes[c][i]; old = orig[i]
        bad = {lx.words[w] for s in (lx.senses[lx.wi[old]] if old in lx.wi else []) for w in lx.lemmas[s]} | {old, x["tokens"][i]}
        cands = [w for w in by_type.get(t, []) if lx.words[w] not in bad]
        if not cands:
            continue
        nw = lx.words[int(rng.choice(cands))]
        out.append({"concept": c, "para": x["tokens"], "change": orig[:i] + [nw] + orig[i + 1:],
                    "invocab": old in lx.wi and x["tokens"][i] in lx.wi})   # Amendment 8
    return out


def auc(pos, neg):
    s = np.concatenate([pos, neg]); o = np.argsort(s, kind="mergesort"); rk = np.empty(len(s))
    ss = s[o]; i = 0
    while i < len(s):                       # average ranks over ties (Amendment 1)
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        rk[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Enc:
    """All encodings of one state, with optional scaffold (S1 at p = 1) or subspace projection."""

    def __init__(self, r, lx, scaffold=False, proj=None):
        self.o = Onto(r, lx, 0); self.lx, self.r, self.sc, self.proj = lx, r, scaffold, proj
        self.trw, self.Zw = self.o.words_alone(list(range(len(lx.words))), 1.0 if scaffold else 0.0, proj)
        self.trd = self.o.sentences(lx.defs, lx.dtypes, 1.0 if scaffold else 0.0, proj=proj)
        self.Zd = self.o.zdef(self.trd)
        self.Zwn, self.Zdn = nrm(self.Zw)[0], nrm(self.Zd)[0]

    def sents(self, toks, zero=None):
        lx = self.lx
        return self.o.sentences(toks, [lx.ctype(t) for t in toks], 1.0 if self.sc else 0.0, zero=zero, proj=self.proj)

    def isa(self, A, B):
        return ((self.Zdn[A] @ self.r.p["R"]) * self.Zdn[B]).sum(1)


def gates(r, lx, scaffold=False, proj=None, enc=None):
    en = enc or Enc(r, lx, scaffold, proj); dv = lx.dev; out = {}
    # G1a identity in unseen sentences; G1c contextual type
    toks = [x["tokens"] for x in dv["contexts"]] + [x["tokens"] for x in dv["paraphrases"]]
    tr = en.sents(toks)
    flat = [t for s in toks for t in s]; ty = [t for s in toks for t in lx.ctype(s)]
    occ = [i for i, (t, y) in enumerate(zip(flat, ty)) if t in lx.wi and lx.types[y] != "PUNCT"]
    Zq = nrm(en.o.ztok(tr, occ))[0]
    out["G1a"] = float(np.mean((Zq @ en.Zwn.T).argmax(1) == np.array([lx.wi[flat[i]] for i in occ])))
    yl = tr.h @ r.p["Wy"] + r.p["by"]
    out["G1c"] = float(np.mean(yl.argmax(1) == np.array(ty)))
    yw = en.trw.h @ r.p["Wy"] + r.p["by"]
    out["G1b"] = float(np.mean([yw[i].argmax() in lx.wtypes[i] for i in range(len(lx.words))]))
    # G2a def → word for core concepts; G2b / G3b paraphrase → concept
    S = en.Zdn[lx.core_c] @ en.Zwn.T
    out["G2a"] = float(np.mean([S[k].argmax() in lx.lemmas[c] for k, c in enumerate(lx.core_c)]))
    trp = en.sents([x["tokens"] for x in dv["paraphrases"]])
    Zp = nrm(en.o.zdef(trp))[0]
    hit = float(np.mean((Zp @ en.Zdn.T).argmax(1) == np.array([lx.ci[x["concept"]] for x in dv["paraphrases"]])))
    out["G2b_retrieval"] = hit
    ci = lx.contrast
    Zpa = nrm(en.o.zdef(en.o.sentences([x["para"] for x in ci], [lx.dtypes[x["concept"]] for x in ci], 1.0 if en.sc else 0.0, proj=en.proj)))[0]
    Zch = nrm(en.o.zdef(en.o.sentences([x["change"] for x in ci], [lx.dtypes[x["concept"]] for x in ci], 1.0 if en.sc else 0.0, proj=en.proj)))[0]
    Zor = en.Zdn[[x["concept"] for x in ci]]
    okc = (Zpa * Zor).sum(1) > (Zch * Zor).sum(1); iv = np.array([x["invocab"] for x in ci])
    out["G3b_all"] = float(okc.mean()); out["G3b_oov"] = float(okc[~iv].mean())
    out["G2b"] = out["G3b"] = float(okc[iv].mean())   # Amendment 8: in-dictionary items
    # G3a dev synonyms: partner in the top-10 of all words (query excluded), both directions
    hits, dom = [], []
    for a, b, c in dv["synonyms"]:
        ci_ = lx.ci[c]
        d_ = all(lx.senses[lx.wi[w]][:1] == [ci_] for w in (a, b) if lx.senses[lx.wi[w]])
        for q, t in ((lx.wi[a], lx.wi[b]), (lx.wi[b], lx.wi[a])):
            s = en.Zwn[q] @ en.Zwn.T; s[q] = -9
            hits.append(t in np.argsort(-s)[:10]); dom.append(d_)
    hits, dom = np.array(hits), np.array(dom)
    out["G3a"] = float(np.mean(hits))
    out["G3a_dom"] = float(hits[dom].mean()); out["G3a_minor"] = float(hits[~dom].mean())  # Amendment 7
    # G4 hierarchy
    rng = np.random.default_rng(5)

    def hier(pairs):
        A = np.array([lx.ci[a] for a, b in pairs]); B = np.array([lx.ci[b] for a, b in pairs])
        Rn = rng.integers(0, len(lx.concepts), len(A))
        return auc(en.isa(A, B), np.concatenate([en.isa(B, A), en.isa(A, Rn)]))
    out["G4a"], out["G4b"] = hier(dv["edges"]), hier(dv["hop2"])
    # G5 sense selection in unseen contexts
    cx = dv["contexts"]; trc = en.sents([x["tokens"] for x in cx])
    Zc = nrm(en.o.ztok(trc, [trc.starts[i] + x["pos"] for i, x in enumerate(cx)]))[0]
    corr = []
    for i, x in enumerate(cx):
        ss = lx.senses[lx.wi[x["word"]]]
        corr.append(ss[int(np.argmax(en.Zdn[ss] @ Zc[i]))] == lx.ci[x["concept"]])
    out["G5"] = float(np.mean(corr))
    return out, en


def geometry(r, lx, en):
    dv, rng = lx.dev, np.random.default_rng(6)
    W, Dn = en.Zwn, en.Zdn
    d = lambda X, Y: float(np.mean(1 - (X * Y).sum(1)))
    sa = np.array([lx.wi[a] for a, b, _ in dv["synonyms"]]); sb = np.array([lx.wi[b] for a, b, _ in dv["synonyms"]])
    ea = np.array([lx.ci[a] for a, b in dv["edges"]]); eb = np.array([lx.ci[b] for a, b in dv["edges"]])
    ra, rb = rng.integers(0, len(lx.words), 500), rng.integers(0, len(lx.words), 500)
    ca, cb = rng.integers(0, len(lx.concepts), 500), rng.integers(0, len(lx.concepts), 500)
    cx = dv["contexts"]; trc = en.sents([x["tokens"] for x in cx])
    Zc = nrm(en.o.ztok(trc, [trc.starts[i] + x["pos"] for i, x in enumerate(cx)]))[0]
    same, diff = [], []
    for i in range(len(cx)):
        for j in range(i + 1, len(cx)):
            if cx[i]["word"] == cx[j]["word"]:
                (same if cx[i]["concept"] == cx[j]["concept"] else diff).append(1 - Zc[i] @ Zc[j])

    def er(X):
        ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None); return float(ev.sum() ** 2 / (ev ** 2).sum())
    # type decodability: least-squares probe on h of dev tokens, even sentences → odd sentences
    toks = [x["tokens"] for x in cx] + [x["tokens"] for x in dv["paraphrases"]]
    tr = en.sents(toks); ty = np.array([t for s in toks for t in lx.ctype(s)])
    ev = (tr.sid % 2 == 0)
    Y = np.eye(onto.NT)[ty]; X = np.hstack([tr.h, np.ones((len(ty), 1))])
    Wp = np.linalg.lstsq(X[ev], Y[ev], rcond=None)[0]
    mono = [i for i in range(len(lx.words)) if len(lx.senses[i]) == 1]
    mono_c = {lx.senses[i][0]: i for i in mono}
    return {"d_synonym_dev": d(W[sa], W[sb]), "d_random_words": d(W[ra], W[rb]),
            "d_isa_dev": d(Dn[ea], Dn[eb]), "d_random_concepts": d(Dn[ca], Dn[cb]),
            "d_context_same_sense": float(np.mean(same)) if same else None,
            "d_context_diff_sense": float(np.mean(diff)) if diff else None,
            "scale_h_words": float(np.linalg.norm(en.trw.h, axis=1).mean()),
            "scale_z_words": float(np.linalg.norm(en.Zw, axis=1).mean()),
            "scale_z_defs": float(np.linalg.norm(en.Zd, axis=1).mean()),
            "eff_rank_z_words": er(en.Zw), "eff_rank_z_defs": er(en.Zd),
            "type_probe_acc": float(np.mean((X[~ev] @ Wp).argmax(1) == ty[~ev])),
            "route_def_word_mono": float(np.mean([Dn[c] @ W[w] for c, w in mono_c.items()])),
            "route_context_def": float(np.mean([Zc[i] @ Dn[lx.ci[x["concept"]]] for i, x in enumerate(cx)]))}


def reuse_wordlevel_isa(r, lx, en):
    mono = {lx.senses[i][0]: i for i in range(len(lx.words)) if len(lx.senses[i]) == 1}
    pr = [(mono[lx.ci[a]], mono[lx.ci[b]]) for a, b in lx.dev["edges"] if lx.ci[a] in mono and lx.ci[b] in mono]
    if len(pr) < 5:
        return {"n": len(pr)}
    A = np.array([a for a, b in pr]); B = np.array([b for a, b in pr]); Rn = np.random.default_rng(7).integers(0, len(lx.words), len(A))
    s = lambda X, Y: ((en.Zwn[X] @ r.p["R"]) * en.Zwn[Y]).sum(1)
    return {"n": len(pr), "auc": auc(s(A, B), np.concatenate([s(B, A), s(A, Rn)]))}


def genus_pos(lx, c, p):
    names = {lx.words[w] for w in lx.lemmas[p]}
    for i, t in enumerate(lx.defs[c]):
        if t in names or t.rstrip("s") in names or (t.endswith("es") and t[:-2] in names):
            return i
    return None


def causal(r, lx, en):
    out, rng = {}, np.random.default_rng(8)
    # CI1 / CI2 on dev edges whose definition contains the genus word
    items = []
    for a, b in lx.dev["edges"]:
        c, p = lx.ci[a], lx.ci[b]; g = genus_pos(lx, c, p)
        cont = [i for i, y in enumerate(lx.dtypes[c]) if lx.types[y] in ("NOUN", "VERB", "ADJ", "ADV") and i != g]
        if g is not None and cont:
            items.append((c, p, g, int(rng.choice(cont))))
    out["CI_n"] = len(items)
    if items:
        defs = [lx.defs[c] for c, p, g, k in items]; tys = [lx.dtypes[c] for c, p, g, k in items]
        C = np.array([c for c, *_ in items]); P = np.array([p for _, p, *_ in items])
        base = en.o.sentences(defs, tys); starts = base.starts
        Zb = nrm(en.o.zdef(base))[0]
        Za = nrm(en.o.zdef(en.o.sentences(defs, tys, zero=[starts[i] + it[2] for i, it in enumerate(items)])))[0]
        Zr = nrm(en.o.zdef(en.o.sentences(defs, tys, zero=[starts[i] + it[3] for i, it in enumerate(items)])))[0]
        Rm = r.p["R"]; s = lambda X, Y: ((X @ Rm) * Y).sum(1)
        lem = lambda Z: np.array([max(Z[i] @ en.Zwn[w] for w in lx.lemmas[c]) if lx.lemmas[c] else 0 for i, c in enumerate(C)])
        out["CI1_d_isa_genus"] = float((s(Za, en.Zdn[P]) - s(Zb, en.Zdn[P])).mean())
        out["CI1_d_isa_random"] = float((s(Zr, en.Zdn[P]) - s(Zb, en.Zdn[P])).mean())
        out["CI1_d_lemma_cos_genus"] = float((lem(Za) - lem(Zb)).mean())
        out["CI1_d_lemma_cos_random"] = float((lem(Zr) - lem(Zb)).mean())
        # CI2: substitute the genus word by a lemma of another concept q of the parent's POS
        Q = []
        for c, p, g, k in items:
            cands = [q for q in range(len(lx.concepts)) if lx.cpos[q] == lx.cpos[p] and q != p and lx.lemmas[q]
                     and "_" not in lx.words[lx.lemmas[q][0]]]
            Q.append(int(rng.choice(cands)))
        sub = lambda pos: [d[:i] + [lx.words[lx.lemmas[q][0]]] + d[i + 1:] for d, i, q in zip(defs, pos, Q)]
        Zg = nrm(en.o.zdef(en.o.sentences(sub([it[2] for it in items]), tys)))[0]
        Zk = nrm(en.o.zdef(en.o.sentences(sub([it[3] for it in items]), tys)))[0]
        Qa = np.array(Q)
        out["CI2_shift_genus"] = float(((s(Zg, en.Zdn[Qa]) - s(Zg, en.Zdn[P])) - (s(Zb, en.Zdn[Qa]) - s(Zb, en.Zdn[P]))).mean())
        out["CI2_shift_random"] = float(((s(Zk, en.Zdn[Qa]) - s(Zk, en.Zdn[P])) - (s(Zb, en.Zdn[Qa]) - s(Zb, en.Zdn[P]))).mean())
    # CI3: type subspace (LDA, 13 directions) against a random 13-d subspace
    toks = [x["tokens"] for x in lx.dev["contexts"]] + [x["tokens"] for x in lx.dev["paraphrases"]]
    tr = en.sents(toks); ty = np.array([t for s_ in toks for t in lx.ctype(s_)]); Hm = tr.h
    mu = Hm.mean(0); Sw = np.zeros((onto.H, onto.H)); Sb = np.zeros_like(Sw)
    for k in np.unique(ty):
        X = Hm[ty == k]; m = X.mean(0); Sw += (X - m).T @ (X - m); Sb += len(X) * np.outer(m - mu, m - mu)
    ev, V = np.linalg.eigh(Sb); Pt = V[:, np.argsort(-ev)[:13]]          # Amendment 3: S_b directions
    ev2, V2 = np.linalg.eigh(np.cov(Hm.T)); Pv = V2[:, np.argsort(-ev2)[:13]]  # variance-matched control
    Pr = np.linalg.qr(rng.standard_normal((onto.H, 13)))[0]
    for name, Pj in (("type", Pt), ("pca", Pv), ("random", Pr)):
        g_, _ = gates(r, lx, proj=Pj)
        out[f"CI3_{name}"] = {k: g_[k] for k in ("G1a", "G1b", "G1c", "G2a", "G3a", "G4a", "G5")}
    # CI4: context-word ablation in sense selection
    cx = lx.dev["contexts"]; trc = en.sents([x["tokens"] for x in cx])
    tgt = [trc.starts[i] + x["pos"] for i, x in enumerate(cx)]
    Zc = nrm(en.o.ztok(trc, tgt))[0]
    dec = lambda Z, i: lx.senses[lx.wi[cx[i]["word"]]][int(np.argmax(en.Zdn[lx.senses[lx.wi[cx[i]["word"]]]] @ Z))]
    base = [dec(Zc[i], i) for i in range(len(cx))]
    sents, zero, meta = [], [], []; off = 0
    for i, x in enumerate(cx):
        tys = lx.ctype(x["tokens"])
        for j in range(max(0, x["pos"] - 3), min(len(x["tokens"]), x["pos"] + 4)):
            if j == x["pos"] or lx.types[tys[j]] == "PUNCT":
                continue
            sents.append(x["tokens"]); zero.append(off + j); meta.append((i, lx.types[tys[j]] in ("NOUN", "VERB", "ADJ", "ADV"), x["pos"] + off))
            off += len(x["tokens"])
    tra = en.o.sentences(sents, [lx.ctype(s_) for s_ in sents], zero=zero, proj=en.proj)
    Za = nrm(en.o.ztok(tra, [m[2] for m in meta]))[0]
    fl = np.array([dec(Za[k], m[0]) != base[m[0]] for k, m in enumerate(meta)]); ct = np.array([m[1] for m in meta])
    out["CI4_flip_content"] = float(fl[ct].mean()) if ct.any() else None
    out["CI4_flip_function"] = float(fl[~ct].mean()) if (~ct).any() else None
    return out


# ---- curriculum ------------------------------------------------------------------------
def weights(cs):
    """Objective weights from the curriculum state (REGISTRATION: current 1.0, passed 0.5, S3)."""
    k = cs["stage"]; w = {}
    lam = cs["rho"]
    w["type"] = lam * (1.0 if k == 1 else 0.5)
    w["id"] = 1.0 if k == 1 else 0.5
    if k >= 2:
        w["def"] = 1.0 if k == 2 else 0.5
    for s, objs in REL.items():
        if k >= s:
            for ob in objs:
                base = 1.0 if k == s else 0.5
                w[ob] = {0: base, 1: min(base, 0.25), 2: 0.0}[cs["s3"].get(str(s), 0)]
    return w


def gate_ok(g, s):
    if s == 5:
        return g["G5"] >= CRIT["G5"] and g["G5"] >= MFS + 0.20 and g["G3a_minor"] >= CRIT["G3a_minor"]
    return all(g[x] >= CRIT[x] for x in GATES[s])


def train(r, lx, cs, gen, branch, upd=UPD):
    global PROJ
    if cs["t"] >= 6 and PROJ is None:
        PROJ = load_proj()
    o = Onto(r, lx, 1000 + cs["t"])
    w, rho = weights(cs), cs["rho"]
    frozen = branch == "frozen"; cost = {"updates": 0, "items": 0, "replay_sentences": 0}
    losses = {k: 0.0 for k in w}
    for _ in range(upd):
        g = {}
        if w.get("type") or w.get("id"):
            losses["type"] += o.obj_type_id(g, w.get("type", 0), w.get("id", 0), rho); cost["items"] += 128
        for k, f in (("def", o.obj_def), ("syn", o.obj_syn), ("eq", o.obj_eq), ("isa", o.obj_isa), ("sense", o.obj_sense)):
            if w.get(k):
                losses[k] += f(g, w[k], rho); cost["items"] += 64
        n_rep = 64 if cs["t"] >= 4 else 32  # Amendment 2 (32), Amendment 4 (64 from b4)
        b = gen.train_sentences(n_rep, ["A", "B"]); cost["replay_sentences"] += n_rep
        for k, v in onto.replay_grad(r, b).items():
            g[k] = g.get(k, 0) + v
        if frozen:
            for k in ("E", "W1", "b1"):
                g.pop(k, None)
        onto.adam(r, g, proj=PROJ if cs["t"] >= 6 else None); cost["updates"] += 1  # Amendment 5
        if cs["t"] >= 6:
            cost["protection_projections"] = cost.get("protection_projections", 0) + 1
    return {k: v / upd for k, v in losses.items()}, cost, w


def main():
    t = int(sys.argv[1]); branch = sys.argv[sys.argv.index("--branch") + 1] if "--branch" in sys.argv else "canonical"
    T0 = time.time()
    tmp = os.path.join(HERE, ".tmp", branch); os.makedirs(tmp, exist_ok=True)
    resd = os.path.join(HERE, "results", branch); os.makedirs(resd, exist_ok=True)
    import c5
    from episodes import Gen, Names, lexicon as ep_lexicon
    lx = load_lex(branch)
    st0 = state_io.load(os.path.join(HERE, "..", "state", PARENT)); d0 = st0.digest()
    meas = c5.Meas(st0.theta)
    if t == 0:
        r = st0.theta; onto.insert_heads(r)
        cs = {"t": 0, "stage": 1, "rho": 0.5,  # Amendment 2: rho0 = 0.5
              "halvings": 0, "g1_met": False, "s3": {}, "held": {}, "best": {}, "stall": 0, "history": []}
        gen = Gen(900, Names(100, ep_lexicon()))
        loss, cost, w = {}, {}, {}
    else:
        r, cs, gen = pickle.load(open(os.path.join(tmp, f"b{t - 1}.pkl"), "rb"))
        assert cs["t"] == t - 1
        cs["t"] = t
        loss, cost, w = train(r, lx, cs, gen, branch)
    g, en = gates(r, lx)
    gsc, _ = gates(r, lx, scaffold=True) if t > 0 else ({}, None)
    res = {"boundary": t, "branch": branch, "stage": cs["stage"], "rho": cs["rho"], "weights": w, "loss": loss,
           "cost": cost, "gates": g, "gates_scaffolded": gsc, "geometry": geometry(r, lx, en),
           "reuse_wordlevel_isa": reuse_wordlevel_isa(r, lx, en), "causal": causal(r, lx, en)}
    pm = meas(r)
    res["preservation"] = {"episodes": pm["episodes"], "incumbent_unchanged": pm["incumbent_unchanged"],
                           "G_by_kind": pm["G_by_kind"]}
    # ---- registered advancement rules ----
    dec = []
    k = cs["stage"]
    if t > 0:
        if gate_ok(g, 1) and not cs["g1_met"]:
            cs["g1_met"] = True; dec.append("G1 met: scaffold withdrawal begins")
        elif cs["g1_met"] and cs["rho"] > 0:
            if gate_ok(g, 1) and all(g[x] >= gsc[x] - 0.02 for s_ in range(2, k + 1) for x in GATES[s_]):  # Amendment 6
                cs["halvings"] += 1
                cs["rho"] = 0.0 if cs["halvings"] >= 5 else cs["rho"] / 2
                dec.append(f"scaffold: rho -> {cs['rho']}")
            else:
                dec.append("scaffold held: unscaffolded gate below scaffolded - 0.02")
        for s in REL:                       # S3 relation-objective withdrawal
            if k > s or (k == s and gate_ok(g, s)):
                cs["held"][str(s)] = cs["held"].get(str(s), 0) + 1 if gate_ok(g, s) else 0
                h = cs["held"][str(s)]
                lvl = 2 if h >= 6 else 1 if h >= 2 else 0
                if lvl != cs["s3"].get(str(s), 0):
                    cs["s3"][str(s)] = lvl; dec.append(f"S3 objective {REL[s]} -> level {lvl}")
        if k < 5 and gate_ok(g, k):
            cs["stage"] = k + 1; cs["stall"] = 0; cs["best"] = {}; dec.append(f"G{k} met: advance to O{k + 1}")
        else:
            cur = np.mean([g[x] for x in GATES[k]])
            if cur >= cs["best"].get("v", -1) + 0.02:
                cs["best"] = {"v": float(cur), "t": t}; cs["stall"] = 0
            else:
                cs["stall"] += 1
            if cs["stall"] >= 8:
                dec.append(f"STALL on G{k}: stop for diagnosis and amendment")
        if all(gate_ok(g, s) for s in GATES) and cs["rho"] == 0:
            dec.append("STAGE O COMPLETE on T1 (all gates at one boundary, scaffold off)")
        if res["preservation"]["incumbent_unchanged"] < 0.90 or not all(np.isfinite(v).all() for v in r.p.values()):
            dec.append("STOP RULE: incumbent < 0.90 or non-finite")
    res["decision"] = dec; res["next_stage"] = cs["stage"]; res["next_rho"] = cs["rho"]
    cs["history"].append({"t": t, "gates": g})
    res["parent_unmodified"] = state_io.load(os.path.join(HERE, "..", "state", PARENT)).digest() == d0
    res["cpu_s"] = round(time.time() - T0, 1)
    pickle.dump((r, cs, gen), open(os.path.join(tmp, f"b{t}.pkl"), "wb"))
    json.dump(res, open(os.path.join(resd, f"b{t}.json"), "w"), indent=1, default=float)
    print(json.dumps({"t": t, "stage": res["stage"], "rho": res["rho"], "gates": {k_: round(v, 3) for k_, v in g.items()},
                      "pres": res["preservation"], "dec": dec, "cpu": res["cpu_s"]}))


if __name__ == "__main__":
    main()
