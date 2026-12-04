"""Amendment 9 (revised): qualification instruments. All dev, all without supplied labels
(no type scaffold, no sense tags at input). Registered in REGISTRATION_A9.md §4.

Every arm is measured identically. A concept enters a relation as its definition, or as its word
when its definition is held out. Token interpretations come from Wz; word identity from the arm's
identity head (Wl when factorized, else Wz).
"""
from collections import Counter, defaultdict
import numpy as np
from onto2 import Onto2, nrm

N_SUB = 1500


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    s = np.concatenate([pos, neg]); o = np.argsort(s, kind="mergesort"); rk = np.empty(len(s)); ss = s[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        rk[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


class Enc2:
    def __init__(self, r, lx, cfg, proj=None):
        self.r, self.lx, self.cfg, self.proj = r, lx, cfg, proj
        self.o = o = Onto2(r, lx, cfg, 0)
        allw = list(range(len(lx.words)))
        self.trw = o.words_alone(allw, 0.0, proj)
        self.Zw = nrm(o.zh(self.trw, np.arange(len(allw))))[0]
        self.idk = "Wl" if "Wl" in r.p else "Wz"
        self.Zl = nrm(o.zh(self.trw, np.arange(len(allw)), self.idk))[0]
        self.trd = o.trunk(lx.defs, proj=proj)
        self.Zd = nrm(o.zdef(self.trd))[0]
        self.Zc = self.Zd.copy()                         # evaluation concept representation
        for c in lx.HD:
            if lx.lemmas[c]:
                self.Zc[c] = self.Zw[lx.lemmas[c][0]]

    def sents(self, toks, zero=None):
        return self.o.trunk(toks, zero=zero, proj=self.proj)

    def tokz(self, toks, pos, zero=None):
        tr = self.sents(toks, zero)
        return nrm(self.o.zh(tr, [tr.starts[i] + p for i, p in enumerate(pos)]))[0]

    def rel(self, rel, A, B):
        return self.o.rel_score(rel, A, B)


def mfs_table(lx):
    cnt = defaultdict(Counter)
    for s in lx.semtr:
        for t in s["targets"]:
            cnt[lx.wi[t["word"]]][lx.ci[t["concept"]]] += 1
    out = {}
    for w in range(len(lx.words)):
        ss = lx.senses_nh[w]
        if ss:
            out[w] = max(ss, key=lambda c: (cnt[w][c], -ss.index(c)))
    return out


def sense_items(lx, pool, rng, key="targets"):
    items = []
    for x in pool:
        ts = x[key] if key else [x]
        for t in ts:
            w = lx.wi[t["word"]]; c = lx.ci[t["concept"]]
            if c not in lx.HD and len(lx.senses_nh[w]) >= 2:
                items.append({"tokens": x["tokens"], "pos": t["pos"], "w": w, "c": c})
    if len(items) > N_SUB:
        items = [items[i] for i in sorted(rng.choice(len(items), N_SUB, replace=False))]
    return items


_COARSE = {}


def is_coarse(lx, g, m):
    """A9.1 §8.2: gold vs MFS differ in POS, or WordNet path similarity < 0.1. WordNet only."""
    k = (lx.concepts[g], lx.concepts[m])
    if k not in _COARSE:
        if lx.cpos[g] != lx.cpos[m]:
            _COARSE[k] = True
        else:
            from nltk.corpus import wordnet as wn
            _COARSE[k] = (wn.synset(k[0]).path_similarity(wn.synset(k[1])) or 0.0) < 0.1
    return _COARSE[k]


def choose(en, Zt, items):
    return np.array([en.lx.senses_nh[x["w"]][int(np.argmax(en.Zd[en.lx.senses_nh[x["w"]]] @ Zt[i]))] for i, x in enumerate(items)])


def sense_block(en, items, mfs, prefix, ablate=False):
    out = {}
    if not items:
        return out
    toks = [x["tokens"] for x in items]; pos = [x["pos"] for x in items]
    Zt = en.tokz(toks, pos)
    pred = choose(en, Zt, items)
    gold = np.array([x["c"] for x in items]); m = np.array([mfs[x["w"]] for x in items])
    minor = gold != m
    out[prefix + "_n"] = len(items); out[prefix + "_n_minor"] = int(minor.sum())
    out[prefix + "_acc"] = float((pred == gold).mean())
    out[prefix + "_mfs"] = float((m == gold).mean())
    out[prefix + "_minor_acc"] = float((pred[minor] == gold[minor]).mean()) if minor.any() else None
    out[prefix + "_minor_ci"] = wilson(int((pred[minor] == gold[minor]).sum()), int(minor.sum()))
    out[prefix + "_pred_is_mfs"] = float((pred == m).mean())
    cz = np.array([bool(mi) and is_coarse(en.lx, g, mm) for mi, g, mm in zip(minor, gold, m)])
    for nm, sel in (("coarse", cz), ("fine", minor & ~cz)):
        k = int((pred[sel] == gold[sel]).sum()) if sel.any() else 0
        out[f"{prefix}_n_{nm}_minor"] = int(sel.sum())
        out[f"{prefix}_{nm}_minor_acc"] = float(k / sel.sum()) if sel.any() else None
        out[f"{prefix}_{nm}_minor_ci"] = wilson(k, int(sel.sum())) if sel.any() else None
    if ablate:   # context ablation: every token but the target is zeroed
        st = np.concatenate([[0], np.cumsum([len(t) for t in toks])[:-1]])
        zero = [int(st[i] + j) for i, t in enumerate(toks) for j in range(len(t)) if j != pos[i]]
        Za = en.tokz(toks, pos, zero=zero)
        pa = choose(en, Za, items)
        okm = (pred == gold) & minor; ok0 = (pred == gold) & ~minor
        out[prefix + "_ablate_acc"] = float((pa == gold).mean())
        out[prefix + "_ablate_flip_correct_minor"] = float((pa[okm] != pred[okm]).mean()) if okm.any() else None
        out[prefix + "_ablate_flip_correct_mfs"] = float((pa[ok0] != pred[ok0]).mean()) if ok0.any() else None
        for nm, sel in (("coarse", okm & cz), ("fine", okm & ~cz)):
            out[f"{prefix}_ablate_flip_correct_{nm}_minor"] = float((pa[sel] != pred[sel]).mean()) if sel.any() else None
        out["_Zt"], out["_Za"] = Zt, Za
    return out


def genus_pos(lx, c, p):
    names = {lx.words[w] for w in lx.lemmas[p]}
    for i, t in enumerate(lx.defs[c]):
        if t in names or t.rstrip("s") in names or (t.endswith("es") and t[:-2] in names):
            return i
    return None


def measure(r, lx, cfg, proj=None):
    rng = np.random.default_rng(20261203)
    en = Enc2(r, lx, cfg, proj); dv = lx.dev; out = {}
    mfs = mfs_table(lx)
    # ---- retained Stage O competences ----------------------------------------------------------
    toks = [x["tokens"] for x in dv["contexts"]] + [x["tokens"] for x in dv["paraphrases"]]
    tr = en.sents(toks)
    flat = [t for s in toks for t in s]; ty = [t for s in toks for t in lx.ctype(s)]
    occ = [i for i, (t, y) in enumerate(zip(flat, ty)) if t in lx.wi and lx.types[y] != "PUNCT"]
    Zq = nrm(en.o.zh(tr, occ, en.idk))[0]
    hit = (Zq @ en.Zl.T).argmax(1) == np.array([lx.wi[flat[i]] for i in occ])
    t1 = np.array([lx.wi[flat[i]] in lx.t1w for i in occ])
    out["G1a"] = float(hit.mean()); out["G1a_T1"] = float(hit[t1].mean())
    from onto2 import head_w
    yl = tr.h @ head_w(r.p, "Wy") + r.p["by"]
    out["G1c"] = float(np.mean(yl.argmax(1) == np.array(ty)))
    yw = en.trw.h @ head_w(r.p, "Wy") + r.p["by"]
    out["G1b"] = float(np.mean([yw[i].argmax() in lx.wtypes[i] for i in range(len(lx.words))]))
    S = en.Zd @ en.Zw.T
    core = [c for c in lx.core_c if c not in lx.HD and lx.lemmas[c]]
    ok = np.array([S[c].argmax() in lx.lemmas[c] for c in core]); ct1 = np.array([c in lx.t1c for c in core])
    out["G2a"] = float(ok.mean()); out["G2a_T1"] = float(ok[ct1].mean()); out["G2a_new"] = float(ok[~ct1].mean())
    # Q1 unseen definitions (true text, never trained) -> headword among all words
    rk, pure = [], []
    for c in lx.HD_dev:
        if not lx.lemmas[c]:
            continue
        order = np.argsort(-S[c]); rank = min(int(np.where(order == w)[0][0]) for w in lx.lemmas[c]) + 1
        rk.append(rank); pure.append(all(not lx.senses_nh[w] for w in lx.lemmas[c]))
    rk, pure = np.array(rk), np.array(pure)
    out["Q1_n"] = len(rk); out["Q1_mrr"] = float((1 / rk).mean()); out["Q1_top10"] = float((rk <= 10).mean())
    out["Q1_top50"] = float((rk <= 50).mean()); out["Q1_median_rank"] = float(np.median(rk))
    out["Q1_pure_n"] = int(pure.sum()); out["Q1_pure_mrr"] = float((1 / rk[pure]).mean()) if pure.any() else None
    out["Q1_chance_mrr"] = float(np.mean(1 / np.arange(1, len(lx.words) + 1)))
    # synonymy
    hits, dom, t1s = [], [], []
    for a, b, c in dv["synonyms"]:
        ci_ = lx.ci[c]
        d_ = all(lx.senses[lx.wi[w]][:1] == [ci_] for w in (a, b) if lx.senses[lx.wi[w]])
        for q, t in ((lx.wi[a], lx.wi[b]), (lx.wi[b], lx.wi[a])):
            s = en.Zw[q] @ en.Zw.T; s[q] = -9
            hits.append(t in np.argsort(-s)[:10]); dom.append(d_); t1s.append(q in lx.t1w and t in lx.t1w)
    hits, dom, t1s = np.array(hits), np.array(dom), np.array(t1s)
    out["G3a"] = float(hits.mean()); out["G3a_dom"] = float(hits[dom].mean()); out["G3a_minor"] = float(hits[~dom].mean())
    out["G3a_dom_T1"] = float(hits[dom & t1s].mean())
    # hierarchy (G4) on evaluation concept representations
    def hier(pairs, rel="isa"):
        A = np.array([lx.ci[a] for a, b in pairs]); B = np.array([lx.ci[b] for a, b in pairs])
        Rn = rng.integers(0, len(lx.concepts), len(A))
        sp = en.rel(rel, en.Zc[A], en.Zc[B]); sr = en.rel(rel, en.Zc[B], en.Zc[A]); sn = en.rel(rel, en.Zc[A], en.Zc[Rn])
        return sp, sr, sn
    sp, sr, sn = hier(dv["edges"])
    out["G4a"] = auc(sp, np.concatenate([sr, sn])); out["Q5_isa_forward_gt_reverse"] = float((sp > sr).mean())
    e1 = np.array([lx.ci[a] in lx.t1c and lx.ci[b] in lx.t1c for a, b in dv["edges"]])
    out["G4a_T1"] = auc(sp[e1], np.concatenate([sr[e1], sn[e1]]))
    hdx = np.array([lx.ci[a] in lx.HD or lx.ci[b] in lx.HD for a, b in dv["edges"]])
    out["G4a_heldout_n"] = int(hdx.sum()); out["G4a_heldout"] = auc(sp[hdx], np.concatenate([sr[hdx], sn[hdx]]))
    sp2, sr2, sn2 = hier(dv["hop2"])
    out["G4b"] = auc(sp2, np.concatenate([sr2, sn2]))
    # Q3 properties: direct dev facts and facts inferred through the hierarchy (never trained)
    for rel, key in (("part", "parts"), ("attr", "attributes"), ("ant", "antonyms"), ("part", "inherited")):
        if dv.get(key):
            sp_, sr_, sn_ = hier(dv[key], rel)
            nm = "Q3_" + ("inherited" if key == "inherited" else rel)
            out[nm + "_n"] = len(dv[key]); out[nm + "_auc_vs_random"] = auc(sp_, sn_)
            if rel in ("part", "attr"):
                out[nm + "_forward_gt_reverse"] = float((sp_ > sr_).mean())
            if rel == "ant":
                out["Q5_ant_symmetric"] = float(np.mean((sp_ > np.median(sn_)) & (sr_ > np.median(sn_))))
    # ---- Q2 contextual sense selection (SemCor dev) and legacy G5 (WordNet examples) ------------------
    q2 = sense_items(lx, dv["semcor"], rng)
    blk = sense_block(en, q2, mfs, "Q2", ablate=True)
    Zt, Za = blk.pop("_Zt"), blk.pop("_Za"); out.update(blk)
    wn = sense_items(lx, dv["contexts"], rng, key=None)
    out.update(sense_block(en, wn, mfs, "G5"))
    # ---- Q6a counterfactual sense transfer --------------------------------------------------------
    tf = sense_items(lx, dv["transfer"], rng, key=None)
    out.update(sense_block(en, tf, mfs, "Q6a"))
    # ---- Q8 downstream: sense-conditioned hierarchy from a token in context -----------------------
    par = defaultdict(set)
    for a, b in lx.tr["edges"] + dv["edges"]:
        par[lx.ci[a]].add(lx.ci[b])
    rows = []
    for i, x in enumerate(q2):
        g = x["c"]
        if not par.get(g):
            continue
        p = sorted(par[g])[0]
        alt = [q for s in lx.senses_nh[x["w"]] if s != g for q in sorted(par.get(s, ())) if q not in par[g] and q != p]
        if alt:
            rows.append((i, p, alt[0], g != mfs[x["w"]]))
    if rows:
        I = np.array([a for a, *_ in rows]); P = np.array([b for _, b, *_ in rows]); Q = np.array([c for *_, c, _ in rows])
        Mn = np.array([d for *_, d in rows])
        dec = lambda Z: en.rel("isa", Z, en.Zc[P]) > en.rel("isa", Z, en.Zc[Q])
        tok, abl = dec(Zt[I]), dec(Za[I]); wrd = dec(en.Zw[[q2[i]["w"] for i in I]])
        out["Q8_n"] = len(rows); out["Q8_n_minor"] = int(Mn.sum())
        out["Q8_token_acc"] = float(tok.mean()); out["Q8_word_acc"] = float(wrd.mean()); out["Q8_ablated_acc"] = float(abl.mean())
        if Mn.any():
            out["Q8_token_acc_minor"] = float(tok[Mn].mean()); out["Q8_word_acc_minor"] = float(wrd[Mn].mean())
            out["Q8_ablated_acc_minor"] = float(abl[Mn].mean())
        Cz = np.array([bool(d) and is_coarse(lx, q2[i]["c"], mfs[q2[i]["w"]]) for i, d in zip(I, Mn)])
        for nm, sel in (("coarse", Cz), ("fine", Mn & ~Cz)):
            out[f"Q8_n_{nm}_minor"] = int(sel.sum())
            out[f"Q8_token_acc_{nm}_minor"] = float(tok[sel].mean()) if sel.any() else None
            out[f"Q8_word_acc_{nm}_minor"] = float(wrd[sel].mean()) if sel.any() else None
    # ---- Q6c definition counterfactuals: genus ablation / substitution -----------------------------------
    items = []
    for a, b in dv["edges"]:
        c, p = lx.ci[a], lx.ci[b]
        if c in lx.HD:
            continue
        g = genus_pos(lx, c, p)
        cont = [i for i, y in enumerate(lx.dtypes[c]) if lx.types[y] in ("NOUN", "VERB", "ADJ", "ADV") and i != g]
        if g is not None and cont:
            items.append((c, p, g, int(rng.choice(cont))))
    out["Q6c_n"] = len(items)
    if items:
        defs = [lx.defs[c] for c, *_ in items]; P = np.array([p for _, p, *_ in items])
        st = np.concatenate([[0], np.cumsum([len(d) for d in defs])[:-1]])
        zd = lambda ds, zero=None: nrm(en.o.zdef(en.sents(ds, zero)))[0]
        Zb = zd(defs)
        Zg0 = zd(defs, [int(st[i] + it[2]) for i, it in enumerate(items)]); Zr0 = zd(defs, [int(st[i] + it[3]) for i, it in enumerate(items)])
        s = lambda X, Y: en.rel("isa", X, Y)
        out["Q6c_ablate_genus"] = float((s(Zg0, en.Zc[P]) - s(Zb, en.Zc[P])).mean())
        out["Q6c_ablate_random"] = float((s(Zr0, en.Zc[P]) - s(Zb, en.Zc[P])).mean())
        Q = []
        for c, p, g, k in items:
            cands = [q for q in range(len(lx.concepts)) if lx.cpos[q] == lx.cpos[p] and q != p and lx.lemmas[q] and "_" not in lx.words[lx.lemmas[q][0]]]
            Q.append(int(rng.choice(cands)))
        sub = lambda pos: [d[:i] + [lx.words[lx.lemmas[q][0]]] + d[i + 1:] for d, i, q in zip(defs, pos, Q)]
        Zg, Zk = zd(sub([it[2] for it in items])), zd(sub([it[3] for it in items])); Qa = np.array(Q)
        sh = lambda Z: (s(Z, en.Zc[Qa]) - s(Z, en.Zc[P])) - (s(Zb, en.Zc[Qa]) - s(Zb, en.Zc[P]))
        out["Q6c_substitute_genus"] = float(sh(Zg).mean()); out["Q6c_substitute_random"] = float(sh(Zk).mean())
        out["Q6c_substitute_follows"] = float((sh(Zg) > 0).mean())
    # ---- Q7 unfamiliar compositions ---------------------------------------------------------------------
    co = dv["compositions"]
    if co:
        ph = [x["phrase"] for x in co]; hp = [[x["phrase"][1], x["phrase"][0]] for x in co]
        Hc = np.array([lx.ci[x["head"]] for x in co])
        Zp, Zr = nrm(en.o.zdef(en.sents(ph)))[0], nrm(en.o.zdef(en.sents(hp)))[0]
        nouns = [c for c in range(len(lx.concepts)) if lx.cpos[c] == "NOUN"]
        Rn = np.array(rng.choice(nouns, len(co)))
        sh_, sr_ = en.rel("isa", Zp, en.Zc[Hc]), en.rel("isa", Zp, en.Zc[Rn])
        out["Q7_n"] = len(co); out["Q7_head_auc"] = auc(sh_, sr_)
        out["Q7_headedness"] = float((sh_ > en.rel("isa", Zr, en.Zc[Hc])).mean())
        mod = [(i, next((c for c in lx.senses_nh[lx.wi[x["phrase"][0]]] if lx.cpos[c] == "NOUN" and c != Hc[i]), None)) for i, x in enumerate(co)]
        mod = [(i, c) for i, c in mod if c is not None]
        if mod:
            I = np.array([i for i, _ in mod]); M = np.array([c for _, c in mod])
            out["Q7_head_over_modifier_n"] = len(mod)
            out["Q7_head_over_modifier"] = float((en.rel("isa", Zp[I], en.Zc[Hc[I]]) > en.rel("isa", Zp[I], en.Zc[M])).mean())
    # ---- geometry (secondary) --------------------------------------------------------------------------
    def er(X):
        ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None); return float(ev.sum() ** 2 / (ev ** 2).sum())
    same, diff = [], []
    byw = defaultdict(list)
    for i, x in enumerate(q2):
        byw[x["w"]].append(i)
    for w, ii in byw.items():
        for a in range(len(ii)):
            for b in range(a + 1, len(ii)):
                (same if q2[ii[a]]["c"] == q2[ii[b]]["c"] else diff).append(1 - Zt[ii[a]] @ Zt[ii[b]])
    out["geo_ctx_same_sense"] = float(np.mean(same)) if same else None
    out["geo_ctx_diff_sense"] = float(np.mean(diff)) if diff else None
    out["geo_effrank_words"] = er(en.Zw); out["geo_effrank_tokens"] = er(Zt)
    out["geo_tok_to_own_word"] = float(np.mean([Zt[i] @ en.Zw[x["w"]] for i, x in enumerate(q2)]))
    return out


def gate_summary(m):
    """The registered A9 qualification gates (REGISTRATION_A9.md §5)."""
    return {k: m.get(k) for k in ("G1a", "G1b", "G1c", "G2a", "Q1_mrr", "Q1_top10", "G3a_dom", "G4a", "G4b",
                                   "Q2_acc", "Q2_mfs", "Q2_minor_acc", "Q6a_acc", "Q6a_minor_acc", "Q8_token_acc_minor",
                                   "Q8_word_acc_minor", "Q6c_substitute_follows", "Q7_head_auc", "Q7_headedness")}
