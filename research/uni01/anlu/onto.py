"""UNI01-ANLU Stage O: ontology machinery on the canonical reader (numpy, manual backprop).

The trunk is the canonical reader's own: hashed n-gram lexicon E, a ±K context window, and
W1 / b1 → tanh h. The new heads (see REGISTRATION.md) never feed an existing output.
"""
import copy
import numpy as np
from model import Reader, feats, D, E, H, K

Z, TAU = 64, 0.1
NEW = ("Wz", "bz", "Wd", "bd", "R", "Wy", "by", "Ty")
NT = 14


def insert_heads(r, seed=4401):
    """Function-preserving insertion: nothing existing reads these parameters."""
    if "Wz" in r.p:
        return
    rng = np.random.default_rng(seed)
    init = {"Wz": rng.standard_normal((H, Z)) / np.sqrt(H), "bz": np.zeros(Z),
            "Wd": rng.standard_normal((H, Z)) / np.sqrt(H), "bd": np.zeros(Z),
            "R": np.zeros((Z, Z)), "Wy": np.zeros((H, NT)), "by": np.zeros(NT), "Ty": np.zeros((NT, E))}
    for k, v in init.items():
        r.p[k] = v
        r.opt["m"][k], r.opt["v"][k] = np.zeros_like(v), np.zeros_like(v)


_FC = {}


def _feats(t, enc):
    f = _FC.get((t, enc))
    if f is None:
        f = _FC[(t, enc)] = feats(t, enc)
    return f


class Trunk:
    """Forward/backward through E → context → W1 → tanh for a list of token lists."""

    def __init__(self, r, sents, types=None, scaffold=None, zero=None, proj=None):
        p = r.p
        self.r, self.sents = r, sents
        toks = [t for s in sents for t in s]
        T = self.T = len(toks)
        rows, cols, vals = [], [], []
        for i, t in enumerate(toks):
            f = _feats(t, r.encoder)
            rows += [i] * len(f); cols += f; vals += [1.0 / len(f)] * len(f)
        self.A = (np.array(rows), np.array(cols), np.array(vals))
        e = np.zeros((T, E))
        np.add.at(e, self.A[0], self.A[2][:, None] * p["E"][self.A[1]])
        self.ty = None
        if types is not None and scaffold is not None:      # S1: e += Ty[type], per-sentence mask
            ty = np.array([t for s in types for t in s]); m = np.repeat(scaffold, [len(s) for s in sents]).astype(float)
            self.ty, self.tym = ty, m
            e = e + m[:, None] * p["Ty"][ty]
        self.zmask = None
        if zero is not None:                                   # ablation: token inputs set to 0
            self.zmask = np.ones(T); self.zmask[zero] = 0; e = e * self.zmask[:, None]
        F = r.F
        ef = np.hstack([e, np.zeros((T, F - E))]) if F > E else e
        src = np.full((T, 2 * K + 1), -1); sid = np.zeros(T, int); i = 0
        for si, s in enumerate(sents):
            L = len(s)
            for j in range(L):
                for o in range(-K, K + 1):
                    if 0 <= j + o < L:
                        src[i + j, o + K] = i + j + o
            sid[i:i + L] = si; i += L
        self.src, self.sid = src, sid
        C = np.vstack([ef, np.zeros((1, F))])[src].reshape(T, -1)
        self.C = C
        h = np.tanh(C @ p["W1"] + p["b1"])
        self.h0 = h
        if proj is not None:
            h = h - (h @ proj) @ proj.T
        self.h = h
        self.starts = np.concatenate([[0], np.cumsum([len(s) for s in sents])[:-1]]).astype(int)
        self.lens = np.array([len(s) for s in sents])

    def pooled(self):
        P = np.zeros((len(self.sents), H)); np.add.at(P, self.sid, self.h); return P / self.lens[:, None]

    def backward(self, dh, g):
        p, r = self.r.p, self.r
        dz = dh * (1 - self.h0 ** 2)
        g["W1"] = g.get("W1", 0) + self.C.T @ dz
        g["b1"] = g.get("b1", 0) + dz.sum(0)
        dC = (dz @ p["W1"].T).reshape(self.T, 2 * K + 1, r.F)
        de = np.zeros((self.T + 1, r.F))
        np.add.at(de, self.src.reshape(-1), dC.reshape(-1, r.F))
        de = de[:self.T, :E]
        if self.zmask is not None:
            de = de * self.zmask[:, None]
        if self.ty is not None:
            gT = np.zeros((NT, E)); np.add.at(gT, self.ty, self.tym[:, None] * de)
            g["Ty"] = g.get("Ty", 0) + gT
        gE = np.zeros((D, E))
        rows, cols, vals = self.A
        np.add.at(gE, cols, vals[:, None] * de[rows])
        g["E"] = g.get("E", 0) + gE


def nrm(X):
    n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X / n, n


def dnrm(dXn, Xn, n):
    return (dXn - Xn * (dXn * Xn).sum(1, keepdims=True)) / n


def nce(Q, Kc, pos):
    """Multi-positive cosine InfoNCE: rows of Q against candidates Kc; pos (n×m) bool.
    Returns loss, dQ, dK."""
    qn, qa = nrm(Q); kn, ka = nrm(Kc)
    S = qn @ kn.T / TAU
    S = S - S.max(1, keepdims=True)
    P = np.exp(S); P /= P.sum(1, keepdims=True)
    pp = np.where(pos, P, 0); ps = pp.sum(1, keepdims=True) + 1e-30
    loss = -np.log(ps).mean()
    dS = (P - pp / ps) / len(Q)
    dqn = dS @ kn / TAU; dkn = dS.T @ qn / TAU
    return float(loss), dnrm(dqn, qn, qa), dnrm(dkn, kn, ka)


def softmax_ce(logits, target_sets):
    """CE with a set of acceptable classes per row (log of their summed probability)."""
    z = logits - logits.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
    M = np.zeros_like(P)
    for i, s in enumerate(target_sets):
        M[i, list(s)] = 1
    pp = P * M; ps = pp.sum(1, keepdims=True) + 1e-30
    return float(-np.log(ps).mean()), (P - pp / ps) / len(P)


class Lex:
    """The dictionary for one tier, plus deterministic samplers."""

    def __init__(self, tier_data, ctx_types):
        d = tier_data["dictionary"]
        self.types = d["types"]
        self.words = sorted(d["words"]); self.wi = {w: i for i, w in enumerate(self.words)}
        self.wtypes = [d["words"][w]["types"] for w in self.words]
        self.wtier = [d["words"][w]["tier"] for w in self.words]
        self.concepts = sorted(d["concepts"]); self.ci = {c: i for i, c in enumerate(self.concepts)}
        Cd = d["concepts"]
        self.defs = [Cd[c]["def"] for c in self.concepts]
        self.dtypes = [Cd[c]["types"] for c in self.concepts]
        self.lemmas = [[self.wi[l] for l in Cd[c]["lemmas"] if l in self.wi] for c in self.concepts]
        self.senses = [[self.ci[c] for c in d["words"][w]["senses"] if c in self.ci] for w in self.words]
        self.cpos = [Cd[c]["pos"] for c in self.concepts]
        self.core_c = [i for i, c in enumerate(self.concepts) if Cd[c]["core"]]
        self.tr, self.dev = tier_data["train"], tier_data["dev"]
        self.ctx_types = ctx_types   # {" ".join(tokens): [type ids]}
        self.word_concept_lemma = {(w, c) for c, ls in enumerate(self.lemmas) for w in ls}
        self.defd = [i for i in range(len(self.concepts)) if self.lemmas[i]]

    def ctype(self, toks):
        return self.ctx_types[" ".join(toks)]


class Onto:
    def __init__(self, r, lex, seed):
        self.r, self.lex = r, lex
        self.rng = np.random.default_rng(seed)

    # ---- encoders ---------------------------------------------------------------------
    def words_alone(self, wids, scaffold_p=0.0, proj=None):
        lx = self.lex
        sents = [[lx.words[w]] for w in wids]
        types = [[lx.wtypes[w][0]] for w in wids]
        sc = (self.rng.random(len(wids)) < scaffold_p) if scaffold_p else None
        tr = Trunk(self.r, sents, types if sc is not None else None, sc, proj=proj)
        return tr, tr.h @ self.r.p["Wz"] + self.r.p["bz"]

    def sentences(self, sents, types, scaffold_p=0.0, zero=None, proj=None):
        sc = (self.rng.random(len(sents)) < scaffold_p) if scaffold_p else None
        return Trunk(self.r, sents, types if sc is not None else None, sc, zero=zero, proj=proj)

    def zdef(self, tr):
        return tr.pooled() @ self.r.p["Wd"] + self.r.p["bd"]

    def ztok(self, tr, idx):
        return tr.h[idx] @ self.r.p["Wz"] + self.r.p["bz"]

    # ---- gradient helpers ---------------------------------------------------------------
    def back_z(self, tr, idx, dZ, g):
        p = self.r.p
        g["Wz"] = g.get("Wz", 0) + tr.h[idx].T @ dZ
        g["bz"] = g.get("bz", 0) + dZ.sum(0)
        dh = np.zeros_like(tr.h); np.add.at(dh, idx, dZ @ p["Wz"].T)
        return dh

    def back_def(self, tr, dZ, g):
        p = self.r.p; P = tr.pooled()
        g["Wd"] = g.get("Wd", 0) + P.T @ dZ
        g["bd"] = g.get("bd", 0) + dZ.sum(0)
        dP = dZ @ p["Wd"].T
        return (dP / tr.lens[:, None])[tr.sid]

    def type_loss(self, tr, types_flat_sets, w, g):
        p = self.r.p
        logits = tr.h @ p["Wy"] + p["by"]
        loss, dl = softmax_ce(logits, types_flat_sets)
        dl = dl * w
        g["Wy"] = g.get("Wy", 0) + tr.h.T @ dl; g["by"] = g.get("by", 0) + dl.sum(0)
        return loss, dl @ p["Wy"].T

    # ---- objectives: each returns loss and accumulates gradients into g ----------------
    def obj_type_id(self, g, w_type, w_id, rho, n=64):
        """L_type on definitions + train contexts, and on isolated words; L_id on occurrences."""
        lx, rng = self.lex, self.rng
        sents, types = [], []
        for i in rng.choice(len(lx.concepts), n // 2, replace=False):
            sents.append(lx.defs[i]); types.append(lx.dtypes[i])
        for j in rng.choice(len(lx.tr["contexts"]), n // 2, replace=False):
            t = lx.tr["contexts"][j]["tokens"]; sents.append(t); types.append(lx.ctype(t))
        tr = self.sentences(sents, types, rho)
        loss, dh = 0.0, np.zeros_like(tr.h)
        if w_type:
            l1, d1 = self.type_loss(tr, [[t] for s in types for t in s], w_type, g); loss += w_type * l1; dh += d1
        wids = rng.choice(len(lx.words), n, replace=False)
        trw, _ = self.words_alone(wids, rho)
        dhw = np.zeros_like(trw.h)
        if w_type:
            l2, d2 = self.type_loss(trw, [lx.wtypes[w] for w in wids], w_type, g); loss += w_type * l2; dhw += d2
        if w_id:
            toks = [t for s in sents for t in s]
            occ = [i for i, t in enumerate(toks) if t in lx.wi]
            occ = list(rng.choice(occ, min(n, len(occ)), replace=False))
            ow = [lx.wi[toks[i]] for i in occ]
            uw = sorted(set(ow)); trc, Zc = self.words_alone(uw, rho)
            Zq = self.ztok(tr, occ)
            pos = np.array([[u == o for u in uw] for o in ow])
            l3, dQ, dK = nce(Zq, Zc, pos)
            loss += w_id * l3
            dh += self.back_z(tr, occ, w_id * dQ, g)
            trc.backward(self.back_z(trc, np.arange(len(uw)), w_id * dK, g), g)
        tr.backward(dh, g); trw.backward(dhw, g)
        return loss

    def obj_def(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        cs = list(rng.choice(lx.defd, n, replace=False))
        tr = self.sentences([lx.defs[c] for c in cs], [lx.dtypes[c] for c in cs], rho)
        Zd = self.zdef(tr)
        uw = sorted({w_ for c in cs for w_ in lx.lemmas[c]})
        trw, Zw = self.words_alone(uw, rho)
        pos = np.array([[(w_, c) in lx.word_concept_lemma for w_ in uw] for c in cs])
        l1, dD1, dW1 = nce(Zd, Zw, pos)
        l2, dW2, dD2 = nce(Zw, Zd, pos.T)
        tr.backward(self.back_def(tr, w * (dD1 + dD2), g), g)
        trw.backward(self.back_z(trw, np.arange(len(uw)), w * (dW1 + dW2), g), g)
        return w * (l1 + l2)

    def obj_syn(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        S = lx.tr["synonyms"]
        pr = [S[i] for i in rng.choice(len(S), n, replace=False)]
        a = [lx.wi[x[0]] for x in pr]; b = [lx.wi[x[1]] for x in pr]
        uw = sorted(set(a) | set(b)); ix = {u: i for i, u in enumerate(uw)}
        trw, Zw = self.words_alone(uw, rho)
        syn = {(lx.wi[x], lx.wi[y]) for x, y, _ in S} | {(lx.wi[y], lx.wi[x]) for x, y, _ in S}
        Qa = Zw[[ix[x] for x in a]]
        cand = np.array(uw)
        pos = np.array([[(x, c) in syn for c in cand] for x in a])
        pos[np.arange(len(a)), [ix[y] for y in b]] = True
        mask_self = np.array([[c == x for c in cand] for x in a])
        # exclude the query itself from the candidates by making it a non-competitor: drop column
        loss, dQ, dK = 0.0, np.zeros_like(Qa), np.zeros_like(Zw)
        for qi in range(len(a)):
            keep = ~mask_self[qi]
            l, dq, dk = nce(Qa[qi:qi + 1], Zw[keep], pos[qi:qi + 1, keep])
            loss += l / len(a); dQ[qi] += dq[0] / len(a); dK[keep] += dk / len(a)
        dZ = dK.copy()
        np.add.at(dZ, [ix[x] for x in a], dQ)
        trw.backward(self.back_z(trw, np.arange(len(uw)), w * dZ, g), g)
        return w * loss

    def obj_eq(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        P = lx.tr["paraphrases"]
        items = [P[i] for i in rng.choice(len(P), min(n, len(P)), replace=False)]
        cs = [lx.ci[x["concept"]] for x in items]
        tra = self.sentences([x["tokens"] for x in items], [lx.dtypes[c] for c in cs], rho)
        trb = self.sentences([lx.defs[c] for c in cs], [lx.dtypes[c] for c in cs], rho)
        Za, Zb = self.zdef(tra), self.zdef(trb)
        pos = np.eye(len(cs), dtype=bool)
        l1, dA1, dB1 = nce(Za, Zb, pos); l2, dB2, dA2 = nce(Zb, Za, pos)
        tra.backward(self.back_def(tra, w * (dA1 + dA2), g), g)
        trb.backward(self.back_def(trb, w * (dB1 + dB2), g), g)
        return w * (l1 + l2)

    def isa_scores(self, Zc, Zp):
        cn, _ = nrm(Zc); pn, _ = nrm(Zp)
        return ((cn @ self.r.p["R"]) * pn).sum(1)

    def obj_isa(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        Ed = lx.tr["edges"]
        ed = [Ed[i] for i in rng.choice(len(Ed), n, replace=False)]
        ch = [lx.ci[a] for a, b in ed]; pa = [lx.ci[b] for a, b in ed]
        rn = list(rng.choice(len(lx.concepts), 2 * n))
        allc = ch + pa + rn
        tr = self.sentences([lx.defs[c] for c in allc], [lx.dtypes[c] for c in allc], rho)
        Zall = self.zdef(tr); Zn, Za = nrm(Zall)
        Rm = self.r.p["R"]
        I = np.arange(n)
        pairs = ([(i, n + i, 1.0) for i in I] + [(n + i, i, 0.0) for i in I]
                 + [(i, 2 * n + i, 0.0) for i in I] + [(i, 3 * n + i, 0.0) for i in I])
        A = np.array([x[0] for x in pairs]); B = np.array([x[1] for x in pairs]); y = np.array([x[2] for x in pairs])
        s = ((Zn[A] @ Rm) * Zn[B]).sum(1) * 5.0
        sg = 1 / (1 + np.exp(-s))
        loss = float(-(y * np.log(sg + 1e-12) + (1 - y) * np.log(1 - sg + 1e-12)).mean())
        ds = (sg - y) / len(y) * 5.0 * w
        g["R"] = g.get("R", 0) + (Zn[A] * ds[:, None]).T @ Zn[B]
        dZn = np.zeros_like(Zn)
        np.add.at(dZn, A, ds[:, None] * (Zn[B] @ Rm.T)); np.add.at(dZn, B, ds[:, None] * (Zn[A] @ Rm))
        tr.backward(self.back_def(tr, dnrm(dZn, Zn, Za), g), g)
        return w * loss

    def obj_sense(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        Cx = lx.tr["contexts"]
        items = [Cx[i] for i in rng.choice(len(Cx), min(n, len(Cx)), replace=False)]
        tr = self.sentences([x["tokens"] for x in items], [lx.ctype(x["tokens"]) for x in items], rho)
        idx = [tr.starts[i] + x["pos"] for i, x in enumerate(items)]
        Zq = self.ztok(tr, idx)
        cand = sorted({c for x in items for c in lx.senses[lx.wi[x["word"]]]} | {lx.ci[x["concept"]] for x in items})
        trc = self.sentences([lx.defs[c] for c in cand], [lx.dtypes[c] for c in cand], rho)
        Zc = self.zdef(trc)
        pos = np.array([[c == lx.ci[x["concept"]] for c in cand] for x in items])
        loss, dQ, dK = nce(Zq, Zc, pos)
        tr.backward(self.back_z(tr, idx, w * dQ, g), g)
        trc.backward(self.back_def(trc, w * dK, g), g)
        return w * loss


def replay_grad(r, batch):
    """The canonical objective's gradient, computed on a copy of the reader without the new heads."""
    c = copy.deepcopy(r)
    for k in NEW:
        c.p.pop(k, None); c.opt["m"].pop(k, None); c.opt["v"].pop(k, None)
    c.step(batch, lr=0.0, value_aux=1.0)
    return c._last_grads


def adam(r, g, lr=3e-3, proj=None):
    """proj: {tensor: Q (n×k, float32)}; the update to that tensor is projected off span(Q) (Amendment 5)."""
    o = r.opt; o["t"] += 1
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k, gk in g.items():
        o["m"][k] = b1 * o["m"][k] + (1 - b1) * gk
        o["v"][k] = b2 * o["v"][k] + (1 - b2) * gk ** 2
        mh = o["m"][k] / (1 - b1 ** o["t"]); vh = o["v"][k] / (1 - b2 ** o["t"])
        d = -lr * mh / (np.sqrt(vh) + eps)
        if proj is not None and k in proj:
            Q = proj[k]; f = d.ravel()
            d = (f - (Q @ (Q.T @ f.astype(np.float32))).astype(np.float64)).reshape(d.shape)
        r.p[k] = r.p[k] + d
    r.updates += 1
