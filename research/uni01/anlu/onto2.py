"""UNI01-ANLU Amendment 9 (revised): factorizable ontology machinery on the anlu_o_b068 lineage.

Every switch is one registered intervention (REGISTRATION_A9.md):

  cfg["ctx"]     "wn"      sense objective on WordNet example contexts; L_id pulls every token toward
                           its isolated word (the b068 recipe)                              [baseline]
                 "semcor"  I1 contextual concept representation: SemCor gold senses; L_id accepts
                           any of the word's senses, so no dominant-sense pull
  cfg["rel"]     "bilinear" one free 64x64 map per relation on definition representations   [baseline]
                 "concept"  I2 concept-conditioned relations: rank-8 maps; a concept enters as its
                           definition, its word, or a sense-tagged token; sense-confound negatives
  cfg["K"]       3 | 6     I3 receptive field (outer offsets through a zero-initialized W1x)
  cfg["H2"]      0 | 64    I4 side capacity: h2 = tanh(C W2 + b2) feeding only the ontology heads
  cfg["factor"]  False | True  I5 separate lexical head Wl for identity; Wz carries interpretation;
                           orthogonality penalty between the two read-outs
  cfg["keep"]    False | True  I6 cumulative preservation: relational distillation of the b068
                           word and definition geometry on T1
  cfg["conv"]    False | True  conventional control: masked-word prediction on the same text only

All insertions are function-preserving for the canonical reader: it never reads a new parameter,
and its replay gradient is computed on a copy without them. W1x and the extension rows start at
zero, so the ontology heads also start unchanged; the rank-8 relation map (I2) is the one
non-preserving start (the SVD truncation of R), measured at b0.
"""
import copy
import numpy as np
from model import feats, D, E, H, K as K0
from onto import nrm, dnrm, nce, softmax_ce, _feats

Z, TAU, NT, RK = 64, 0.1, 14, 8
RELS = ("isa", "ant", "part", "attr")


def new_keys(r, parent_keys):
    return [k for k in r.p if k not in parent_keys]


def insert(r, cfg, seed=9001):
    """Function-preserving insertion of the arm's parameters (idempotent)."""
    rng = np.random.default_rng(seed)
    add = {}
    F = r.F
    if cfg.get("K", 3) > K0 and "W1x" not in r.p:
        add["W1x"] = np.zeros((2 * (cfg["K"] - K0) * F, H))
    h2 = cfg.get("H2", 0)
    if h2 and "W2" not in r.p:
        fan = (2 * cfg.get("K", 3) + 1) * F
        add["W2"] = rng.standard_normal((fan, h2)) / np.sqrt(fan); add["b2"] = np.zeros(h2)
        for k, o in (("Wz", Z), ("Wd", Z), ("Wy", NT), ("Wl", Z)):
            if k == "Wl" and not cfg.get("factor"):
                continue
            add[k + "_x"] = np.zeros((h2, o))
    if cfg.get("factor") and "Wl" not in r.p:
        # the lexical head starts as a copy of Wz: identity is preserved exactly at b0
        add["Wl"] = r.p["Wz"].copy(); add["bl"] = r.p["bz"].copy()
    if cfg.get("rel") == "concept" and "U_isa" not in r.p:
        Us, S, Vt = np.linalg.svd(r.p["R"])
        add["U_isa"] = Us[:, :RK] * np.sqrt(S[:RK]); add["V_isa"] = Vt[:RK].T * np.sqrt(S[:RK])
        for rel in RELS[1:]:
            add["U_" + rel] = rng.standard_normal((Z, RK)) * 0.1; add["V_" + rel] = np.zeros((Z, RK))
    if cfg.get("rel", "bilinear") == "bilinear":
        for rel in RELS[1:]:
            if "R_" + rel not in r.p:
                add["R_" + rel] = np.zeros((Z, Z))
    if cfg.get("conv") and "Wm" not in r.p:
        add["Wm"] = rng.standard_normal((H, Z)) / np.sqrt(H); add["bm"] = np.zeros(Z)
        if h2 or "W2" in r.p:
            add["Wm_x"] = np.zeros((h2 or r.p["W2"].shape[1], Z))
    for k, v in add.items():
        v = np.ascontiguousarray(v)
        r.p[k] = v; r.opt["m"][k] = np.zeros_like(v); r.opt["v"][k] = np.zeros_like(v)
    return sorted(add)


class Trunk2:
    """E -> ±K window -> tanh(C_in W1 + C_out W1x + b1) [ ++ tanh(C W2 + b2) ]."""

    def __init__(self, r, sents, cfg, types=None, scaffold=None, zero=None, proj=None):
        p = r.p
        self.r, self.cfg, self.sents = r, cfg, sents
        Kx = cfg.get("K", 3) if "W1x" in p else K0
        self.Kx = Kx
        toks = [t for s in sents for t in s]
        T = self.T = len(toks)
        rows, cols, vals = [], [], []
        for i, t in enumerate(toks):
            f = _feats(t, r.encoder)
            rows += [i] * len(f); cols += f; vals += [1.0 / len(f)] * len(f)
        self.A = (np.array(rows, int), np.array(cols, int), np.array(vals))
        e = np.zeros((T, E))
        np.add.at(e, self.A[0], self.A[2][:, None] * p["E"][self.A[1]])
        self.ty = None
        if types is not None and scaffold is not None:
            ty = np.array([t for s in types for t in s]); m = np.repeat(scaffold, [len(s) for s in sents]).astype(float)
            self.ty, self.tym = ty, m
            e = e + m[:, None] * p["Ty"][ty]
        self.zmask = None
        if zero is not None:
            self.zmask = np.ones(T); self.zmask[zero] = 0; e = e * self.zmask[:, None]
        F = r.F
        ef = np.hstack([e, np.zeros((T, F - E))]) if F > E else e
        src = np.full((T, 2 * Kx + 1), -1); sid = np.zeros(T, int); i = 0
        for si, s in enumerate(sents):
            L = len(s)
            for j in range(L):
                for o in range(-Kx, Kx + 1):
                    if 0 <= j + o < L:
                        src[i + j, o + Kx] = i + j + o
            sid[i:i + L] = si; i += L
        self.src, self.sid = src, sid
        Call = np.vstack([ef, np.zeros((1, F))])[src]                    # T x (2Kx+1) x F
        inner = slice(Kx - K0, Kx + K0 + 1)
        self.Cin = Call[:, inner].reshape(T, -1)
        a = self.Cin @ p["W1"] + p["b1"]
        if Kx > K0:
            self.Cout = np.concatenate([Call[:, :Kx - K0], Call[:, Kx + K0 + 1:]], 1).reshape(T, -1)
            a = a + self.Cout @ p["W1x"]
        h = np.tanh(a); self.h0 = h
        if proj is not None:
            h = h - (h @ proj) @ proj.T
        self.hmain = h
        self.h2 = None
        if "W2" in p:
            self.Call = Call.reshape(T, -1)
            self.h2 = np.tanh(self.Call @ p["W2"] + p["b2"])
        self.h = h if self.h2 is None else np.hstack([h, self.h2])
        self.starts = np.concatenate([[0], np.cumsum([len(s) for s in sents])[:-1]]).astype(int)
        self.lens = np.array([len(s) for s in sents])

    def pooled(self):
        P = np.zeros((len(self.sents), self.h.shape[1])); np.add.at(P, self.sid, self.h)
        return P / self.lens[:, None]

    def backward(self, dhx, g, frozen=False):
        p, r = self.r.p, self.r
        F, Kx, T = r.F, self.Kx, self.T
        dh = dhx[:, :H]
        dz = dh * (1 - self.h0 ** 2)
        dCall = np.zeros((T, 2 * Kx + 1, F))
        if not frozen:
            g["W1"] = g.get("W1", 0) + self.Cin.T @ dz
            g["b1"] = g.get("b1", 0) + dz.sum(0)
        dCall[:, Kx - K0:Kx + K0 + 1] += (dz @ p["W1"].T).reshape(T, 2 * K0 + 1, F)
        if Kx > K0:
            g["W1x"] = g.get("W1x", 0) + self.Cout.T @ dz
            dco = (dz @ p["W1x"].T).reshape(T, 2 * (Kx - K0), F)
            dCall[:, :Kx - K0] += dco[:, :Kx - K0]; dCall[:, Kx + K0 + 1:] += dco[:, Kx - K0:]
        if self.h2 is not None:
            dz2 = dhx[:, H:] * (1 - self.h2 ** 2)
            g["W2"] = g.get("W2", 0) + self.Call.T @ dz2; g["b2"] = g.get("b2", 0) + dz2.sum(0)
            dCall += (dz2 @ p["W2"].T).reshape(T, 2 * Kx + 1, F)
        if frozen:
            return
        de = np.zeros((T + 1, F))
        np.add.at(de, self.src.reshape(-1), dCall.reshape(-1, F))
        de = de[:T, :E]
        if self.zmask is not None:
            de = de * self.zmask[:, None]
        if self.ty is not None:
            gT = np.zeros((NT, E)); np.add.at(gT, self.ty, self.tym[:, None] * de)
            g["Ty"] = g.get("Ty", 0) + gT
        gE = np.zeros((D, E))
        rows, cols, vals = self.A
        np.add.at(gE, cols, vals[:, None] * de[rows])
        g["E"] = g.get("E", 0) + gE


def head_w(p, k):
    return np.vstack([p[k], p[k + "_x"]]) if k + "_x" in p else p[k]


def head_grad(g, p, k, dW):
    g[k] = g.get(k, 0) + dW[:H]
    if k + "_x" in p:
        g[k + "_x"] = g.get(k + "_x", 0) + dW[H:]


def nce_within(Q, Kc, pos, allow):
    """InfoNCE restricted per row to allowed candidates (A9.2 I7). Returns loss, dQ, dK."""
    qn, qa = nrm(Q); kn, ka = nrm(Kc)
    S = np.where(allow, qn @ kn.T / TAU, -np.inf)
    S = S - S.max(1, keepdims=True)
    P = np.exp(S); P /= P.sum(1, keepdims=True)
    pp = np.where(pos, P, 0); ps = pp.sum(1, keepdims=True) + 1e-30
    loss = -np.log(ps).mean()
    dS = (P - pp / ps) / len(Q)
    dqn = dS @ kn / TAU; dkn = dS.T @ qn / TAU
    return float(loss), dnrm(dqn, qn, qa), dnrm(dkn, kn, ka)


class Onto2:
    def __init__(self, r, lex, cfg, seed, teacher=None):
        self.r, self.lex, self.cfg = r, lex, cfg
        self.rng = np.random.default_rng(seed)
        self.teacher = teacher
        self.frozen = cfg.get("frozen", False)

    # ---- encoders ----------------------------------------------------------------------------
    def trunk(self, sents, types=None, scaffold_p=0.0, zero=None, proj=None):
        sc = (self.rng.random(len(sents)) < scaffold_p) if (scaffold_p and types is not None) else None
        return Trunk2(self.r, sents, self.cfg, types if sc is not None else None, sc, zero=zero, proj=proj)

    def words_alone(self, wids, rho=0.0, proj=None):
        lx = self.lex
        tr = self.trunk([[lx.words[w]] for w in wids], [[lx.wtypes[w][0]] for w in wids], rho, proj=proj)
        return tr

    def zh(self, tr, idx, k="Wz"):
        b = {"Wz": "bz", "Wl": "bl", "Wd": "bd", "Wm": "bm"}[k]
        return tr.h[idx] @ head_w(self.r.p, k) + self.r.p[b]

    def zdef(self, tr):
        return tr.pooled() @ head_w(self.r.p, "Wd") + self.r.p["bd"]

    def back_h(self, tr, idx, dZ, g, k="Wz"):
        p = self.r.p; b = {"Wz": "bz", "Wl": "bl", "Wd": "bd", "Wm": "bm"}[k]
        head_grad(g, p, k, tr.h[idx].T @ dZ)
        g[b] = g.get(b, 0) + dZ.sum(0)
        dh = np.zeros_like(tr.h); np.add.at(dh, idx, dZ @ head_w(p, k).T)
        return dh

    def back_def(self, tr, dZ, g):
        p = self.r.p; P = tr.pooled()
        head_grad(g, p, "Wd", P.T @ dZ); g["bd"] = g.get("bd", 0) + dZ.sum(0)
        return ((dZ @ head_w(p, "Wd").T) / tr.lens[:, None])[tr.sid]

    def type_loss(self, tr, sets, w, g):
        p = self.r.p
        logits = tr.h @ head_w(p, "Wy") + p["by"]
        loss, dl = softmax_ce(logits, sets); dl = dl * w
        head_grad(g, p, "Wy", tr.h.T @ dl); g["by"] = g.get("by", 0) + dl.sum(0)
        return loss, dl @ head_w(p, "Wy").T

    def bw(self, tr, dh, g):
        tr.backward(dh, g, frozen=self.frozen)

    # ---- concept representations (I2 routes) ------------------------------------------------------
    def concept_reps(self, cs, rho, routes=None):
        """Encode concepts. route 'def' (definition), 'word' (an in-vocabulary lemma alone),
        'tok' (a sense-tagged SemCor train occurrence). Held-out concepts never use 'def'.
        Returns Z (n x 64) and a closure that backpropagates dZ."""
        lx = self.lex
        n = len(cs)
        routes = routes or ["def"] * n
        rt = []
        for c, ro in zip(cs, routes):
            if c in lx.HD and ro == "def":
                ro = "word" if lx.lemmas[c] else "tok"
            if ro == "tok" and not lx.tok_of.get(c):
                ro = "def" if c not in lx.HD else "word"
            if ro == "word" and not lx.lemmas[c]:
                ro = "def"
            rt.append(ro)
        Zs = np.zeros((n, Z)); parts = []
        di = [i for i in range(n) if rt[i] == "def"]
        if di:
            tr = self.trunk([lx.defs[cs[i]] for i in di], [lx.dtypes[cs[i]] for i in di], rho)
            Zs[di] = self.zdef(tr); parts.append(("def", di, tr, None))
        wi = [i for i in range(n) if rt[i] == "word"]
        if wi:
            ws = [lx.lemmas[cs[i]][int(self.rng.integers(len(lx.lemmas[cs[i]])))] for i in wi]
            tr = self.words_alone(ws, rho)
            Zs[wi] = self.zh(tr, np.arange(len(wi))); parts.append(("word", wi, tr, np.arange(len(wi))))
        ti = [i for i in range(n) if rt[i] == "tok"]
        if ti:
            occ = [lx.tok_of[cs[i]][int(self.rng.integers(len(lx.tok_of[cs[i]])))] for i in ti]
            sents = [lx.semtr[s]["tokens"] for s, _ in occ]; types = [lx.semtr[s]["types"] for s, _ in occ]
            tr = self.trunk(sents, types, rho)
            idx = np.array([tr.starts[k] + occ[k][1] for k in range(len(ti))])
            Zs[ti] = self.zh(tr, idx); parts.append(("tok", ti, tr, idx))

        def back(dZ, g):
            for kind, ii, tr, idx in parts:
                if kind == "def":
                    self.bw(tr, self.back_def(tr, dZ[ii], g), g)
                else:
                    self.bw(tr, self.back_h(tr, idx, dZ[ii], g), g)
        return Zs, back, rt

    # ---- relation scoring ---------------------------------------------------------------------
    def rel_score(self, rel, An, Bn):
        p = self.r.p
        if "U_" + rel in p:
            return ((An @ p["U_" + rel]) * (Bn @ p["V_" + rel])).sum(1) * 5.0
        Rm = p["R"] if rel == "isa" else p["R_" + rel]
        return ((An @ Rm) * Bn).sum(1) * 5.0

    def rel_back(self, rel, An, Bn, ds, g):
        """ds: dL/dscore (already includes the x5). Returns dAn, dBn."""
        p = self.r.p
        if "U_" + rel in p:
            U, V = p["U_" + rel], p["V_" + rel]
            a, b = An @ U, Bn @ V
            g["U_" + rel] = g.get("U_" + rel, 0) + (An * ds[:, None]).T @ b * 5.0
            g["V_" + rel] = g.get("V_" + rel, 0) + (Bn * ds[:, None]).T @ a * 5.0
            return ds[:, None] * (b @ U.T) * 5.0, ds[:, None] * (a @ V.T) * 5.0
        k = "R" if rel == "isa" else "R_" + rel
        Rm = p[k]
        g[k] = g.get(k, 0) + (An * ds[:, None]).T @ Bn * 5.0
        return ds[:, None] * (Bn @ Rm.T) * 5.0, ds[:, None] * (An @ Rm) * 5.0

    # ---- objectives ---------------------------------------------------------------------------
    def obj_type_id(self, g, w_type, w_id, rho, n=64):
        lx, rng = self.lex, self.rng
        sents, types = [], []
        for i in rng.choice(lx.defd_train, n // 2, replace=False):
            sents.append(lx.defs[i]); types.append(lx.dtypes[i])
        for j in rng.choice(len(lx.tr["contexts"]), n // 2, replace=False):
            t = lx.tr["contexts"][j]["tokens"]; sents.append(t); types.append(lx.ctype(t))
        tr = self.trunk(sents, types, rho)
        loss, dh = 0.0, np.zeros_like(tr.h)
        if w_type:
            l1, d1 = self.type_loss(tr, [[t] for s in types for t in s], w_type, g); loss += w_type * l1; dh += d1
        wids = rng.choice(len(lx.words), n, replace=False)
        trw = self.words_alone(wids, rho)
        dhw = np.zeros_like(trw.h)
        if w_type:
            l2, d2 = self.type_loss(trw, [lx.wtypes[w] for w in wids], w_type, g); loss += w_type * l2; dhw += d2
        if w_id:
            toks = [t for s in sents for t in s]
            occ = [i for i, t in enumerate(toks) if t in lx.wi]
            occ = list(rng.choice(occ, min(n, len(occ)), replace=False))
            ow = [lx.wi[toks[i]] for i in occ]
            uw = sorted(set(ow)); trc = self.words_alone(uw, rho)
            hk = "Wl" if self.cfg.get("factor") else "Wz"
            Zq = self.zh(tr, occ, hk)
            if self.cfg.get("ctx") == "semcor" and not self.cfg.get("factor"):
                # I1: identify the word, but accept any of its senses: candidates are the words'
                # isolated representations plus the sense concepts; positives the word and its senses
                Zc = self.zh(trc, np.arange(len(uw)), hk)
                sc = sorted({c for u in uw for c in lx.senses[u] if c not in lx.HD})
                trs = self.trunk([lx.defs[c] for c in sc], [lx.dtypes[c] for c in sc], rho) if sc else None
                Zs = self.zdef(trs) if sc else np.zeros((0, Z))
                K_ = np.vstack([Zc, Zs])
                pos = np.array([[u == o for u in uw] + [c in lx.senses[o] for c in sc] for o in ow])
                l3, dQ, dK = nce(Zq, K_, pos)
                if sc:
                    self.bw(trs, self.back_def(trs, w_id * dK[len(uw):], g), g)
                dK = dK[:len(uw)]
            else:
                Zc = self.zh(trc, np.arange(len(uw)), hk)
                pos = np.array([[u == o for u in uw] for o in ow])
                l3, dQ, dK = nce(Zq, Zc, pos)
            loss += w_id * l3
            dh += self.back_h(tr, occ, w_id * dQ, g, hk)
            self.bw(trc, self.back_h(trc, np.arange(len(uw)), w_id * dK, g, hk), g)
        self.bw(tr, dh, g); self.bw(trw, dhw, g)
        return loss

    def obj_orth(self, g, lam):
        """I5: lam * ||Wl^T Wz||_F^2 / (||Wl||_F^2 ||Wz||_F^2) on the shared trunk rows."""
        p = self.r.p
        A, B = p["Wl"], p["Wz"]
        M = A.T @ B; na, nb = (A ** 2).sum(), (B ** 2).sum()
        f = (M ** 2).sum(); L_ = f / (na * nb)
        dA = 2 * B @ M.T / (na * nb) - 2 * A * f / (na ** 2 * nb)
        dB = 2 * A @ M / (na * nb) - 2 * B * f / (na * nb ** 2)
        g["Wl"] = g.get("Wl", 0) + lam * dA; g["Wz"] = g.get("Wz", 0) + lam * dB
        return lam * L_

    def obj_def(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        cs = list(rng.choice(lx.defd_train, n, replace=False))
        tr = self.trunk([lx.defs[c] for c in cs], [lx.dtypes[c] for c in cs], rho)
        Zd = self.zdef(tr)
        uw = sorted({w_ for c in cs for w_ in lx.lemmas[c]})
        trw = self.words_alone(uw, rho); Zw = self.zh(trw, np.arange(len(uw)))
        pos = np.array([[(w_, c) in lx.word_concept_lemma for w_ in uw] for c in cs])
        l1, dD1, dW1 = nce(Zd, Zw, pos); l2, dW2, dD2 = nce(Zw, Zd, pos.T)
        self.bw(tr, self.back_def(tr, w * (dD1 + dD2), g), g)
        self.bw(trw, self.back_h(trw, np.arange(len(uw)), w * (dW1 + dW2), g), g)
        return w * (l1 + l2)

    def obj_syn(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        S = lx.tr["synonyms"]
        pr = [S[i] for i in rng.choice(len(S), n, replace=False)]
        a = [lx.wi[x[0]] for x in pr]; b = [lx.wi[x[1]] for x in pr]
        uw = sorted(set(a) | set(b)); ix = {u: i for i, u in enumerate(uw)}
        trw = self.words_alone(uw, rho); Zw = self.zh(trw, np.arange(len(uw)))
        Qa = Zw[[ix[x] for x in a]]
        pos = np.array([[(x, c) in lx.synset_pairs for c in uw] for x in a])
        pos[np.arange(len(a)), [ix[y] for y in b]] = True
        loss, dQ, dK = 0.0, np.zeros_like(Qa), np.zeros_like(Zw)
        for qi in range(len(a)):
            keep = np.array([c != a[qi] for c in uw])
            l, dq, dk = nce(Qa[qi:qi + 1], Zw[keep], pos[qi:qi + 1, keep])
            loss += l / len(a); dQ[qi] += dq[0] / len(a); dK[keep] += dk / len(a)
        dZ = dK.copy(); np.add.at(dZ, [ix[x] for x in a], dQ)
        self.bw(trw, self.back_h(trw, np.arange(len(uw)), w * dZ, g), g)
        return w * loss

    def obj_eq(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        P = lx.tr["paraphrases"]
        items = [P[i] for i in rng.choice(len(P), min(n, len(P)), replace=False)]
        cs = [lx.ci[x["concept"]] for x in items]
        tra = self.trunk([x["tokens"] for x in items], [lx.dtypes[c] for c in cs], rho)
        trb = self.trunk([lx.defs[c] for c in cs], [lx.dtypes[c] for c in cs], rho)
        Za, Zb = self.zdef(tra), self.zdef(trb)
        pos = np.eye(len(cs), dtype=bool)
        l1, dA1, dB1 = nce(Za, Zb, pos); l2, dB2, dA2 = nce(Zb, Za, pos)
        self.bw(tra, self.back_def(tra, w * (dA1 + dA2), g), g)
        self.bw(trb, self.back_def(trb, w * (dB1 + dB2), g), g)
        return w * (l1 + l2)

    def obj_sense(self, g, w, rho, n=64):
        lx, rng = self.lex, self.rng
        if self.cfg.get("ctx") == "semcor" and self.cfg.get("sbal"):     # A9.2 sense-balanced sampling
            if not hasattr(lx, "_sbal"):
                ix = {}
                for si, s in enumerate(lx.semtr):
                    for t in s["targets"]:
                        if t["concept"] not in lx.HD and len(lx.senses_nh[lx.wi[t["word"]]]) >= 2:
                            ix.setdefault(t["word"], {}).setdefault(t["concept"], []).append((si, t["pos"]))
                lx._sbal = (sorted(ix), ix)
            ws, ix = lx._sbal
            items = []
            for _ in range(n):
                wd = ws[int(rng.integers(len(ws)))]; cs = sorted(ix[wd]); c = cs[int(rng.integers(len(cs)))]
                si, ps = ix[wd][c][int(rng.integers(len(ix[wd][c])))]; s = lx.semtr[si]
                items.append({"tokens": s["tokens"], "types": s["types"], "pos": ps, "word": wd, "concept": c})
            types = [x["types"] for x in items]
        elif self.cfg.get("ctx") == "semcor":
            items = []
            while len(items) < n:
                s = lx.semtr[int(rng.integers(len(lx.semtr)))]
                ts = [t for t in s["targets"] if t["concept"] not in lx.HD and len(lx.senses_nh[lx.wi[t["word"]]]) >= 2]
                if ts:
                    t = ts[int(rng.integers(len(ts)))]
                    items.append({"tokens": s["tokens"], "types": s["types"], "pos": t["pos"], "word": t["word"], "concept": t["concept"]})
            types = [x["types"] for x in items]
        else:
            Cx = [x for x in lx.tr["contexts"]]
            items = [Cx[i] for i in rng.choice(len(Cx), min(n, len(Cx)), replace=False)]
            types = [lx.ctype(x["tokens"]) for x in items]
        tr = self.trunk([x["tokens"] for x in items], types, rho)
        idx = [tr.starts[i] + x["pos"] for i, x in enumerate(items)]
        Zq = self.zh(tr, idx)
        cand = sorted({c for x in items for c in lx.senses_nh[lx.wi[x["word"]]]} | {lx.ci[x["concept"]] for x in items})
        trc = self.trunk([lx.defs[c] for c in cand], [lx.dtypes[c] for c in cand], rho)
        Zc = self.zdef(trc)
        pos = np.array([[c == lx.ci[x["concept"]] for c in cand] for x in items])
        loss, dQ, dK = nce(Zq, Zc, pos)
        if self.cfg.get("wsense"):                                         # A9.2 I7: within-word contrast
            allow = np.array([[c in lx.senses_nh[lx.wi[x["word"]]] or c == lx.ci[x["concept"]] for c in cand] for x in items])
            l2, dQ2, dK2 = nce_within(Zq, Zc, pos, allow)
            loss, dQ, dK = loss + l2, dQ + dQ2, dK + dK2
        self.bw(tr, self.back_h(tr, idx, w * dQ, g), g)
        self.bw(trc, self.back_def(trc, w * dK, g), g)
        return w * loss

    def obj_rel(self, g, w, rho, rel="isa", n=64):
        """Logistic relation objective. Negatives: reversed (asymmetric relations), two random
        partners, and for I2 a sense-confound partner: the parent of another sense of a word."""
        lx, rng = self.lex, self.rng
        facts = lx.rel_train[rel]
        if not facts:
            return 0.0
        conc = self.cfg.get("rel") == "concept"
        fs = [facts[i] for i in rng.choice(len(facts), min(n, len(facts)), replace=False)]
        m = len(fs)
        A = [a for a, b in fs]; B = [b for a, b in fs]
        rnd = list(rng.choice(len(lx.concepts), 2 * m))
        cs = A + B + rnd
        if conc:
            rA = list(rng.choice(["def", "word", "tok"], m, p=[0.4, 0.3, 0.3]))
            rB = list(rng.choice(["def", "word"], m, p=[0.6, 0.4]))
            routes = rA + rB + ["def"] * (2 * m)
        else:
            routes = ["def"] * len(cs)
        conf = []
        if conc and rel == "isa":
            for a in A:
                alts = [p_ for w_ in lx.lemmas[a] for s in lx.senses[w_] if s != a for p_ in lx.parents.get(s, ()) if p_ not in lx.parents.get(a, ())]
                conf.append(alts[int(rng.integers(len(alts)))] if alts else None)
            ci = [i for i, c in enumerate(conf) if c is not None]
            cs = cs + [conf[i] for i in ci]; routes = routes + ["def"] * len(ci)
        else:
            ci = []
        Zall, back, _ = self.concept_reps(cs, rho, routes)
        Zn, Za = nrm(Zall)
        I = np.arange(m)
        pairs = [(i, m + i, 1.0) for i in I] + [(i, 2 * m + i, 0.0) for i in I] + [(i, 3 * m + i, 0.0) for i in I]
        if rel != "ant":
            pairs += [(m + i, i, 0.0) for i in I]
        pairs += [(i, 4 * m + k, 0.0) for k, i in enumerate(ci)]
        a_ = np.array([x[0] for x in pairs]); b_ = np.array([x[1] for x in pairs]); y = np.array([x[2] for x in pairs])
        s = self.rel_score(rel, Zn[a_], Zn[b_]); sg = 1 / (1 + np.exp(-s))
        loss = float(-(y * np.log(sg + 1e-12) + (1 - y) * np.log(1 - sg + 1e-12)).mean())
        ds = (sg - y) / len(y) * w                # dL/dscore without the x5; rel_back applies it
        dA, dB = self.rel_back(rel, Zn[a_], Zn[b_], ds, g)
        dZn = np.zeros_like(Zn); np.add.at(dZn, a_, dA); np.add.at(dZn, b_, dB)
        back(dnrm(dZn, Zn, Za), g)
        return w * loss

    def obj_keep(self, g, w, rho, n=64):
        """I6: relational distillation of the b068 geometry (T1 words and T1 definitions)."""
        lx, rng, T = self.lex, self.rng, self.teacher
        loss = 0.0
        wi = rng.choice(len(T["w_idx"]), n, replace=False)
        trw = self.words_alone([T["w_idx"][i] for i in wi], rho)
        Zs = self.zh(trw, np.arange(n)); Zn, Za = nrm(Zs)
        St, Ss = T["Zw"][wi] @ T["Zw"][wi].T, Zn @ Zn.T
        d = Ss - St; loss += (d ** 2).mean()
        dZn = 4 * d @ Zn / d.size
        self.bw(trw, self.back_h(trw, np.arange(n), w * dnrm(dZn, Zn, Za), g), g)
        di = rng.choice(len(T["d_idx"]), n, replace=False)
        cs = [T["d_idx"][i] for i in di]
        tr = self.trunk([lx.defs[c] for c in cs], [lx.dtypes[c] for c in cs], rho)
        Zs = self.zdef(tr); Zn, Za = nrm(Zs)
        St, Ss = T["Zd"][di] @ T["Zd"][di].T, Zn @ Zn.T
        d = Ss - St; loss += (d ** 2).mean()
        dZn = 4 * d @ Zn / d.size
        self.bw(tr, self.back_def(tr, w * dnrm(dZn, Zn, Za), g), g)
        return w * loss

    def obj_conv(self, g, w, n=64):
        """Conventional control: masked-word prediction on the same text (headword: definition,
        WordNet contexts, SemCor sentences), no labels of any kind. The masked token's input is
        zeroed; its hidden state predicts the word's isolated representation (shared space)."""
        lx, rng = self.lex, self.rng
        sents = []
        for i in rng.choice(lx.defd_train, n // 4, replace=False):
            sents.append(list(lx.lemmas_tok[i]) + [":"] + list(lx.defs[i]))
        for j in rng.choice(len(lx.tr["contexts"]), n // 4, replace=False):
            sents.append(lx.tr["contexts"][j]["tokens"])
        for j in rng.choice(len(lx.semtr), n // 2, replace=False):
            sents.append(lx.semtr[j]["tokens"])
        flat = [t for s in sents for t in s]
        cand = [i for i, t in enumerate(flat) if t in lx.wi and lx.wtier[lx.wi[t]] != "closed"]
        occ = list(rng.choice(cand, min(n, len(cand)), replace=False))
        tr = self.trunk(sents, zero=occ)
        ow = [lx.wi[flat[i]] for i in occ]; uw = sorted(set(ow))
        trc = self.words_alone(uw)
        Zq = self.zh(tr, occ, "Wm"); Zc = self.zh(trc, np.arange(len(uw)))
        pos = np.array([[u == o for u in uw] for o in ow])
        l, dQ, dK = nce(Zq, Zc, pos)
        self.bw(tr, self.back_h(tr, occ, w * dQ, g, "Wm"), g)
        self.bw(trc, self.back_h(trc, np.arange(len(uw)), w * dK, g), g)
        return w * l


def replay_grad(r, batch, parent_keys):
    c = copy.deepcopy(r)
    for k in list(c.p):
        if k not in parent_keys:
            c.p.pop(k); c.opt["m"].pop(k, None); c.opt["v"].pop(k, None)
    c.step(batch, lr=0.0, value_aux=1.0)
    return c._last_grads
