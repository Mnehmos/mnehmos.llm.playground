"""Learned definition reader (origin: trained). numpy, manual backprop, Adam.

token -> mean of hashed character n-gram embeddings (D buckets)    [encoder="ngram"]
      or a single hashed whole-token embedding                       [encoder="id", control C-id]
context: concat of embeddings at offsets -K..K -> tanh MLP -> role / value heads
intent: mean-pooled hidden -> intent head
"""
import zlib
import numpy as np
from lang import ROLES, INTENTS

D, E, H, K = 2048, 48, 128, 3
NV = 11  # word values 0..10


def feats(tok, encoder):
    if encoder == "id":
        return [zlib.crc32(("W:" + tok).encode()) % D]
    t = "<" + tok + ">"
    grams = [t[i:i + n] for n in (1, 2, 3, 4) for i in range(len(t) - n + 1)]
    return [zlib.crc32(g.encode()) % D for g in grams]


class Reader:
    def __init__(self, seed, encoder="ngram", kbit=False):
        rng = np.random.default_rng(seed)
        self.encoder, self.kbit = encoder, kbit
        self.F = E + (1 if kbit else 0)  # per-position input width
        s = lambda *sh: (rng.standard_normal(sh) / np.sqrt(sh[0])).astype(np.float64)
        self.p = {"E": rng.standard_normal((D, E)) * 0.3,
                  "W1": s((2 * K + 1) * self.F, H), "b1": np.zeros(H),
                  "Wr": s(H, len(ROLES)), "br": np.zeros(len(ROLES)),
                  "Wv": s(H, NV), "bv": np.zeros(NV),
                  "Wi": s(H, len(INTENTS)), "bi": np.zeros(len(INTENTS))}
        self.opt = {"t": 0, "m": {k: np.zeros_like(v) for k, v in self.p.items()},
                    "v": {k: np.zeros_like(v) for k, v in self.p.items()}}
        self.rng = np.random.default_rng(seed + 1)
        self.updates = 0
        self.tokens_seen = 0

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # ---- forward ----------------------------------------------------------------------
    def _batch(self, sents):
        toks = [t for s in sents for t in s["tokens"]]
        T = len(toks)
        A = np.zeros((T, D))
        for i, t in enumerate(toks):
            f = feats(t, self.encoder)
            np.add.at(A[i], f, 1.0 / len(f))
        src = np.full((T, 2 * K + 1), -1)
        sent_id, i = np.zeros(T, int), 0
        for si, s in enumerate(sents):
            L = len(s["tokens"])
            for j in range(L):
                for o in range(-K, K + 1):
                    if 0 <= j + o < L:
                        src[i + j, o + K] = i + j + o
            sent_id[i:i + L] = si
            i += L
        return toks, A, src, sent_id

    def forward(self, sents):
        p = self.p
        toks, A, src, sid = self._batch(sents)
        e = A @ p["E"]
        if self.kbit:  # Amendment 1, arm I2/I3: "token currently names a procedure in K"
            kb = np.array([b for s in sents for b in s.get("known", [0] * len(s["tokens"]))], float)
            e = np.hstack([e, kb[:, None]])
        e_pad = np.vstack([e, np.zeros((1, e.shape[1]))])
        C = e_pad[src].reshape(len(toks), -1)   # index -1 -> zero row
        h = np.tanh(C @ p["W1"] + p["b1"])
        S = len(sents)
        cnt = np.bincount(sid, minlength=S)[:, None]
        pooled = np.zeros((S, H)); np.add.at(pooled, sid, h); pooled /= cnt
        cache = (A, src, C, h, sid, cnt)
        return (h @ p["Wr"] + p["br"], h @ p["Wv"] + p["bv"], pooled @ p["Wi"] + p["bi"]), cache

    # ---- training ---------------------------------------------------------------------
    @staticmethod
    def _sm(z):
        z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

    def step(self, sents, lr=3e-3):
        (lr_, lv, li), (A, src, C, h, sid, cnt) = self.forward(sents)
        roles = np.array([r for s in sents for r in s["roles"]])
        vals = np.array([v for s in sents for v in s["values"]])
        toks = [t for s in sents for t in s["tokens"]]
        vmask = (vals >= 0) & (vals < NV) & np.array([not t.isdigit() for t in toks])
        intents = np.array([s["intent"] for s in sents])
        T, S = len(roles), len(sents)

        pr = self._sm(lr_); pv = self._sm(lv); pi = self._sm(li)
        loss = (-np.log(pr[np.arange(T), roles] + 1e-12).mean()
                - np.log(pi[np.arange(S), intents] + 1e-12).mean())
        dr = pr.copy(); dr[np.arange(T), roles] -= 1; dr /= T
        dv = np.zeros_like(pv)
        if vmask.any():
            nv = vmask.sum()
            loss += -np.log(pv[vmask, vals[vmask]] + 1e-12).mean()
            dv[vmask] = pv[vmask]; dv[np.where(vmask)[0], vals[vmask]] -= 1; dv /= nv
        di = pi.copy(); di[np.arange(S), intents] -= 1; di /= S

        p, g = self.p, {}
        g["Wr"], g["br"] = h.T @ dr, dr.sum(0)
        g["Wv"], g["bv"] = h.T @ dv, dv.sum(0)
        pooled = np.zeros((S, H)); np.add.at(pooled, sid, h); pooled /= cnt
        g["Wi"], g["bi"] = pooled.T @ di, di.sum(0)
        dh = dr @ p["Wr"].T + dv @ p["Wv"].T + (di @ p["Wi"].T / cnt)[sid]
        dz = dh * (1 - h ** 2)
        g["W1"], g["b1"] = C.T @ dz, dz.sum(0)
        dC = (dz @ p["W1"].T).reshape(T, 2 * K + 1, self.F)
        de = np.zeros((T + 1, self.F))
        np.add.at(de, src.reshape(-1), dC.reshape(-1, self.F))
        g["E"] = A.T @ de[:T, :E]

        o = self.opt; o["t"] += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in p:
            o["m"][k] = b1 * o["m"][k] + (1 - b1) * g[k]
            o["v"][k] = b2 * o["v"][k] + (1 - b2) * g[k] ** 2
            mh = o["m"][k] / (1 - b1 ** o["t"]); vh = o["v"][k] / (1 - b2 ** o["t"])
            p[k] -= lr * mh / (np.sqrt(vh) + eps)
        self.updates += 1
        self.tokens_seen += T
        return float(loss)

    def macs_per_token(self):
        return (2 * K + 1) * self.F * H + H * (len(ROLES) + NV + len(INTENTS)) + 20 * E

    # ---- inference --------------------------------------------------------------------
    def read(self, sent_tokens, known=()):
        s = {"tokens": sent_tokens, "known": [int(t in known) for t in sent_tokens]}
        (lr_, lv, li), _ = self.forward([s])
        roles = [ROLES[i] for i in lr_.argmax(1)]
        vals = []
        for t, v in zip(sent_tokens, lv.argmax(1)):
            vals.append(int(t) if t.isdigit() else int(v))  # digits: programmed reader
        return INTENTS[int(li.argmax())], roles, vals
