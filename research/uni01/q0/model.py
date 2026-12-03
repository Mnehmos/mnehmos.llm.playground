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
        self.typed = False  # UNI01-Q1: role = slot x type factorization (see add_type_head)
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

    # ---- UNI01-Q1 type factor ---------------------------------------------------------
    VALUE_ROLES = (3, 4, 5, 6, 7)   # MUL ADD SUB REP ARG
    NAME_ROLES = (1, 2)             # NEW REF

    def add_type_head(self):
        """Function-preserving insertion: t = e.Wt + bt (value-vs-name evidence from the token
        alone). Role logits gain log(2 sigma(t)) on value roles and log(2 sigma(-t)) on name
        roles, both exactly 0 at insertion (Wt = 0, bt = 0). Digits carry programmed t = +20."""
        self.p["Wt"], self.p["bt"] = np.zeros((E, 1)), np.zeros(1)
        for k in ("Wt", "bt"):
            self.opt["m"][k], self.opt["v"][k] = np.zeros_like(self.p[k]), np.zeros_like(self.p[k])
        self.typed = True

    def add_kbit(self):
        """Function-preserving insertion of the K-membership input (one bit per context offset):
        W1 gains zero rows, Adam moments of existing rows are kept, new rows start at zero."""
        assert not self.kbit
        def grow(M):
            M = M.reshape(2 * K + 1, E, -1)
            return np.concatenate([M, np.zeros((2 * K + 1, 1, M.shape[2]))], 1).reshape((2 * K + 1) * (E + 1), -1)
        self.p["W1"] = grow(self.p["W1"])
        self.opt["m"]["W1"], self.opt["v"]["W1"] = grow(self.opt["m"]["W1"]), grow(self.opt["v"]["W1"])
        self.kbit, self.F = True, E + 1

    def add_value_identity_head(self):
        """Function-preserving insertion (Wve = 0): value logits gain e.Wve, a reading of a
        numeral's value from the token's own embedding, independent of context."""
        self.p["Wve"] = np.zeros((E, NV))
        self.opt["m"]["Wve"], self.opt["v"]["Wve"] = np.zeros((E, NV)), np.zeros((E, NV))

    OPERAND_ROLES = (2, 7)          # REF ARG: the operand slot of a computation request

    def add_operand_head(self):
        """UNI01-Q1 S08, function-preserving (Wo = 0, bo = 0): a relational factor o = h.Wo + bo,
        "this position fills the operand slot of a computation", added to the REF and ARG
        logits alike. Which of the two applies is left to the filler's type (compat table)."""
        self.p["Wo"], self.p["bo"] = np.zeros((H, 1)), np.zeros(1)
        for k in ("Wo", "bo"):
            self.opt["m"][k], self.opt["v"][k] = np.zeros_like(self.p[k]), np.zeros_like(self.p[k])

    def _operand(self, h):
        return (h @ self.p["Wo"] + self.p["bo"])[:, 0]

    def add_token_intent_head(self):
        """UNI01-Q1 S13, function-preserving (Wit = 0): intent logits gain, per class, the max over
        the sentence's tokens of h_t.Wit. A single decisive word (e.g. a verb) can then carry the
        intent instead of being averaged away by the mean-pooled head."""
        self.p["Wit"] = np.zeros((H, len(INTENTS)))
        self.opt["m"]["Wit"], self.opt["v"]["Wit"] = np.zeros_like(self.p["Wit"]), np.zeros_like(self.p["Wit"])

    def _tok_intent(self, h, sid, S):
        z = h @ self.p["Wit"]                       # (T, I)
        best = np.full((S, z.shape[1]), -np.inf); arg = np.zeros((S, z.shape[1]), int)
        for t in range(len(z)):
            m = z[t] > best[sid[t]]
            best[sid[t], m] = z[t, m]; arg[sid[t], m] = t
        return best, arg

    def _type(self, toks, e):
        t = (e[:, :E] @ self.p["Wt"] + self.p["bt"])[:, 0]
        digit = np.array([w.isdigit() for w in toks])
        return np.where(digit, 20.0, t), digit

    @staticmethod
    def _sig(x):
        return 1 / (1 + np.exp(-x))

    def _compat(self, t):
        c = np.zeros((len(t), len(ROLES)))
        sp, sn = self._sig(t), self._sig(-t)
        c[:, self.VALUE_ROLES] = np.log(2 * sp + 1e-300)[:, None]
        c[:, self.NAME_ROLES] = np.log(2 * sn + 1e-300)[:, None]
        return c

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

    def forward(self, sents, ctx_drop=0.0, id_drop=0.0):
        p = self.p
        toks, A, src, sid = self._batch(sents)
        e = A @ p["E"]
        if self.kbit:  # Amendment 1, arm I2/I3: "token currently names a procedure in K"
            kb = np.array([b for s in sents for b in s.get("known", [0] * len(s["tokens"]))], float)
            e = np.hstack([e, kb[:, None]])
        e_pad = np.vstack([e, np.zeros((1, e.shape[1]))])
        C = e_pad[src]                           # (T, 2K+1, F); index -1 -> zero row
        self._ctx_mask = None
        if ctx_drop or id_drop:  # UNI01-Q1 deconfounding
            # ctx_drop: blank neighbour inputs; id_drop: blank the centre token's lexical
            # embedding (its K bit is kept), so roles must also be readable from context
            mask = np.ones(C.shape)
            if ctx_drop:
                nb = (self.rng.random((len(toks), 2 * K + 1)) >= ctx_drop).astype(float)
                nb[:, K] = 1.0
                mask *= nb[:, :, None]
            if id_drop:
                mask[:, K, :E] *= (self.rng.random(len(toks)) >= id_drop)[:, None]
            C = C * mask
            self._ctx_mask = mask
        C = C.reshape(len(toks), -1)
        h = np.tanh(C @ p["W1"] + p["b1"])
        S = len(sents)
        cnt = np.bincount(sid, minlength=S)[:, None]
        pooled = np.zeros((S, H)); np.add.at(pooled, sid, h); pooled /= cnt
        roles = h @ p["Wr"] + p["br"]
        self._last_t = None
        if "Wo" in p:
            o = self._operand(h)
            roles[:, self.OPERAND_ROLES] += o[:, None]
        if self.typed:
            t, digit = self._type(toks, e)
            roles = roles + self._compat(t)
            self._last_t = (t, digit, e[:, :E])
        cache = (A, src, C, h, sid, cnt)
        vlog = h @ p["Wv"] + p["bv"]
        if "Wve" in p:
            vlog = vlog + e[:, :E] @ p["Wve"]
        self._last_e = e[:, :E]
        ilog = pooled @ p["Wi"] + p["bi"]
        self._tok_arg = None
        if "Wit" in p:
            ti, self._tok_arg = self._tok_intent(h, sid, S)
            ilog = ilog + ti
        return (roles, vlog, ilog), cache

    # ---- training ---------------------------------------------------------------------
    @staticmethod
    def _sm(z):
        z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

    def step(self, sents, lr=3e-3, train_only=None, type_aux=1.0, role_weight=None, roles_only=False, ctx_drop=0.0, id_drop=0.0, lr_mult=None, value_aux=0.0, operand_aux=0.0, pairs=None, pair_weight=0.0, pair_scale=1.0, terms=None, cot=None):
        (lr_, lv, li), (A, src, C, h, sid, cnt) = self.forward(sents, ctx_drop=ctx_drop, id_drop=id_drop)
        roles = np.array([r for s in sents for r in s["roles"]])
        vals = np.array([v for s in sents for v in s["values"]])
        toks = [t for s in sents for t in s["tokens"]]
        vmask = (vals >= 0) & (vals < NV) & np.array([not t.isdigit() for t in toks])
        vmask_id = vmask.copy()  # the identity path always sees the token, so it is always supervised
        if id_drop and self._ctx_mask is not None:
            # a value is not inferable when the token's identity was withheld: do not supervise it
            vmask &= self._ctx_mask[:, K, 0] > 0
        intents = np.array([s["intent"] for s in sents])
        T, S = len(roles), len(sents)

        pr = self._sm(lr_); pv = self._sm(lv); pi = self._sm(li)
        loss = (-np.log(pr[np.arange(T), roles] + 1e-12).mean()
                - np.log(pi[np.arange(S), intents] + 1e-12).mean())
        dr = pr.copy(); dr[np.arange(T), roles] -= 1; dr /= T
        if role_weight is not None:  # Q1 instrument: restrict the role loss to a token subset
            dr *= (role_weight * T / max(role_weight.sum(), 1))[:, None]
        dv = np.zeros_like(pv)
        if vmask.any():
            nv = vmask.sum()
            loss += -np.log(pv[vmask, vals[vmask]] + 1e-12).mean()
            dv[vmask] = pv[vmask]; dv[np.where(vmask)[0], vals[vmask]] -= 1; dv /= nv
        di = pi.copy(); di[np.arange(S), intents] -= 1; di /= S
        if roles_only:
            dv[:] = 0; di[:] = 0; type_aux = 0.0
        if cot is not None:  # UNI01-Q2 C2: vector-Jacobian product of the outputs with cotangent cot
            dr, dv, di = (np.array(c, float) for c in cot)
            type_aux = value_aux = pair_weight = 0.0
            vmask_id = np.zeros_like(vmask_id)
        if terms is not None:  # UNI01-Q2: restrict the objective to named terms (gradients only)
            if "role" not in terms: dr[:] = 0
            if "value" not in terms: dv[:] = 0
            if "intent" not in terms: di[:] = 0
            if "type" not in terms: type_aux = 0.0
            if "value_id" not in terms: value_aux = 0.0
            if "pair" not in terms: pair_weight = 0.0

        p, g = self.p, {}
        g["Wr"], g["br"] = h.T @ dr, dr.sum(0)
        g["Wv"], g["bv"] = h.T @ dv, dv.sum(0)
        dE_val = None
        if "Wve" in p:
            dve = dv.copy()
            if value_aux and vmask_id.any() and not roles_only:  # identity-only value loss
                zi = self._last_e @ p["Wve"]
                pz = self._sm(zi); n = vmask_id.sum()
                loss += value_aux * float(-np.log(pz[vmask_id, vals[vmask_id]] + 1e-12).mean())
                d = np.zeros_like(pz); d[vmask_id] = pz[vmask_id]
                d[np.where(vmask_id)[0], vals[vmask_id]] -= 1
                dve += value_aux * d / n
            g["Wve"] = self._last_e.T @ dve
            dE_val = dve @ p["Wve"].T
        pooled = np.zeros((S, H)); np.add.at(pooled, sid, h); pooled /= cnt
        g["Wi"], g["bi"] = pooled.T @ di, di.sum(0)
        dh = dr @ p["Wr"].T + dv @ p["Wv"].T + (di @ p["Wi"].T / cnt)[sid]
        if "Wit" in p:  # max-pooled token intent: gradient flows to the arg-max token per class
            g["Wit"] = np.zeros_like(p["Wit"])
            for s_ in range(S):
                for c in range(di.shape[1]):
                    t_ = self._tok_arg[s_, c]
                    g["Wit"][:, c] += h[t_] * di[s_, c]
                    dh[t_] += di[s_, c] * p["Wit"][:, c]
        if pairs and pair_weight and not roles_only:
            # S14 semantic convergence on mean-pooled states: for (i, j, k) with i~j paraphrases and
            # k a minimal meaning change of i, loss = softplus((d_ij - d_ik) / scale), d = |.|^2;
            # scale is a constant fixed per sprint (mean d_ik at the parent)
            P = np.array(pairs); a, b, c = P[:, 0], P[:, 1], P[:, 2]
            dij = ((pooled[a] - pooled[b]) ** 2).sum(1); dik = ((pooled[a] - pooled[c]) ** 2).sum(1)
            sc = pair_scale; u = (dij - dik) / sc
            loss += pair_weight * float(np.logaddexp(0, u).mean())
            w = pair_weight * self._sig(u) / (sc * len(P))
            dp = np.zeros_like(pooled)
            np.add.at(dp, a, (w[:, None] * 2 * ((pooled[a] - pooled[b]) - (pooled[a] - pooled[c]))))
            np.add.at(dp, b, -w[:, None] * 2 * (pooled[a] - pooled[b]))
            np.add.at(dp, c, w[:, None] * 2 * (pooled[a] - pooled[c]))
            dh = dh + (dp / cnt)[sid]
        if "Wo" in p:  # operand factor: role gradient plus optional relational auxiliary
            do = dr[:, self.OPERAND_ROLES].sum(1)
            if operand_aux and not roles_only:
                o = self._operand(h); so = self._sig(o); y = np.isin(roles, self.OPERAND_ROLES).astype(float)
                loss += operand_aux * float(-(y * np.log(so + 1e-12) + (1 - y) * np.log(1 - so + 1e-12)).mean())
                do = do + operand_aux * (so - y) / T
            g["Wo"], g["bo"] = h.T @ do[:, None], np.array([do.sum()])
            dh = dh + do[:, None] * p["Wo"][:, 0][None, :]
        dz = dh * (1 - h ** 2)
        g["W1"], g["b1"] = C.T @ dz, dz.sum(0)
        dC = (dz @ p["W1"].T).reshape(T, 2 * K + 1, self.F)
        if self._ctx_mask is not None:
            dC = dC * self._ctx_mask
        de = np.zeros((T + 1, self.F))
        np.add.at(de, src.reshape(-1), dC.reshape(-1, self.F))
        if self.typed:  # gradient through the type factor + auxiliary value-vs-name loss
            t, digit, e0 = self._last_t
            sp = self._sig(t)
            dt = (dr[:, self.VALUE_ROLES].sum(1) * (1 - sp) - dr[:, self.NAME_ROLES].sum(1) * sp)
            isval = np.isin(roles, self.VALUE_ROLES); isname = np.isin(roles, self.NAME_ROLES)
            m = (isval | isname) & ~digit
            if m.any():
                y = isval.astype(float)
                loss += type_aux * float(-(y * np.log(sp + 1e-12) + (1 - y) * np.log(1 - sp + 1e-12))[m].mean())
                dt = dt + type_aux * np.where(m, sp - y, 0) / m.sum()
            dt = np.where(digit, 0, dt)
            g["Wt"], g["bt"] = e0.T @ dt[:, None], np.array([dt.sum()])
            de[:T, :E] += dt[:, None] * p["Wt"][:, 0][None, :]
        if dE_val is not None:
            de[:T, :E] += dE_val
        g["E"] = A.T @ de[:T, :E]
        self._last_grads = g  # exposed for gradient checks and Q1 gradient-alignment instruments

        o = self.opt; o["t"] += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in (train_only or p):
            o["m"][k] = b1 * o["m"][k] + (1 - b1) * g[k]
            o["v"][k] = b2 * o["v"][k] + (1 - b2) * g[k] ** 2
            mh = o["m"][k] / (1 - b1 ** o["t"]); vh = o["v"][k] / (1 - b2 ** o["t"])
            p[k] -= lr * (lr_mult or {}).get(k, 1.0) * mh / (np.sqrt(vh) + eps)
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
