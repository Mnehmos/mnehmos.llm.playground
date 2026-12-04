"""UNI01-ANLU Amendment 10: the concept-grounded autoregressive decoder D and its curriculum.

REGISTRATION_A10.md §1-2. D is a GRU that reads the trunk's representation of a prompt
(c = [mean(M); M[focus]], optionally additive attention over M) and the trunk's own lexical
embedding of the previous token, and predicts the next token against the trunk's lexical
embeddings of an output vocabulary (tied, open-vocabulary). Manual backprop, float64.
"""
import numpy as np
from onto import _feats

BOS, EOS, SEP = "<s>", "</s>", "<sep>"
ED = 48                    # lexical embedding width (E's columns)
DEC_KEYS = ("G_Wu", "G_Wszr", "G_Wsn", "G_b", "G_Wc0", "G_b0", "G_Wo", "G_bo", "G_beta", "G_Wa")


# ---- lexical embeddings from the trunk's E ------------------------------------------------------
class LexEmb:
    """e(t) = mean of E rows over t's hashed n-gram features (exactly as the trunk embeds a token)."""

    def __init__(self, encoder):
        self.enc = encoder

    def ids(self, toks):
        rows, cols, vals = [], [], []
        for i, t in enumerate(toks):
            f = _feats(t, self.enc)
            rows += [i] * len(f); cols += f; vals += [1.0 / len(f)] * len(f)
        return np.array(rows, int), np.array(cols, int), np.array(vals)

    def embed(self, E, toks, cache=None):
        A = cache if cache is not None else self.ids(toks)
        out = np.zeros((len(toks), E.shape[1]))
        np.add.at(out, A[0], A[2][:, None] * E[A[1]])
        return out


# ---- parameters ----------------------------------------------------------------------------
def insert_decoder(r, vocab_counts, Hd=128, Ht=128, cond="c", seed=1010, wo_scale=0.1):
    """Add D's parameters (idempotent). cond: 'c' pooled+focus conditioning, 'attn' c plus additive
    attention over the prompt memory, 'prefix' no trunk access (the prompt is a decoder prefix)."""
    if "G_Wu" in r.p:
        return []
    rng = np.random.default_rng(seed)
    Cd = 0 if cond == "prefix" else 2 * Ht
    Din = ED + Cd + (Ht if cond == "attn" else 0)

    def glorot(a, b):
        lim = np.sqrt(6.0 / (a + b)); return rng.uniform(-lim, lim, (a, b))
    add = {"G_Wu": glorot(Din, 3 * Hd), "G_Wszr": glorot(Hd, 2 * Hd), "G_Wsn": glorot(Hd, Hd),
           "G_b": np.concatenate([np.ones(Hd), np.zeros(2 * Hd)]),          # update-gate bias +1
           "G_Wo": glorot(Hd, ED) * wo_scale, "G_bo": np.zeros(ED)}   # A10.1: Wo starts near the prior
    if Cd:
        add["G_Wc0"] = glorot(Cd, Hd); add["G_b0"] = np.zeros(Hd)
    else:
        add["G_b0"] = np.zeros(Hd)
    if cond == "attn":
        add["G_Wa"] = glorot(Hd, Ht) * 0.1
    cnt = np.asarray(vocab_counts, float)
    add["G_beta"] = np.log((cnt + 1.0) / (cnt + 1.0).sum())                # unigram prior at b0
    for k, v in add.items():
        v = np.ascontiguousarray(v)
        r.p[k] = v; r.opt["m"][k] = np.zeros_like(v); r.opt["v"][k] = np.zeros_like(v)
    return sorted(add)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---- the decoder -----------------------------------------------------------------------------
class Decoder:
    def __init__(self, r, vocab, cond="c"):
        self.r, self.p, self.cond = r, r.p, cond
        self.vocab = vocab; self.vi = {t: i for i, t in enumerate(vocab)}
        self.le = LexEmb(r.encoder)
        self._vA = self.le.ids(vocab)
        self.Hd = r.p["G_Wsn"].shape[0]

    def eout(self):
        return self.le.embed(self.p["E"], self.vocab, self._vA)

    def emb(self, toks):
        return self.le.embed(self.p["E"], toks)

    # memory/conditioning from trunk states ----------------------------------------------------
    @staticmethod
    def condition(trh, starts, lens, focus):
        """c_b = [mean_j M_bj ; M_b,focus]; returns C and per-prompt memories (views)."""
        B = len(starts)
        mean = np.stack([trh[s:s + l].mean(0) for s, l in zip(starts, lens)])
        foc = trh[np.asarray(starts) + np.asarray(focus)]
        return np.hstack([mean, foc])

    @staticmethod
    def condition_back(dC, Ht, starts, lens, focus, T):
        dh = np.zeros((T, Ht))
        for b, (s, l, f) in enumerate(zip(starts, lens, focus)):
            dh[s:s + l] += dC[b, :Ht] / l
            dh[s + f] += dC[b, Ht:]
        return dh

    # teacher-forced forward / backward ----------------------------------------------------------
    def forward(self, C, Mpad, Mmask, inputs, targets, lossmask):
        """C: B x Cd (or None); Mpad: B x Tm x Ht (attn only); inputs: list of token lists (length
        L_b, starting with <s>); targets: list of vocab-id lists (same length); lossmask: list of
        0/1 lists. Returns mean CE over masked positions and a cache."""
        p, Hd = self.p, self.Hd
        B = len(inputs); L = max(len(x) for x in inputs)
        flat = [t for x in inputs for t in x]
        Xf = self.emb(flat); X = np.zeros((B, L, ED)); Y = np.zeros((B, L), int); Mk = np.zeros((B, L))
        i = 0
        for b, x in enumerate(inputs):
            n = len(x); X[b, :n] = Xf[i:i + n]; Y[b, :n] = targets[b]; Mk[b, :n] = lossmask[b]; i += n
        if C is not None:
            s = np.tanh(C @ p["G_Wc0"] + p["G_b0"])
        else:
            s = np.tanh(np.zeros((B, Hd)) + p["G_b0"])
        s0 = s
        cache = {"B": B, "L": L, "C": C, "s0": s0, "X": X, "steps": [], "Mpad": Mpad, "Mmask": Mmask}
        S = np.zeros((B, L, Hd))
        Wu, Wszr, Wsn, bg = p["G_Wu"], p["G_Wszr"], p["G_Wsn"], p["G_b"]
        for t in range(L):
            parts = [X[:, t]]
            if C is not None:
                parts.append(C)
            st = {"sp": s}
            if self.cond == "attn":
                q = s @ p["G_Wa"]                                         # B x Ht
                e = np.einsum("bjh,bh->bj", Mpad, q); e = np.where(Mmask > 0, e, -1e30)
                e = e - e.max(1, keepdims=True); a = np.exp(e) * (Mmask > 0); a /= a.sum(1, keepdims=True)
                ctx = np.einsum("bj,bjh->bh", a, Mpad)
                parts.append(ctx); st.update(q=q, a=a)
            u = np.hstack(parts)
            g = u @ Wu + bg
            zr = sig(g[:, :2 * Hd] + s @ Wszr)
            z, r_ = zr[:, :Hd], zr[:, Hd:]
            n = np.tanh(g[:, 2 * Hd:] + (r_ * s) @ Wsn)
            s = (1 - z) * n + z * s
            st.update(u=u, z=z, r=r_, n=n, s=s); cache["steps"].append(st); S[:, t] = s
        Eo = self.eout()
        sel = Mk.reshape(-1) > 0
        Sf = S.reshape(-1, Hd)[sel]
        O = Sf @ p["G_Wo"] + p["G_bo"]
        lg = O @ Eo.T + p["G_beta"]
        lg -= lg.max(1, keepdims=True); P = np.exp(lg); P /= P.sum(1, keepdims=True)
        yv = Y.reshape(-1)[sel]
        N = max(1, len(yv))
        loss = -np.log(P[np.arange(len(yv)), yv] + 1e-300).sum() / N
        cache.update(S=S, sel=sel, Sf=Sf, O=O, P=P, yv=yv, N=N, Eo=Eo)
        return float(loss), cache

    def backward(self, cache, g):
        """Accumulate decoder grads into g; return dC (B x Cd or None) and dMpad (attn) for the trunk."""
        p, Hd = self.p, self.Hd
        B, L = cache["B"], cache["L"]
        P, yv, N = cache["P"], cache["yv"], cache["N"]
        dlg = P.copy(); dlg[np.arange(len(yv)), yv] -= 1; dlg /= N
        acc = lambda k, v: g.__setitem__(k, g.get(k, 0) + v)
        acc("G_beta", dlg.sum(0))
        dO = dlg @ cache["Eo"]
        acc("G_Wo", cache["Sf"].T @ dO); acc("G_bo", dO.sum(0))
        dSf = dO @ p["G_Wo"].T
        dS = np.zeros((B * L, Hd)); dS[cache["sel"]] = dSf; dS = dS.reshape(B, L, Hd)
        Wu, Wszr, Wsn = p["G_Wu"], p["G_Wszr"], p["G_Wsn"]
        dWu = np.zeros_like(Wu); dWszr = np.zeros_like(Wszr); dWsn = np.zeros_like(Wsn); db = np.zeros(3 * Hd)
        C = cache["C"]; dC = np.zeros_like(C) if C is not None else None
        Mpad = cache["Mpad"]; dM = np.zeros_like(Mpad) if self.cond == "attn" else None
        dWa = np.zeros_like(p["G_Wa"]) if self.cond == "attn" else None
        ds = np.zeros((B, Hd))
        Cd = C.shape[1] if C is not None else 0
        for t in range(L - 1, -1, -1):
            st = cache["steps"][t]; sp, u, z, r_, n = st["sp"], st["u"], st["z"], st["r"], st["n"]
            ds = ds + dS[:, t]
            dz = ds * (sp - n); dn = ds * (1 - z); dsp = ds * z
            dan = dn * (1 - n * n)
            drs = dan @ Wsn.T; dWsn += (r_ * sp).T @ dan
            dr = drs * sp; dsp += drs * r_
            daz = dz * z * (1 - z); dar = dr * r_ * (1 - r_)
            dazr = np.hstack([daz, dar])
            dWszr += sp.T @ dazr; dsp += dazr @ Wszr.T
            dg = np.hstack([dazr, dan])
            dWu += u.T @ dg; db += dg.sum(0)
            du = dg @ Wu.T
            if C is not None:
                dC += du[:, ED:ED + Cd]
            if self.cond == "attn":
                dctx = du[:, ED + Cd:]
                a, q = st["a"], st["q"]
                da = np.einsum("bh,bjh->bj", dctx, Mpad)
                dM += a[:, :, None] * dctx[:, None, :]
                de = a * (da - (a * da).sum(1, keepdims=True))
                dq = np.einsum("bj,bjh->bh", de, Mpad)
                dM += de[:, :, None] * q[:, None, :]
                dWa += sp.T @ dq; dsp += dq @ p["G_Wa"].T
            ds = dsp
        s0 = cache["s0"]
        da0 = ds * (1 - s0 * s0)
        acc("G_b0", da0.sum(0))
        if C is not None:
            acc("G_Wc0", C.T @ da0); dC += da0 @ p["G_Wc0"].T
        acc("G_Wu", dWu); acc("G_Wszr", dWszr); acc("G_Wsn", dWsn); acc("G_b", db)
        if dWa is not None:
            acc("G_Wa", dWa)
        return dC, dM

    # free-running generation ---------------------------------------------------------------------
    def generate(self, C, Mpad=None, Mmask=None, prefixes=None, max_len=24, sample=False, rng=None, temp=1.0):
        """Greedy (or sampled) decoding from <s>. prefixes (G-noacc): token lists fed teacher-forced
        before free running ([<s>] + prompt + [<sep>])."""
        p, Hd = self.p, self.Hd
        B = C.shape[0] if C is not None else len(prefixes)
        s = np.tanh((C @ p["G_Wc0"] if C is not None else 0) + p["G_b0"]) * np.ones((B, 1))
        Eo = self.eout(); W = Eo @ p["G_Wo"].T          # V x Hd: fused output map
        bo = Eo @ p["G_bo"] + p["G_beta"]
        Wu, Wszr, Wsn, bg = p["G_Wu"], p["G_Wszr"], p["G_Wsn"], p["G_b"]

        def step(x, s):
            parts = [x]
            if C is not None:
                parts.append(C)
            if self.cond == "attn":
                q = s @ p["G_Wa"]
                e = np.einsum("bjh,bh->bj", Mpad, q); e = np.where(Mmask > 0, e, -1e30)
                e = e - e.max(1, keepdims=True); a = np.exp(e) * (Mmask > 0); a /= a.sum(1, keepdims=True)
                parts.append(np.einsum("bj,bjh->bh", a, Mpad))
            gg = np.hstack(parts) @ Wu + bg
            zr = sig(gg[:, :2 * Hd] + s @ Wszr); z, r_ = zr[:, :Hd], zr[:, Hd:]
            n = np.tanh(gg[:, 2 * Hd:] + (r_ * s) @ Wsn)
            return (1 - z) * n + z * s
        if prefixes is not None:
            Lp = max(len(x) for x in prefixes)
            for t in range(Lp):
                toks = [x[t] if t < len(x) else None for x in prefixes]
                xe = self.emb([tk or BOS for tk in toks])
                s_new = step(xe, s)
                live = np.array([tk is not None for tk in toks])[:, None]
                s = np.where(live, s_new, s)
            # the last prefix token (<sep>) has been consumed: s is the state before the response
            cur = None
        else:
            cur = [BOS] * B
        out = [[] for _ in range(B)]; done = np.zeros(B, bool)
        if cur is None:
            # predict the first response token from s directly
            pass
        for t in range(max_len):
            if cur is not None:
                s = step(self.emb(cur), s)
            lg = s @ W.T + bo
            if sample:
                lg = lg / temp; lg -= lg.max(1, keepdims=True); P = np.exp(lg); P /= P.sum(1, keepdims=True)
                nxt = [int(rng.choice(len(self.vocab), p=P[b])) for b in range(B)]
            else:
                nxt = list(lg.argmax(1))
            cur = []
            for b in range(B):
                tok = self.vocab[nxt[b]]
                if not done[b]:
                    if tok == EOS:
                        done[b] = True
                    else:
                        out[b].append(tok)
                cur.append(tok)
            if done.all():
                break
        return out, done


# ---- the full generative objective: prompt -> trunk -> decoder -> loss ----------------------------
def encode_prompts(o, items):
    """Trunk over prompts (no scaffold). Returns trunk, C, Mpad, Mmask."""
    tr = o.trunk([it["prompt"] for it in items])
    starts, lens, focus = tr.starts, tr.lens, [it["focus"] for it in items]
    C = Decoder.condition(tr.h, starts, lens, focus)
    Ht = tr.h.shape[1]; Tm = int(max(lens))
    Mpad = np.zeros((len(items), Tm, Ht)); Mmask = np.zeros((len(items), Tm))
    for b, (s, l) in enumerate(zip(starts, lens)):
        Mpad[b, :l] = tr.h[s:s + l]; Mmask[b, :l] = 1
    return tr, C, Mpad, Mmask


def seqs(dec, items):
    """Teacher-forced inputs/targets/loss masks. Conditioned: <s> resp -> resp </s>.
    Prefix (no trunk access): <s> prompt <sep> resp -> loss only on resp </s>."""
    ins, tgs, mks = [], [], []
    for it in items:
        resp = [t for t in it["resp"] if t in dec.vi] + [EOS]
        if dec.cond == "prefix":
            pre = [BOS] + list(it["prompt"]) + [SEP]
            seq = pre + resp[:-1]
            tg = [0] * (len(pre) - 1) + [dec.vi[t] for t in resp]
            mk = [0] * (len(pre) - 1) + [1] * len(resp)
        else:
            seq = [BOS] + resp[:-1]; tg = [dec.vi[t] for t in resp]; mk = [1] * len(resp)
        ins.append(seq); tgs.append(tg); mks.append(mk)
    return ins, tgs, mks


def gen_objective(o, dec, items, g, w=1.0, train_trunk=True):
    """Mean next-token CE on items; accumulates grads (scaled by w) for D and, through c / attention,
    for the trunk. Returns the loss."""
    ins, tgs, mks = seqs(dec, items)
    if dec.cond == "prefix":
        loss, cache = dec.forward(None, None, None, ins, tgs, mks)
        gd = {}
        dec.backward(cache, gd)
        for k, v in gd.items():
            g[k] = g.get(k, 0) + w * v
        return w * loss
    tr, C, Mpad, Mmask = encode_prompts(o, items)
    loss, cache = dec.forward(C, Mpad, Mmask, ins, tgs, mks)
    gd = {}
    dC, dM = dec.backward(cache, gd)
    for k, v in gd.items():
        g[k] = g.get(k, 0) + w * v
    if train_trunk:
        Ht = tr.h.shape[1]
        dh = Decoder.condition_back(dC, Ht, tr.starts, tr.lens, [it["focus"] for it in items], tr.T)
        if dM is not None:
            for b, (s, l) in enumerate(zip(tr.starts, tr.lens)):
                dh[s:s + l] += dM[b, :l]
        o.bw(tr, w * dh, g)
    return w * loss


def respond(o, dec, items, max_len=24, zero_c=False, swap=None, zero_focus=False, patch_focus=None):
    """Free-running greedy responses to dev items (no prefix of the answer is ever supplied).
    swap: permutation; item b is conditioned on item swap[b]'s c (substitution test)."""
    out = []
    for i in range(0, len(items), 128):
        chunk = items[i:i + 128]
        if dec.cond == "prefix":
            res, _ = dec.generate(None, prefixes=[[BOS] + list(it["prompt"]) + [SEP] for it in chunk], max_len=max_len)
        else:
            zero = None
            if zero_focus:
                st = np.concatenate([[0], np.cumsum([len(it["prompt"]) for it in chunk])[:-1]])
                zero = [int(s + it["focus"]) for s, it in zip(st, chunk)]
            tr = o.trunk([it["prompt"] for it in chunk], zero=zero)
            C = Decoder.condition(tr.h, tr.starts, tr.lens, [it["focus"] for it in chunk])
            Ht = tr.h.shape[1]; Tm = int(max(tr.lens))
            Mpad = np.zeros((len(chunk), Tm, Ht)); Mmask = np.zeros((len(chunk), Tm))
            for b, (s, l) in enumerate(zip(tr.starts, tr.lens)):
                Mpad[b, :l] = tr.h[s:s + l]; Mmask[b, :l] = 1
            out.append((C, Mpad, Mmask))
            continue
        out.append(res)
    if dec.cond == "prefix":
        return [r for res in out for r in res]
    # conditioned: assemble all, apply substitution / ablation, decode
    C = np.vstack([c for c, _, _ in out])
    Tm = max(m.shape[1] for _, m, _ in out); Ht = out[0][1].shape[2]
    Mpad = np.vstack([np.pad(m, ((0, 0), (0, Tm - m.shape[1]), (0, 0))) for _, m, _ in out])
    Mmask = np.vstack([np.pad(k, ((0, 0), (0, Tm - k.shape[1]))) for _, _, k in out])
    if swap is not None:
        C, Mpad, Mmask = C[swap], Mpad[swap], Mmask[swap]
    if patch_focus is not None:
        # A10.2 activation patching: only the concept word's trunk state (c's focus half and the
        # memory row at the focus position) comes from item patch_focus[b]; the rest of the prompt stays
        C, Mpad = C.copy(), Mpad.copy(); Hh = Mpad.shape[2]; src = np.asarray(patch_focus)
        fo = np.array([it["focus"] for it in items])
        C[:, Hh:] = C[src, Hh:]
        Mpad[np.arange(len(items)), fo] = Mpad[src, fo[src]]
    if zero_c:
        C = np.zeros_like(C); Mpad = np.zeros_like(Mpad)
    res = []
    for i in range(0, len(items), 128):
        r_, _ = dec.generate(C[i:i + 128], Mpad[i:i + 128], Mmask[i:i + 128], max_len=max_len)
        res += r_
    return res
