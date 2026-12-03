"""UNI01-Q1 boundary instruments added by Amendment 5 (review of 281cf0e).

All functions are read-only with respect to the reader they measure (they work on copies or
on the forward pass only); `measure_extended` asserts this by digest in callers.

  cross-construction decoding   probes fitted on panel A constructions, tested on every panel,
                                and leave-one-construction-out (LOCO) within panel A
  counterfactual substitutions  identifiers (diagnose.py), values, verbs (adds<->subtracts),
                                knowledge membership (flip K bits of name tokens)
  causal ablation               disable each inserted component and re-measure episodes
  paraphrase geometry           S09: equivalent utterances vs minimal semantic changes
"""
import copy
import numpy as np

import diagnose as dg
from lang import ROLES, NUMW, INTENTS
from run import eval_panel

NAMEROLES = (1, 2)
VALROLES = (3, 4, 5, 6, 7)


# ---- construction identity ------------------------------------------------------------
def construction_key(s):
    """Frame identity: function words before the first name, the name's role, and the first
    token after it. Distinguishes every train/dev/test frame; insensitive to step contents."""
    toks, roles = s["tokens"], s["roles"]
    for i, r in enumerate(roles):
        if r in NAMEROLES:
            nxt = toks[i + 1] if i + 1 < len(toks) and roles[i + 1] == 0 else "<v>"
            return " ".join(toks[:i]) + f" [{ROLES[r]}] " + nxt
    return " ".join(toks[:3])


def _fit(X, y, classes=len(ROLES), iters=300, lam=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = (X - mu) / sd
    W = np.zeros((X.shape[1], classes)); b = np.zeros(classes)
    m = {"W": 0, "b": 0}; v = dict(m)
    Y = np.eye(classes)[y]
    for t in range(1, iters + 1):
        z = Xt @ W + b; z -= z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
        gW = Xt.T @ (P - Y) / len(Xt) + lam * W; gb = (P - Y).mean(0)
        for k, g in (("W", gW), ("b", gb)):
            m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
            u = 0.05 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            if k == "W": W -= u
            else: b -= u
    return lambda Z: ((Z - mu) / sd) @ W + b


def _acts(r, panel):
    S = dg.sents_of(panel)
    h, e, rl, vl, il = dg.run_reader(r, S)
    gold = np.array([x for s in S for x in s["roles"]])
    keys = np.array([construction_key(s) for s in S for _ in s["tokens"]])
    return S, h, e, rl, gold, keys


def cross_construction(r, panels, ref="A"):
    """Probe roles from h and from e, fitted on panel `ref` only, tested on every panel.
    Plus LOCO inside `ref`: each construction is held out in turn (token-weighted mean)."""
    acts = {p: _acts(r, panels[p]) for p in panels}
    _, hA, eA, _, gA, kA = acts[ref]
    fh, fe = _fit(hA, gA), _fit(eA, gA)
    out = {"fit_on": ref, "xcons_probe_h": {}, "xcons_probe_e": {}, "native": {}}
    for p, (_, h, e, rl, g, _) in acts.items():
        out["xcons_probe_h"][p] = round(float((fh(h).argmax(1) == g).mean()), 4)
        out["xcons_probe_e"][p] = round(float((fe(e).argmax(1) == g).mean()), 4)
        out["native"][p] = round(float((rl.argmax(1) == g).mean()), 4)
    ok = n = 0
    per = {}
    for k in sorted(set(kA)):
        te = kA == k
        if te.all() or len(set(gA[~te])) < len(set(gA)):
            continue   # holding this construction out would remove a role class entirely
        f = _fit(hA[~te], gA[~te])
        c = int((f(hA[te]).argmax(1) == gA[te]).sum())
        per[k] = round(c / int(te.sum()), 4); ok += c; n += int(te.sum())
    out["loco_probe_h"] = round(ok / max(n, 1), 4)
    out["loco_constructions"] = len(per)
    out["loco_worst"] = sorted(per.items(), key=lambda kv: kv[1])[:3]
    return out


# ---- counterfactual substitutions ----------------------------------------------------
def _read(r, S):
    _, _, rl, vl, il = dg.run_reader(r, S)
    return rl.argmax(1), vl.argmax(1), il.argmax(1)


def _per_sentence(S, pred):
    off, out = 0, []
    for s in S:
        L = len(s["tokens"]); out.append(pred[off:off + L]); off += L
    return out


def cf_membership(r, panel):
    """Flip the K-membership bit of every name token. Intent is a property of the utterance,
    not of the store: a request to forget an undefined name is still a request to forget.
    Reports intent and role invariance, and the intent confusion under the flip."""
    if not r.kbit:
        return None
    S = dg.sents_of(panel)
    S2 = [dict(s, known=[(1 - k) if ro in NAMEROLES else k for k, ro in zip(s["known"], s["roles"])]) for s in S]
    p1, _, i1 = _read(r, S); p2, _, i2 = _read(r, S2)
    rs1, rs2 = _per_sentence(S, p1), _per_sentence(S2, p2)
    conf = {}
    for a, b, s in zip(i1, i2, S):
        if a != b:
            key = f"{INTENTS[a]}->{INTENTS[b]}"; conf[key] = conf.get(key, 0) + 1
    by_intent = {}
    for it in range(len(INTENTS)):
        m = np.array([s["intent"] == it for s in S])
        if m.any():
            by_intent[INTENTS[it]] = round(float((i1[m] == i2[m]).mean()), 4)
    return {"intent_invariance": round(float((i1 == i2).mean()), 4),
            "intent_invariance_by_gold": by_intent,
            "role_invariance": round(float(np.mean([(a == b).all() for a, b in zip(rs1, rs2)])), 4),
            "intent_flips": dict(sorted(conf.items(), key=lambda kv: -kv[1])[:6])}


def cf_values(r, panel, rng=None):
    """Replace every number word in a value role with a different number word (same range
    for its role). Roles must be invariant; the read value must follow the substitution."""
    rng = rng or np.random.default_rng(1)
    S = dg.sents_of(panel); S2 = []
    for s in S:
        t2, v2 = list(s["tokens"]), list(s["values"])
        for i, (t, ro) in enumerate(zip(s["tokens"], s["roles"])):
            if ro in VALROLES and t in NUMW:
                lo, hi = (2, 6) if ro == 3 else (2, 4) if ro == 6 else (0, 10)
                k = int(rng.integers(lo, hi))
                if NUMW[k] == t:
                    k = lo + (k - lo + 1) % (hi - lo)
                t2[i], v2[i] = NUMW[k], k
        S2.append(dict(s, tokens=t2, values=v2))
    p1, _, _ = _read(r, S); p2, v2r, _ = _read(r, S2)
    gold_v = np.array([v for s in S2 for v in s["values"]])
    toks = [t for s in S2 for t in s["tokens"]]
    m = np.array([t in NUMW for t in toks]) & np.isin(np.array([x for s in S2 for x in s["roles"]]), VALROLES)
    rs1, rs2 = _per_sentence(S, p1), _per_sentence(S2, p2)
    return {"role_invariance": round(float(np.mean([(a == b).all() for a, b in zip(rs1, rs2)])), 4),
            "value_follows": round(float((v2r[m] == gold_v[m]).mean()), 4) if m.any() else None,
            "n_substituted": int(m.sum())}


def cf_verb(r, panel):
    """Meaning-changing minimal edit: adds<->subtracts (with to<->from). Exactly the operand's
    role should change ADD<->SUB; every other token's role must stay. Locality of change."""
    S = dg.sents_of(panel); S1, S2, idx = [], [], []
    for s in S:
        t = list(s["tokens"]); ro = list(s["roles"]); hit = []
        for i, w in enumerate(t):
            if w in ("adds", "subtracts") and i + 1 < len(t) and ro[i + 1] in (4, 5):
                hit.append(i)
        if not hit:
            continue
        t2, r2 = list(t), list(ro)
        for i in hit:
            add = t[i] == "adds"
            t2[i] = "subtracts" if add else "adds"
            r2[i + 1] = 5 if add else 4
            if i + 2 < len(t) and t[i + 2] in ("to", "from"):
                t2[i + 2] = "from" if add else "to"
        S1.append(s); S2.append(dict(s, tokens=t2, roles=r2)); idx.append(hit)
    if not S1:
        return None
    p1, _, _ = _read(r, S1); p2, _, _ = _read(r, S2)
    a, b = _per_sentence(S1, p1), _per_sentence(S2, p2)
    local = flipped = 0
    for x, y, s2, hit in zip(a, b, S2, idx):
        ops = [i + 1 for i in hit]
        others = [j for j in range(len(x)) if j not in ops]
        local += int((x[others] == y[others]).all())
        flipped += int(all(y[j] == s2["roles"][j] for j in ops))
    return {"sentences": len(S1), "operand_role_follows": round(flipped / len(S1), 4),
            "other_roles_unchanged": round(local / len(S1), 4)}


# ---- causal ablation of inserted components -------------------------------------------
def ablated(r, comp):
    c = copy.deepcopy(r)
    if comp == "kbit":
        F = c.F
        W = c.p["W1"].reshape(2 * dg.CTX + 1, F, -1).copy(); W[:, F - 1, :] = 0
        c.p["W1"] = W.reshape(-1, W.shape[2])
    elif comp == "type":
        c.typed = False
    elif comp == "value_identity":
        c.p["Wve"] = np.zeros_like(c.p["Wve"])
    return c


def causal_ablation(r, panels, comps=None):
    comps = comps or [c for c, ok in (("kbit", r.kbit), ("type", r.typed), ("value_identity", "Wve" in r.p)) if ok]
    out = {}
    for comp in comps:
        c = ablated(r, comp)
        out[comp] = {p: eval_panel(c, panels[p])[0]["correct"] for p in panels}
    return out


# ---- membership-decorrelated (counterfactual) training sentences ------------------------
def counterfactual_membership(sents, rng, p=0.5):
    """S07 curriculum: with probability p per sentence, flip the K bits of its name tokens.
    Labels are unchanged, so the bit stops predicting intent and role; applicability is
    left to the programmed V(I,B,K) in system.turn. Returns new dicts (inputs untouched)."""
    out = []
    for s in sents:
        if rng.random() < p:
            s = dict(s, known=[(1 - k) if ro in NAMEROLES else k for k, ro in zip(s["known"], s["roles"])])
        out.append(s)
    return out


# ---- S09 paraphrase geometry -------------------------------------------------------------
def paraphrase_geometry(r, n=150, seed=9):
    """Same definition (name, steps, step wording) rendered in 5 frames: 3 training frames and
    2 novel dev frames. Compared with minimal *meaning* changes in a fixed frame: another
    multiplier value, add<->subtract, another name. Representation C_θ = mean-pooled hidden
    state (what the intent head reads); functional C_θ = the compiled program.
    Reports mean cosine distances and the ratio d(paraphrase) / d(meaning change): < 1 means
    the geometry follows meaning more than surface form."""
    from lang import FRAMES, finish
    from episodes import Names, lexicon, affine_steps
    from system import State
    from suite import CFRAMES
    frames = list(FRAMES[("def", "train")]) + list(CFRAMES["dev"]["def"])
    names = Names(100, lexicon()); rng = np.random.default_rng(seed)

    def render(fi, name, steps, wseed):
        s = finish(frames[fi](np.random.default_rng(wseed), name, steps), "DEF")
        s["known"] = [0] * len(s["tokens"]); return s

    def other_mul(steps):
        out = []
        for op, v in steps:
            out.append((op, (v - 2 + 1) % 4 + 2) if op == "mul" else (op, v))
        return out

    def flip_op(steps):
        return [({"add": "sub", "sub": "add"}.get(op, op), v) for op, v in steps]

    groups = []
    for i in range(n):
        name, name2 = names.take("held", 2)
        while True:
            steps = affine_steps(rng, "A")
            if any(op == "mul" for op, _ in steps) and any(op in ("add", "sub") for op, _ in steps):
                break
        w = int(rng.integers(1 << 30))
        para = [render(f, name, steps, w) for f in range(len(frames))]
        change = {"value": render(0, name, other_mul(steps), w), "operation": render(0, name, flip_op(steps), w),
                  "name": render(0, name2, steps, w)}
        groups.append((para, change, steps))
    flat_s = [s for p, c, _ in groups for s in p + list(c.values())]
    h, _, rl, vl, _ = dg.run_reader(r, flat_s)
    pooled, prog, off = [], [], 0
    pr, pv = rl.argmax(1), vl.argmax(1)
    for s in flat_s:
        L = len(s["tokens"]); pooled.append(h[off:off + L].mean(0))
        roles = [ROLES[k] for k in pr[off:off + L]]
        vals = [int(t) if t.isdigit() else int(v) for t, v in zip(s["tokens"], pv[off:off + L])]
        prog.append(str(State.compile_steps(s["tokens"], roles, vals))); off += L
    pooled = np.array(pooled)
    unit = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    d = lambda a, b: 1 - float(unit[a] @ unit[b])
    k = len(frames) + 3
    dp_tt, dp_tn, dch = [], [], {"value": [], "operation": [], "name": []}
    func_tt = func_novel = 0
    for gi in range(n):
        base = gi * k
        for a in range(len(frames)):
            for b in range(a + 1, len(frames)):
                (dp_tt if b < 3 else dp_tn).append(d(base + a, base + b))
        for j, key in enumerate(("value", "operation", "name")):
            dch[key].append(d(base, base + len(frames) + j))
        func_tt += int(len({prog[base + f] for f in range(3)}) == 1)
        func_novel += int(all(prog[base + f] == prog[base] for f in range(3, len(frames))))
    mean = lambda x: round(float(np.mean(x)), 4)
    meaning = mean(dch["value"] + dch["operation"])
    return {"groups": n, "frames": len(frames),
            "d_paraphrase_train_train": mean(dp_tt), "d_paraphrase_train_novel": mean(dp_tn),
            "d_change_value": mean(dch["value"]), "d_change_operation": mean(dch["operation"]),
            "d_change_name": mean(dch["name"]),
            "ratio_paraphrase_over_meaning_train": round(mean(dp_tt) / meaning, 3),
            "ratio_paraphrase_over_meaning_novel": round(mean(dp_tn) / meaning, 3),
            "functional_equivalence_train_frames": round(func_tt / n, 4),
            "functional_equivalence_novel_frames": round(func_novel / n, 4)}


# ---- S14 training triples (training frames only) ------------------------------------------
def training_triples(rng, names, n):
    """n triples (i, j, k): i, j = the same definition in two different TRAINING frames (identical
    step wording), k = frame of i with a minimal meaning change (multiplier value or add<->sub).
    Only training frames and training vocabulary: no novel construction is ever trained."""
    from lang import FRAMES, finish
    from episodes import affine_steps
    frames = FRAMES[("def", "train")]
    sents, pairs = [], []
    for _ in range(n):
        name = names.take("train")[0]
        while True:
            steps = affine_steps(rng, "A")
            if any(op == "mul" for op, _ in steps):
                break
        a, b = rng.choice(len(frames), 2, replace=False)
        if rng.random() < 0.5 or not any(op in ("add", "sub") for op, _ in steps):
            ch = [(op, (v - 2 + 1) % 4 + 2) if op == "mul" else (op, v) for op, v in steps]
        else:
            ch = [({"add": "sub", "sub": "add"}.get(op, op), v) for op, v in steps]
        w = int(rng.integers(1 << 30))
        base = len(sents)
        for fi, st_ in ((a, steps), (b, steps), (a, ch)):
            s = finish(frames[int(fi)](np.random.default_rng(w), name, st_), "DEF")
            s["known"] = [0] * len(s["tokens"]); sents.append(s)
        pairs.append((base, base + 1, base + 2))
    return sents, pairs
