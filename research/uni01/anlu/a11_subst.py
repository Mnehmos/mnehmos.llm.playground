"""A11.9 (amend-8): computational substitutability of the sense component.  REGISTRATION_A11.md.

    python a11_subst.py <label> <state.pkl>
Reads a state and never writes it. Output: results/a11/subst/<label>.json
"""
import json, os, pickle, sys
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import run_a11                                  # noqa: E402
import gen10, s_sense                           # noqa: E402
from gen10 import BOS, EOS, sig                 # noqa: E402
from a9lex import load_lex2                     # noqa: E402
from a10tasks import GenTasks                   # noqa: E402
from a10qual import FastJudge                   # noqa: E402
from a11_loc import Ladder, unit                # noqa: E402

ALPHA2 = (0.25, 0.5, 0.75, 1.0); ALPHA3 = (0.5, 1.0, 2.0); KS = (1, 4, 16)


def generate(dec, C, S0, max_len=24):
    """Greedy decoding for the concat-conditioned decoder (cond 'c'), with an explicit initial state."""
    p, Hd = dec.p, dec.Hd; B = C.shape[0]; s = S0.copy()
    Eo = dec.eout(); W = Eo @ p["G_Wo"].T; bo = Eo @ p["G_bo"] + p["G_beta"]
    cur = [BOS] * B; out = [[] for _ in range(B)]; done = np.zeros(B, bool)
    for _ in range(max_len):
        gg = np.hstack([dec.emb(cur), C]) @ p["G_Wu"] + p["G_b"]
        zr = sig(gg[:, :2 * Hd] + s @ p["G_Wszr"]); z, r_ = zr[:, :Hd], zr[:, Hd:]
        s = (1 - z) * np.tanh(gg[:, 2 * Hd:] + (r_ * s) @ p["G_Wsn"]) + z * s
        nxt = (s @ W.T + bo).argmax(1); cur = []
        for b in range(B):
            tok = dec.vocab[nxt[b]]
            if not done[b]:
                if tok == EOS:
                    done[b] = True
                else:
                    out[b].append(tok)
            cur.append(tok)
        if done.all():
            break
    return out, done


def main():
    label, path = sys.argv[1], sys.argv[2]
    r, cs, _ = pickle.load(open(path, "rb"))
    run_a11.WS["p"] = r.p if "WS_q" in r.p else None
    assert cs["spec"]["cond"] == "c"
    lx = load_lex2(); lx.rel_sets(False); T = GenTasks(lx); J = FastJudge(lx)
    L = Ladder(r, cs, lx); dec = L.dec; p = r.p
    W, C, mfs = lx.words, lx.concepts, T.mfs
    pos = lambda c: C[c].split(".")[-2]

    def syn(c, w):
        for v in lx.lemmas[c]:
            if v != w and mfs.get(v) == c:
                return v
        return None
    # amend-4 P-wide population, same seeds
    rng = np.random.default_rng(1108); rd = np.random.default_rng(1109)
    items = []
    for w in range(len(W)):
        if w not in mfs:
            continue
        for P in sorted({pos(c) for c in lx.senses_nh[w]}):
            ss = [c for c in lx.senses_nh[w] if pos(c) == P and syn(c, w) is not None]
            if len(ss) < 2:
                continue
            if len(ss) > 4:
                ss = [ss[i] for i in sorted(rng.choice(len(ss), 4, replace=False))]
            for g in ss:
                d = [c for c in ss if c != g]; d = d[rd.integers(len(d))]
                items.append(dict(w=w, g=g, d=d, senses=ss, vd=syn(d, w)))
    n = len(items)

    def cdef(ws):
        out = []
        for i in range(0, len(ws), 256):
            tr = L.o.trunk([["define", W[w]] for w in ws[i:i + 256]])
            out.append(gen10.Decoder.condition(tr.h, tr.starts, tr.lens, [1] * len(ws[i:i + 256])))
        return np.vstack(out)
    s0f = lambda X: np.tanh(X @ p["G_Wc0"] + p["G_b0"])
    Cw = cdef([x["w"] for x in items]); Ht = Cw.shape[1] // 2; Fw = Cw[:, Ht:]; nrm = np.linalg.norm(Fw, axis=1, keepdims=True)
    Cd = cdef([x["vd"] for x in items]); Fd = unit(Cd[:, Ht:]) * nrm
    S0w = s0f(Cw)

    # sense centroids from S-1 memory sentences (R1 = focus half of c, and their s0)
    sets = s_sense.build(lx, np.random.default_rng(2026))
    mem_by = defaultdict(list)
    for s in sets:
        for c in s["senses"]:
            for x in s["mem"][c]:
                mem_by[lx.ci[c]].append(x)
    need = sorted({c for x in items for c in (x["g"], x["d"]) if C[c] in {cc for s in sets for cc in s["senses"]}})
    cen_f, cen_s, word_mem = {}, {}, defaultdict(list)
    for c in need:
        xs = mem_by[c]
        if len(xs) < 3:
            continue
        St = L.states(xs[:40], None)
        F = unit(St["h"]); cen_f[c] = F.mean(0); cen_s[c] = St["s0"].mean(0); word_mem[c] = (F, St["s0"])
    rr = np.random.default_rng(1113)

    def rand_like(D):
        R = rr.standard_normal(D.shape); return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12) * np.linalg.norm(D, axis=1, keepdims=True)

    def strip(o, x):
        bad = {W[x["w"]], W[x["vd"]]} | set(W[x["vd"]].split("_")); return [t for t in o if t not in bad]

    def pick(o, x):
        s = J.sims(o, x["senses"]); return int(np.argmax(s)) if s.max() > 0 else -1
    di = np.array([x["senses"].index(x["d"]) for x in items]); words = np.array([x["w"] for x in items])
    base_out, base_done = generate(dec, Cw, S0w)
    base_str = [strip(o, x) for o, x in zip(base_out, items)]
    base_sd = np.array([J.sims(o, [x["d"]])[0] for o, x in zip(base_str, items)])
    base_pk = np.array([pick(o, x) for o, x in zip(base_str, items)])

    def measure(outs, done):
        st = [strip(o, x) for o, x in zip(outs, items)]
        pk = np.array([pick(o, x) for o, x in zip(st, items)])
        sd = np.array([J.sims(o, [x["d"]])[0] for o, x in zip(st, items)])
        fol = (pk == di) & (sd - base_sd >= 0.05)
        wf = np.array([dn and (max(Counter(o).values()) <= 3 if o else True) for o, dn in zip(outs, done)])
        return {"follow": fol, "nocontent": pk < 0, "wellformed": wf, "pick_donor": pk == di}

    br = np.random.default_rng(1110)

    def macro(v, mask):
        ws = sorted(set(words[mask])); return np.array([v[mask & (words == w)].mean() for w in ws])

    def ci_diff(a, b, mask):
        A, B = macro(a.astype(float), mask), macro(b.astype(float), mask)
        if len(A) == 0:
            return {"n_words": 0}
        dl = A - B; bs = [dl[br.integers(len(dl), size=len(dl))].mean() for _ in range(1000)]
        return {"n_words": int(len(A)), "a": float(A.mean()), "b": float(B.mean()), "diff": float(dl.mean()),
                "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    base_m = measure(base_out, base_done)
    allm = np.ones(n, bool)
    res = {"label": label, "n_items": n, "n_words": int(len(set(words))), "base": {
        "pick_donor": float(macro((base_pk == di).astype(float), allm).mean()),
        "nocontent": float(base_m["nocontent"].mean()), "wellformed": float(base_m["wellformed"].mean())}, "edits": {}}

    def run_edit(name, Fe=None, Se=None, mask=None, Fr=None, Sr=None):
        mask = allm if mask is None else mask
        Ce = Cw.copy()
        if Fe is not None:
            Ce[:, Ht:] = Fe
        S0 = s0f(Ce) if Se is None else Se
        m = measure(*generate(dec, Ce, S0))
        e = {"n_items": int(mask.sum()),
             "follow_vs_base": ci_diff(m["follow"], base_pk == di, mask),
             "nocontent_rise": float(m["nocontent"][mask].mean() - base_m["nocontent"][mask].mean()),
             "wellformed": float(m["wellformed"][mask].mean())}
        if Fr is not None or Sr is not None:
            Cr = Cw.copy()
            if Fr is not None:
                Cr[:, Ht:] = Fr
            mr = measure(*generate(dec, Cr, s0f(Cr) if Sr is None else Sr))
            e["follow_vs_random"] = ci_diff(m["follow"], mr["follow"], mask)
            e["random_nocontent_rise"] = float(mr["nocontent"][mask].mean() - base_m["nocontent"][mask].mean())
        ok = lambda s: s.get("n_words", 0) > 0 and s["diff"] >= 0.05 and s["ci"][0] > 0
        e["substitutable"] = bool(ok(e["follow_vs_base"]) and ("follow_vs_random" not in e or ok(e["follow_vs_random"]))
                                  and e["nocontent_rise"] <= 0.05)
        res["edits"][name] = e
        fb = e["follow_vs_base"]
        print(name, e["n_items"], {k: round(v, 3) for k, v in fb.items() if k in ("a", "b", "diff")},
              [round(c, 3) for c in fb.get("ci", [])], "nc+", round(e["nocontent_rise"], 3), "sub", e["substitutable"], flush=True)
    # E0 input-level substitution (define v_d): full c from the model's own computation
    run_edit("E0_input", Fe=Cd[:, Ht:], Se=s0f(Cd))
    for a in ALPHA2:                                     # E1 (a=1) and E2: focus half of c (R3f)
        Fe = unit(Fw + a * (Fd - Fw)) * nrm
        run_edit(f"E2_R3f_a{a}", Fe=Fe, Fr=unit(Fw + rand_like(Fe - Fw)) * nrm)
    S0d = s0f(np.hstack([Cw[:, :Ht], Fd]))
    for a in ALPHA2:                                     # E1/E2 at R4: initial decoder state only, per-step c unchanged
        Se = S0w + a * (S0d - S0w)
        run_edit(f"E2_R4_a{a}", Se=Se, Sr=S0w + rand_like(Se - S0w))
    have = np.array([x["g"] in cen_f and x["d"] in cen_f for x in items]); res["n_items_with_centroids"] = int(have.sum())
    if have.sum() >= 10:
        Dg = np.zeros_like(Fw); Ds = np.zeros_like(S0w)
        for i, x in enumerate(items):
            if have[i]:
                Dg[i] = cen_f[x["d"]] - cen_f[x["g"]]; Ds[i] = cen_s[x["d"]] - cen_s[x["g"]]
        for a in ALPHA3:                                 # E3 mean-difference direction
            Fe = unit(unit(Fw) + a * Dg) * nrm
            run_edit(f"E3_R3f_a{a}", Fe=Fe, mask=have, Fr=unit(unit(Fw) + rand_like(a * Dg + 1e-12)) * nrm)
            Se = S0w + a * Ds
            run_edit(f"E3_R4_a{a}", Se=Se, mask=have, Sr=S0w + rand_like(a * Ds + 1e-12))
        for k in KS:                                     # E4 discriminant-subspace swap (LDA among the word's senses)
            Fe = Fw.copy(); Fr = Fw.copy(); keff = []
            for i, x in enumerate(items):
                if not have[i]:
                    continue
                cls = [c for c in x["senses"] if c in word_mem]
                Xs = [word_mem[c][0] for c in cls]; mu = np.vstack([X.mean(0) for X in Xs]); m0 = mu.mean(0)
                Sw = sum((X - X.mean(0)).T @ (X - X.mean(0)) for X in Xs); Sw += np.eye(Sw.shape[0]) * (1e-2 * np.trace(Sw) / Sw.shape[0] + 1e-6)
                Sb = sum(len(X) * np.outer(m - m0, m - m0) for X, m in zip(Xs, mu))
                ev, V = np.linalg.eig(np.linalg.solve(Sw, Sb)); o_ = np.argsort(-ev.real)
                kk = min(k, len(cls) - 1); keff.append(kk)
                Q, _ = np.linalg.qr(V[:, o_[:kk]].real); u = unit(Fw[i:i + 1])[0]
                new = u - Q @ (Q.T @ u) + Q @ (Q.T @ cen_f[x["d"]])
                Fe[i] = unit(new[None])[0] * nrm[i]
                Fr[i] = unit((u + rand_like((new - u)[None])[0])[None])[0] * nrm[i]      # norm-matched random displacement
            res[f"E4_k{k}_effective_k_mean"] = float(np.mean(keff)) if keff else 0.0
            run_edit(f"E4_R3f_k{k}", Fe=Fe, mask=have, Fr=Fr)
    res["any_internal_substitutable"] = any(v["substitutable"] for k, v in res["edits"].items() if not k.startswith("E0"))
    res["E0_substitutable"] = res["edits"]["E0_input"]["substitutable"]
    od = os.path.join(HERE, "results", "a11", "subst"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, f"{label}.json"), "w"), indent=1)
    print("any_internal_substitutable", res["any_internal_substitutable"], "E0", res["E0_substitutable"])


if __name__ == "__main__":
    main()
