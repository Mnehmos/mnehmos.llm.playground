"""A11-amend-4: broad, balanced oracle separating conceptual access from lexical recall. REGISTRATION_A11.md.

    python a11_oracle3.py <label> <state.pkl>
Reads a state and never writes it. Output: results/a11/loc/<label>_o3.json
"""
import json, os, pickle, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import run_a11                                  # noqa: E402  (installs the WS-aware condition; WS off unless set)
import gen10                                    # noqa: E402
from a9lex import load_lex2                     # noqa: E402
from a10tasks import GenTasks                   # noqa: E402
from a10qual import FastJudge                   # noqa: E402
from a11_loc import Ladder, unit                # noqa: E402

CONDS = ("BASE", "SYN-full", "SYN-focus", "HYP-focus", "RAND-focus", "DONOR-focus")


def main():
    label, path = sys.argv[1], sys.argv[2]
    r, cs, _ = pickle.load(open(path, "rb"))
    run_a11.WS["p"] = r.p if "WS_q" in r.p else None
    lx = load_lex2(); lx.rel_sets(False); T = GenTasks(lx); J = FastJudge(lx)
    L = Ladder(r, cs, lx)
    W, C, mfs, taught = lx.words, lx.concepts, T.mfs, set(T.def_words)
    pos = lambda c: C[c].split(".")[-2]

    def syn(c, w):
        for v in lx.lemmas[c]:
            if v != w and mfs.get(v) == c:
                return v
        return None

    def hyp(c):
        for h in sorted(lx.parents.get(c, ())):
            for u in lx.lemmas[h]:
                if mfs.get(u) == h:
                    return u
        return None

    rng = np.random.default_rng(1108); rd = np.random.default_rng(1109); rr = np.random.default_rng(1112)
    by_pos = defaultdict(list)
    for v in sorted(taught):
        by_pos[pos(mfs[v])].append(v)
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
                zc = [z for z in by_pos[P] if mfs[z] not in lx.senses[w] and z != w]
                items.append(dict(w=w, g=g, d=d, senses=ss, v=syn(g, w), vd=syn(d, w), u=hyp(g),
                                  z=zc[rr.integers(len(zc))], mfs=(g == mfs[w])))
    n = len(items)
    print(f"items {n}, words {len({x['w'] for x in items})}", flush=True)

    def cdef(ws):
        out = []
        for i in range(0, len(ws), 256):
            tr = L.o.trunk([["define", W[w]] for w in ws[i:i + 256]])
            out.append(gen10.Decoder.condition(tr.h, tr.starts, tr.lens, [1] * len(ws[i:i + 256])))
        return np.vstack(out)

    Cw = cdef([x["w"] for x in items]); Ht = Cw.shape[1] // 2; nrm = np.linalg.norm(Cw[:, Ht:], axis=1, keepdims=True)

    def transplant(src):
        Cs = cdef(src); X = Cw.copy(); X[:, Ht:] = unit(Cs[:, Ht:]) * nrm; return X
    has_u = np.array([x["u"] is not None for x in items])
    outs = {"BASE": L.generate(Cw), "SYN-full": L.generate(cdef([x["v"] for x in items])),
            "SYN-focus": L.generate(transplant([x["v"] for x in items])),
            "HYP-focus": L.generate(transplant([x["u"] if x["u"] is not None else x["w"] for x in items])),
            "RAND-focus": L.generate(transplant([x["z"] for x in items])),
            "DONOR-focus": L.generate(transplant([x["vd"] for x in items]))}

    def strip(o, x, v):
        bad = {W[x["w"]], W[v]} | set(W[v].split("_"))
        return [t for t in o if t not in bad]

    def pick(toks, x):
        s = J.sims(toks, x["senses"])
        return int(np.argmax(s)) if s.max() > 0 else -1
    gi = np.array([x["senses"].index(x["g"]) for x in items]); di = np.array([x["senses"].index(x["d"]) for x in items])
    res = {"label": label, "n_items": n, "n_words": len({x["w"] for x in items}),
           "n_nonmfs_items": int(sum(not x["mfs"] for x in items)),
           "taught_syn_items": int(sum(x["v"] in taught for x in items)), "hyp_available": float(has_u.mean())}
    P_raw, P_str, S_don = {}, {}, {}
    for k in CONDS:
        vk = "vd" if k == "DONOR-focus" else "v"
        P_raw[k] = np.array([pick(o, x) for o, x in zip(outs[k], items)])
        P_str[k] = np.array([pick(strip(o, x, x[vk]), x) for o, x in zip(outs[k], items)])
    s_base_d = np.array([J.sims(strip(o, x, x["vd"]), [x["d"]])[0] for o, x in zip(outs["BASE"], items)])
    s_don_d = np.array([J.sims(strip(o, x, x["vd"]), [x["d"]])[0] for o, x in zip(outs["DONOR-focus"], items)])
    echo = np.array([W[x["v"]] in o for o, x in zip(outs["SYN-full"], items)])
    echo_f = np.array([W[x["v"]] in o for o, x in zip(outs["SYN-focus"], items)])
    str_alone = np.array([pick(W[x["v"]].split("_"), x) == gi[i] for i, x in enumerate(items)])

    words = np.array([x["w"] for x in items]); nonmfs = np.array([not x["mfs"] for x in items])
    tau = np.array([x["v"] in taught for x in items])

    def macro(vals, mask):
        ws = sorted(set(words[mask]))
        return np.array([vals[mask & (words == w)].mean() for w in ws]), ws

    br = np.random.default_rng(1110)

    def stat(a, b, mask):
        """Per-word macro means of a, b and the bootstrap CI of a - b over words."""
        A, ws = macro(a.astype(float), mask); B, _ = macro(b.astype(float), mask)
        if len(ws) == 0:
            return {"n_words": 0}
        dlt = A - B; bs = [dlt[br.integers(len(dlt), size=len(dlt))].mean() for _ in range(1000)]
        return {"n_words": len(ws), "a": float(A.mean()), "b": float(B.mean()), "diff": float(dlt.mean()),
                "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    hit = {k: P_str[k] == gi for k in CONDS}; hit_raw = {k: P_raw[k] == gi for k in CONDS}
    res["pick_gold_stripped_macro_nonmfs"] = {k: float(macro(hit[k].astype(float), nonmfs)[0].mean()) for k in CONDS}
    res["pick_gold_raw_macro_nonmfs"] = {k: float(macro(hit_raw[k].astype(float), nonmfs)[0].mean()) for k in CONDS}
    res["pick_gold_stripped_macro_all"] = {k: float(macro(hit[k].astype(float), np.ones(n, bool))[0].mean()) for k in CONDS}
    res["no_content_rate"] = {k: float((P_str[k] < 0).mean()) for k in CONDS}
    res["echo_rate_SYN-full"] = float(echo.mean()); res["echo_rate_SYN-focus"] = float(echo_f.mean())
    res["string_alone_judge_picks_gold"] = float(str_alone[nonmfs].mean())
    res["tests"] = {
        "SYN-focus_vs_BASE": stat(hit["SYN-focus"], hit["BASE"], nonmfs),
        "SYN-focus_vs_RAND": stat(hit["SYN-focus"], hit["RAND-focus"], nonmfs),
        "SYN-full_vs_BASE": stat(hit["SYN-full"], hit["BASE"], nonmfs),
        "untaught_SYN-focus_vs_BASE": stat(hit["SYN-focus"], hit["BASE"], nonmfs & ~tau),
        "untaught_SYN-focus_vs_RAND": stat(hit["SYN-focus"], hit["RAND-focus"], nonmfs & ~tau),
        "taught_SYN-focus_vs_BASE": stat(hit["SYN-focus"], hit["BASE"], nonmfs & tau),
        "untaught_SYN-full_vs_BASE": stat(hit["SYN-full"], hit["BASE"], nonmfs & ~tau),
        "HYP_vs_RAND": stat(hit["HYP-focus"], hit["RAND-focus"], nonmfs & has_u),
        "donor_follows_meaningful_vs_BASE_picks_donor": stat((P_str["DONOR-focus"] == di) & (s_don_d - s_base_d >= 0.05),
                                                             P_str["BASE"] == di, np.ones(n, bool)),
    }
    t = res["tests"]
    ok = lambda s: s.get("n_words", 0) > 0 and s["diff"] >= 0.05 and s["ci"][0] > 0
    un_n = t["untaught_SYN-focus_vs_BASE"].get("n_words", 0)
    if ok(t["SYN-focus_vs_BASE"]) and ok(t["SYN-focus_vs_RAND"]):
        if un_n < 30:
            v = "taught only, untaught undetermined"
        elif ok(t["untaught_SYN-focus_vs_BASE"]) and ok(t["untaught_SYN-focus_vs_RAND"]):
            v = "conceptually accessible"
        else:
            v = "lexical recall only"
    elif (ok(t["SYN-full_vs_BASE"]) or ok(t["taught_SYN-focus_vs_BASE"])) and un_n >= 30:
        v = "lexical recall only"
    else:
        v = "not accessible"
    res["verdict"] = v
    res["graded_access_HYP"] = bool(t["HYP_vs_RAND"].get("n_words", 0) > 0 and t["HYP_vs_RAND"]["diff"] > 0
                                    and t["HYP_vs_RAND"]["ci"][0] > 0)
    res["transfer_pass"] = ok(t["donor_follows_meaningful_vs_BASE_picks_donor"])
    sm = [i for i in range(n) if not items[i]["mfs"]][:14]
    res["samples"] = [f"{W[items[i]['w']]} gold={C[items[i]['g']]} v={W[items[i]['v']]} "
                      f"({'taught' if tau[i] else 'untaught'}) | BASE: {' '.join(outs['BASE'][i])} | "
                      f"SYN-focus: {' '.join(outs['SYN-focus'][i])} | SYN-full: {' '.join(outs['SYN-full'][i])} | "
                      f"RAND({W[items[i]['z']]}): {' '.join(outs['RAND-focus'][i])}" for i in sm]
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1), flush=True)
    for s in res["samples"]:
        print("  ", s)
    od = os.path.join(HERE, "results", "a11", "loc"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, f"{label}_o3.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
