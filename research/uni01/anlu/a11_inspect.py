"""A11-amend-5: per-boundary inspection (read only).  REGISTRATION_A11.md.

    python a11_inspect.py <arm> [b ...]
For each boundary pickle .tmp/a11/<arm>/bN.pkl (all available if none given, skipping those already
inspected), records generated probes, an R1 centroid probe on a fixed contrast subsample (real / F-lex /
F-frame), workspace activity (ws arms), per-group parameter drift and Adam state, and the run's own grad
norms and causal battery. Output: results/a11/inspect/<arm>.json (one entry per boundary).
"""
import glob, json, os, pickle, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (".", "../q0", "../q1", "../q2", ".."):
    sys.path.insert(0, os.path.join(HERE, p))
import run_a11, s_sense                         # noqa: E402
from a9lex import load_lex2                     # noqa: E402
from a11_loc import Ladder, probes, is_frame    # noqa: E402

WS_PROBES = [["define", "bank", "in", ":", "she", "sat", "on", "the", "bank", "of", "the", "river"],
             ["define", "bank", "in", ":", "he", "put", "money", "in", "the", "bank"],
             ["define", "run", "in", ":", "they", "run", "a", "small", "company"],
             ["define", "run", "in", ":", "the", "dogs", "run", "across", "the", "field"],
             ["define", "dog"], ["is", "a", "dog", "a", "kind", "of", "animal", "?"]]
WS_FOCUS = [8, 7, 5, 6, 1, 2]


def group(k):
    return "ws" if k.startswith("WS_") else "decoder" if k.startswith("G_") else "trunk"


def subsample(lx):
    sets = s_sense.build(lx, np.random.default_rng(2026))
    order = np.random.default_rng(1111).permutation(len(sets)); out, n = [], 0
    for i in order:
        s = dict(sets[i]); s["mem"] = {c: v[:20] for c, v in s["mem"].items()}
        out.append(s); n += len(s["test"])
        if n >= 600:
            break
    return out


def ws_activity(r, L):
    p = r.p; o = L.o
    tr = o.trunk(WS_PROBES)
    _, cache = run_a11.ws_forward(p, tr.h, tr.starts, tr.lens, WS_FOCUS)
    rows = []
    for (s, l, f, M, hf, q, K, a, u, sc), toks in zip(cache, WS_PROBES):
        rv = sc * (u @ p["WS_v"])
        tgt = [j for j, t in enumerate(toks) if j == f]
        frame = [j for j, t in enumerate(toks) if j != f and is_frame(t)]
        cont = [j for j, t in enumerate(toks) if j != f and not is_frame(t)]
        rows.append({"prompt": " ".join(toks), "entropy": float(-(a * np.log(a + 1e-12)).sum()), "log_len": float(np.log(l)),
                     "r_over_hf": float(np.linalg.norm(rv) / (np.linalg.norm(hf) + 1e-12)),
                     "mass_target": float(a[tgt].sum()), "mass_content": float(a[cont].sum()), "mass_frame": float(a[frame].sum()),
                     "top": [f"{toks[j]}:{a[j]:.2f}" for j in np.argsort(-a)[:3]]})
    return {"Wv_fro": float(np.linalg.norm(p["WS_v"])), "Wq_fro": float(np.linalg.norm(p["WS_q"])),
            "Wk_fro": float(np.linalg.norm(p["WS_k"])), "probes": rows,
            "mean_entropy_over_loglen": float(np.mean([x["entropy"] / x["log_len"] for x in rows])),
            "mean_r_over_hf": float(np.mean([x["r_over_hf"] for x in rows]))}


def main():
    arm = sys.argv[1]
    tmp = os.path.join(HERE, ".tmp", "a11", arm); od = os.path.join(HERE, "results", "a11", "inspect")
    os.makedirs(od, exist_ok=True); fo = os.path.join(od, f"{arm}.json")
    done = json.load(open(fo)) if os.path.exists(fo) else {}
    avail = sorted(int(re.findall(r"b(\d+)\.pkl", f)[0]) for f in glob.glob(os.path.join(tmp, "b*.pkl")))
    want = [int(b) for b in sys.argv[2:]] or [b for b in avail if f"b{b}" not in done]
    if not want:
        print("nothing new"); return
    lx = load_lex2(); lx.rel_sets(False); sets = subsample(lx)
    test = [x for s in sets for x in s["test"]]; mem = [x for s in sets for c in s["senses"] for x in s["mem"][c]]
    prev = None
    for b in want:
        r, cs, _ = pickle.load(open(os.path.join(tmp, f"b{b}.pkl"), "rb"))
        run_a11.WS["p"] = r.p if "WS_q" in r.p else None
        L = Ladder(r, cs, lx); e = {"n_test": len(test), "n_mem": len(mem)}
        wsp = run_a11.WS["p"]; run_a11.WS["p"] = None          # R1: the trunk focus state h_f itself
        for mode in (None, "lex", "frame"):
            e[f"R1|{mode or 'real'}"] = probes(sets, L.states(mem, mode)["h"], L.states(test, mode)["h"])["centroid"]
        run_a11.WS["p"] = wsp
        if wsp is not None:                                    # R3f: focus half of c = h_f + workspace read
            for mode in (None, "lex", "frame"):
                e[f"R3f|{mode or 'real'}"] = probes(sets, L.states(mem, mode)["h"], L.states(test, mode)["h"])["centroid"]
            e["ws"] = ws_activity(r, L)
        pb = prev if prev is not None and prev[0] == b - 1 else None
        if pb is None and b > 0 and os.path.exists(os.path.join(tmp, f"b{b - 1}.pkl")):
            pb = (b - 1, pickle.load(open(os.path.join(tmp, f"b{b - 1}.pkl"), "rb"))[0].p)
        opt = r.opt; grp = {}
        for k, v in r.p.items():
            g = grp.setdefault(group(k), {"theta": 0.0, "drift": 0.0, "m": 0.0, "sqrt_v_sum": 0.0, "step_sum": 0.0, "n": 0, "n_opt": 0})
            g["theta"] += float((v ** 2).sum()); g["n"] += v.size
            if pb is not None and k in pb[1]:
                g["drift"] += float(((v - pb[1][k]) ** 2).sum())
            if k in opt.get("m", {}):
                m, vv = opt["m"][k], opt["v"][k]
                g["m"] += float((m ** 2).sum()); g["sqrt_v_sum"] += float(np.sqrt(vv).sum())
                g["step_sum"] += float((np.abs(m) / (np.sqrt(vv) + 1e-8)).sum()); g["n_opt"] += v.size
        e["params"] = {k: {"theta": g["theta"] ** .5, "drift_from_prev": (g["drift"] ** .5 if pb is not None else None),
                           "adam_m_norm": g["m"] ** .5, "mean_sqrt_v": g["sqrt_v_sum"] / max(g["n_opt"], 1),
                           "mean_eff_step": g["step_sum"] / max(g["n_opt"], 1), "optimised_frac": g["n_opt"] / g["n"]}
                       for k, g in grp.items()}
        e["adam_t"] = int(opt.get("t", -1))
        rj = os.path.join(HERE, "results", "a11", arm, f"b{b}.json")
        if os.path.exists(rj):
            R = json.load(open(rj))
            e["run"] = {k: R.get(k) for k in ("grad_norms", "decision")}
            e["probes"] = R.get("probes"); e["samples"] = {k: v[:2] for k, v in (R.get("samples") or {}).items()}
            e["causal"] = {k: v for k, v in (R.get("gen") or {}).items() if k.startswith("C_") or "ablate" in k}
        done[f"b{b}"] = e; prev = (b, r.p)
        print(arm, f"b{b}", {k: round(v, 3) for k, v in e.items() if k.startswith(("R1", "R3f"))},
              {k: (round(v["drift_from_prev"], 4) if v["drift_from_prev"] is not None else None, round(v["mean_eff_step"], 4))
               for k, v in e["params"].items()},
              ({"ent": round(e["ws"]["mean_entropy_over_loglen"], 3), "r/hf": round(e["ws"]["mean_r_over_hf"], 4),
                "Wv": round(e["ws"]["Wv_fro"], 4)} if "ws" in e else ""), flush=True)
        json.dump(done, open(fo, "w"), indent=1)


if __name__ == "__main__":
    main()
