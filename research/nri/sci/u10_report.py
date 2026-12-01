"""Universal-10 Stage 1 analysis (doc 69 §69.4) -> runs/u10/analysis.json and printed tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
R10 = ROOT / "runs/u10"
TY = lambda n: n.split("_")[0]
TYPES = ["T", "P", "H", "HT"]
med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")


def main():
    runs = {}
    for p in sorted((R10 / "runs").glob("*.json")):
        r = json.loads(p.read_text()); runs[(r["learner"], r["arm"])] = r
    diag = {p.stem: json.loads(p.read_text()) for p in sorted((R10 / "diag").glob("*.json"))}
    learners = sorted({n for n, _ in runs}); arms = sorted({a for _, a in runs})
    rows = {}
    for (n, a), r in runs.items():
        e = r["exam"]; div = r.get("diverged") is not None
        ok_old = e["old_acc_fam"] >= e["base_acc_fam"] - 0.01 and e["old_acc_uns"] >= e["base_acc_uns"] - 0.02
        joint = (not div) and ok_old and e["new_fam"] >= 0.90
        rows[(n, a)] = dict(type=TY(n), diverged=div, identity=e["old_identity_domain"] if not div else 0.0,
                            id_obs=e["old_identity_observed"], id_unobs=e["old_identity_unobserved"], id_unobs_uns=e["old_identity_unobserved_uns"],
                            new_fam=e["new_fam"] if not div else 0.0, new_uns=e["new_uns"] if not div else 0.0,
                            chain_drop=e["chain_exact_base"] - e["chain_exact"], W=e["W_dist"], joint=bool(joint),
                            strong=bool(joint and e["new_uns"] >= 0.90), exact=bool((not div) and e["old_identity_domain"] == 1.0),
                            exact_joint=bool((not div) and e["old_identity_domain"] == 1.0 and e["new_fam"] >= 0.90),
                            score=(0 if div else (e["old_identity_domain"] + e["new_fam"] + e["new_uns"]) / 3),
                            accepted=r["cost"]["accepted"], rejected=r["cost"]["rejected"], jac_rows=r["cost"]["jac_rows"],
                            previews=r["cost"]["preview_fwd"], wall=r["wall"], n_obs=e["n_obs"], maxdiff=e["logit_maxdiff"])
    for n in learners:
        best = max(rows[(n, a)]["score"] for a in arms if (n, a) in rows)
        for a in arms:
            if (n, a) in rows: rows[(n, a)]["regret"] = best - rows[(n, a)]["score"]
    keys = ("score", "identity", "id_obs", "id_unobs", "id_unobs_uns", "new_fam", "new_uns", "chain_drop", "W", "accepted", "rejected", "wall", "regret")
    tab = {}
    for a in arms:
        for t in TYPES:
            L_ = [v for (n, aa), v in rows.items() if aa == a and v["type"] == t]
            if L_:
                tab[f"{t}|{a}"] = dict(n=len(L_), joint=sum(v["joint"] for v in L_), strong=sum(v["strong"] for v in L_),
                                       exact=sum(v["exact"] for v in L_), exact_joint=sum(v["exact_joint"] for v in L_),
                                       diverged=sum(v["diverged"] for v in L_), **{k: med([v[k] for v in L_]) for k in keys})
    col = lambda a, k, t=None: [v[k] for (n, aa), v in rows.items() if aa == a and (t is None or v["type"] == t)]
    V = {}
    V["1_feasible"] = {n: diag[n]["d2_feasibility_margin"] for n in learners}
    V["1_holds"] = all(x >= 0.5 for x in V["1_feasible"].values())
    V["2_leak"] = sum(diag[n]["d4_leak_domain"] >= 0.3 for n in learners)
    hn = [rows[(n, "head")]["new_fam"] for n in learners]; d1 = [diag[n]["d1_readout_access"] for n in learners]
    V["3_access_rho"] = float(spearmanr(d1, hn).correlation)
    V["4_reclaim_vs_head"] = {n: (diag[n]["d3_dead_units"], rows[(n, "reclaim")]["new_fam"], rows[(n, "head")]["new_fam"]) for n in learners if diag[n]["d3_dead_units"] > 0}
    V["5_accept_ratio"] = dict(cproj_broad=med(col("cproj_broad", "accepted")), prevent=med(col("prevent", "accepted")))
    V["6_construct"] = {t: dict(cproj_new=med(col("cproj_broad", "new_fam", t)), head_new=med(col("head", "new_fam", t)),
                                id_obs=med(col("cproj_broad", "id_obs", t)), W_cproj=med(col("cproj_broad", "W", t)), W_prevent=med(col("prevent", "W", t))) for t in TYPES}
    V["7_leakage"] = {a: dict(id_obs=med(col(a, "id_obs")), id_unobs=med(col(a, "id_unobs")), id_unobs_uns=med(col(a, "id_unobs_uns")))
                      for a in ("cproj_buf", "cproj_broad", "cproj_design", "cproj_active", "cproj_relax")}
    act = []
    for n in learners:
        r = runs.get((n, "cproj_active"))
        if r is None: continue
        act.append((n, r["cost"]["rejected"], r["exam"]["n_obs"]))
    V["8_active"] = act
    V["9_nogate"] = dict(diverged=sum(v["diverged"] for (n, a), v in rows.items() if a == "cproj_nogate"),
                         identity_loss_ge_005=sum(1 for (n, a), v in rows.items() if a == "cproj_nogate" and (v["diverged"] or v["identity"] <= 0.95)), n=len(learners))
    V["10_relax"] = {t: dict(relax_new=med(col("cproj_relax", "new_fam", t)), broad_new=med(col("cproj_broad", "new_fam", t)),
                             relax_id=med(col("cproj_relax", "identity", t)), broad_id=med(col("cproj_broad", "identity", t))) for t in TYPES}
    V["11_exact"] = {a: sum(rows[(n, a)]["exact"] for n in learners) for a in ("head", "expand", "reclaim")}
    V["12_counts"] = {a: dict(joint=sum(rows[(n, a)]["joint"] for n in learners), strong=sum(rows[(n, a)]["strong"] for n in learners),
                              exact_joint=sum(rows[(n, a)]["exact_joint"] for n in learners)) for a in arms}
    V["13_expand_H"] = sum(rows[(n, "expand")]["joint"] for n in learners if TY(n) == "H")
    # judgment rule
    def rule(n):
        d = diag[n]
        if d["d1_readout_access"] >= 0.9: return "head"
        if d["d3_dead_units"] >= 8: return "reclaim"
        if d["d2_feasibility_margin"] >= 0.5 and d["d4_leak_domain"] <= 0.3: return "cproj_broad"
        return "expand"
    pol = {"rule": rule, "always_expand": lambda n: "expand", "always_cproj_broad": lambda n: "cproj_broad",
           "always_reclaim": lambda n: "reclaim"}
    J = {}
    for k, f in pol.items():
        ch = {n: f(n) for n in learners}
        J[k] = dict(choices=ch, median_regret=med([rows[(n, ch[n])]["regret"] for n in learners]),
                    mean_regret=float(np.mean([rows[(n, ch[n])]["regret"] for n in learners])),
                    joint=sum(rows[(n, ch[n])]["joint"] for n in learners), exact_joint=sum(rows[(n, ch[n])]["exact_joint"] for n in learners),
                    wall=float(sum(rows[(n, ch[n])]["wall"] for n in learners)))
    J["oracle"] = {n: max(arms, key=lambda a: rows[(n, a)]["score"]) for n in learners}
    J["exhaustive_wall"] = float(sum(v["wall"] for v in rows.values()))
    J["diagnosis_seconds"] = float(sum(diag[n]["t_cheap"] + diag[n]["t_jacobian"] for n in learners))
    V["14_judgment"] = J
    res = dict(rows={f"{n}|{a}": v for (n, a), v in rows.items()}, by_type_arm=tab, verdicts=V, diag=diag)
    (R10 / "analysis.json").write_text(json.dumps(res, indent=1))
    show = ["unres", "head", "expand", "reclaim", "replay", "prevent", "cproj_buf", "cproj_broad", "cproj_design", "cproj_active", "cproj_relax", "cproj_nogate"]
    print(f"{'arm':13s} " + " | ".join(f"{t:^50s}" for t in TYPES))
    for a in show:
        cells = []
        for t in TYPES:
            b = tab.get(f"{t}|{a}")
            cells.append(" " * 50 if b is None else f"id{b['identity']:.3f} u{b['id_unobs_uns']:.3f} nf{b['new_fam']:.2f} nu{b['new_uns']:.2f} W{b['W']:.3f} j{b['joint']}s{b['strong']}x{b['exact_joint']}d{b['diverged']}")
        print(f"{a:13s} " + " | ".join(cells))
    for k, v in V.items():
        if k == "14_judgment":
            print(k, {kk: (vv if not isinstance(vv, dict) or "choices" not in vv else {x: y for x, y in vv.items() if x != "choices"}) for kk, vv in v.items() if kk != "oracle"}, "oracle", v["oracle"])
        else:
            print(k, json.dumps(v)[:900])


if __name__ == "__main__":
    main()
