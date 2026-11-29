"""Universal-02 (doc 65 §65.5): registered prediction verdicts from runs/u2/analysis.json.

    python -m sci.u2_report   -> runs/u2/verdicts.json (and prints tables)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = json.loads((ROOT / "runs/u2/analysis.json").read_text())
R = {tuple(k.split("|")): v for k, v in A["rows"].items()}
TYPES = ["T", "P", "H", "HT"]
learners = sorted({n for n, _ in R})
TY = lambda n: n.split("_")[0]
med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")


def col(arm, key, t=None):
    return [v[key] for (n, a), v in R.items() if a == arm and (t is None or TY(n) == t)]


V = {}
# 1 conflict
v1 = {}
for t in TYPES:
    rf = col("unres", "ret_f", t); nf = col("unres", "new_f", t)
    v1[t] = dict(n=len(rf), ret_f_lt_090=sum(x < 0.90 for x in rf), new_f_ge_090=sum(x >= 0.90 for x in nf),
                 holds=sum(x < 0.90 for x in rf) >= len(rf) / 2 and sum(x >= 0.90 for x in nf) >= len(nf) / 2)
V["1_conflict"] = v1
# 2 fixed protection
v2 = {}
for arm in ("head", "head_ls"):
    for t in TYPES:
        rf = col(arm, "ret_f", t); nf = col(arm, "new_f", t)
        v2[f"{arm}|{t}"] = dict(min_ret_f=min(rf), max_new_f=max(nf), holds=min(rf) >= 0.999 and max(nf) < 0.5)
V["2_fixed_protection"] = v2
# 3 expansion
v3 = {}
for t in TYPES:
    j = col("expand", "joint", t)
    v3[t] = dict(joint=sum(j), n=len(j), new_u_median=med(col("expand", "new_u", t)), new_f_median=med(col("expand", "new_f", t)))
v3["holds_counts"] = all(v3[t]["joint"] >= (4 if t == "T" else 3) for t in TYPES)
cenc = [v["new_u"] for (n, a), v in R.items() if a == "expand" and (n.startswith("P_C") or n[0] == "H")]
v3["new_u_C_encoder_median"] = med(cenc); v3["new_u_T_median"] = v3["T"]["new_u_median"]
V["3_expansion"] = v3
# 4 refit vs accessible information
d = [(v["old_f"], v["probe_r_f"]) for (n, a), v in R.items() if a == "refit100"]
V["4_refit_vs_probe"] = dict(n=len(d), within_003=sum(abs(x - y) <= 0.03 for x, y in d),
                             holds=sum(abs(x - y) <= 0.03 for x, y in d) >= 0.8 * len(d),
                             pairs={n: (v["old_f"], v["probe_r_f"]) for (n, a), v in R.items() if a == "refit100"})
# 5 transport vs refit dependencies
V["5_transport_dependencies"] = {t: dict(transport=med(col("transport", "dep_L1", t)), refit100=med(col("refit100", "dep_L1", t)),
                                         holds=med(col("transport", "dep_L1", t)) < med(col("refit100", "dep_L1", t))) for t in TYPES}
# 6 information
V["6_information"] = {t: dict(refit100=med(col("refit100", "ret_f", t)), refit32=med(col("refit32", "ret_f", t)),
                              gpm=med(col("gpm", "ret_f", t)), gpm32=med(col("gpm32", "ret_f", t)),
                              holds_refit=med(col("refit100", "ret_f", t)) - med(col("refit32", "ret_f", t)) >= 0.05,
                              holds_gpm=med(col("gpm", "ret_f", t)) - med(col("gpm32", "ret_f", t)) >= 0.05) for t in TYPES}
# 7 supplied vs observed
cn = [n for n in learners if n.startswith("P_C") or n[0] == "H"]
pair = lambda arm, key: [R[(n, arm)][key] for n in cn if (n, arm) in R]
V["7_supplied"] = dict(gpm_supplied_ret_f=med(pair("gpm_supplied", "ret_f")), gpm_ret_f=med(pair("gpm", "ret_f")),
                       gpm_supplied_new_f=med(pair("gpm_supplied", "new_f")), gpm_new_f=med(pair("gpm", "new_f")),
                       by_type={t: dict(sup_ret=med([R[(n, "gpm_supplied")]["ret_f"] for n in cn if TY(n) == t]),
                                        obs_ret=med([R[(n, "gpm")]["ret_f"] for n in cn if TY(n) == t]),
                                        sup_new=med([R[(n, "gpm_supplied")]["new_f"] for n in cn if TY(n) == t]),
                                        obs_new=med([R[(n, "gpm")]["new_f"] for n in cn if TY(n) == t])) for t in TYPES if any(TY(n) == t for n in cn)})
V["7_supplied"]["holds"] = V["7_supplied"]["gpm_supplied_ret_f"] >= V["7_supplied"]["gpm_ret_f"] and \
    V["7_supplied"]["gpm_supplied_new_f"] >= V["7_supplied"]["gpm_new_f"] - 0.05
# 8 temporal
cost = lambda arm: med([v["cost"]["sup_fwd_prompts"] for (n, a), v in R.items() if a == arm])
v8 = dict(ret_f={a: med(col(a, "ret_f")) for a in ("unres", "refit100", "refit_cont", "refit_event", "refit_delay", "refit_sham", "refit_disp")},
          sup_fwd_prompts={a: cost(a) for a in ("refit100", "refit_cont", "refit_event", "refit_delay", "refit_sham", "refit_disp")})
r = v8["ret_f"]
v8["event_within_001_of_cont"] = abs(r["refit_event"] - r["refit_cont"]) <= 0.01
v8["event_cheaper"] = v8["sup_fwd_prompts"]["refit_event"] < v8["sup_fwd_prompts"]["refit_cont"]
v8["delay_lower_than_periodic"] = r["refit_delay"] < r["refit100"]
v8["sham_no_better"] = r["refit_sham"] <= r["unres"] + 0.02
v8["disp_no_better"] = r["refit_disp"] <= r["unres"] + 0.02
det = A["detection"]
fails = {n: d for n, d in det.items() if d["exam_fail_t"] is not None}
lead = {}
for n, d in fails.items():
    ts = [t for t in d["signals"].values() if t is not None]
    lead[n] = dict(exam_fail_t=d["exam_fail_t"], earliest_signal_t=min(ts) if ts else None,
                   lead=(d["exam_fail_t"] - min(ts)) if ts else None, signals=d["signals"])
v8["detection"] = dict(n_fail=len(fails), n_learners=len(det), early=sum(1 for x in lead.values() if x["lead"] is not None and x["lead"] > 0),
                       per_learner=lead)
v8["detection"]["holds"] = v8["detection"]["early"] >= 0.75 * max(len(fails), 1)
V["8_temporal"] = v8
# 9 selectors
s = A["selection"]
V["9_selectors"] = {k: dict(median_regret=s[k]["median_regret"], joint=s[k]["joint"]) for k in ("programmed", "trained", "hybrid", "best_fixed_post_hoc")}
V["9_selectors"]["holds"] = s["trained"]["median_regret"] >= s["programmed"]["median_regret"]
V["9_selectors"]["oracle_choices"] = s["oracle_choices"]
V["9_selectors"]["trained_choices"] = s["trained"]["choices"]
# 10 no universal winner
arms = sorted({a for _, a in R})
bestarm = {t: max(arms, key=lambda a: med(col(a, "score", t)) if col(a, "score", t) else -1) for t in TYPES}
V["10_no_universal_winner"] = dict(best_arm_by_type=bestarm, holds=len(set(bestarm.values())) > 1)
# 11 moments
V["11_moments"] = {t: dict(unres_ret_f=med(col("unres", "ret_f", t)), fresh_ret_f=med(col("unres_fresh", "ret_f", t)),
                           unres_new_f=med(col("unres", "new_f", t)), fresh_new_f=med(col("unres_fresh", "new_f", t)))
                   for t in ("T", "H", "HT")}
(ROOT / "runs/u2/verdicts.json").write_text(json.dumps(V, indent=1))

# compact table: median by type x arm
keys = ("score", "joint", "ret_f", "ret_u", "new_f", "new_u", "dep_L1", "W_dist")
print(f"{'arm':16s} " + " | ".join(f"{t:^38s}" for t in TYPES))
print(f"{'':16s} " + " | ".join("  S    jnt  retf  retu  newf  newu  dep " for _ in TYPES))
for a in arms:
    cells = []
    for t in TYPES:
        b = A["by_type_arm"].get(f"{t}|{a}")
        cells.append(" " * 38 if b is None else f"{b['score']:.3f} {b['joint']}/{b['n']} {b['ret_f']:.3f} {b['ret_u']:.3f} {b['new_f']:.3f} {b['new_u']:.3f} {b['dep_L1']:.2f}")
    print(f"{a:16s} " + " | ".join(cells))
for k, v in V.items():
    if k in ("4_refit_vs_probe",):
        print(k, {kk: vv for kk, vv in v.items() if kk != "pairs"})
    elif k == "8_temporal":
        print(k, {kk: vv for kk, vv in v.items() if kk != "detection"}, {kk: vv for kk, vv in v["detection"].items() if kk != "per_learner"})
    else:
        print(k, json.dumps(v)[:900])
