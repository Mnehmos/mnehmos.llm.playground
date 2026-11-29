"""Universal-03 Stage 1 report (doc 67 §67.4 measures and predictions) from runs/u3/dev/*.json.

Baseline per learner = the `head` arm, whose old computation is untouched (verified: prediction identity 1.0 against t = 0).
    python -m sci.u3_report  -> runs/u3/dev_analysis.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "runs/u3/dev"
TY = lambda n: n.split("_")[0]
TYPES = ["T", "P", "H", "HT"]
med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")


def load():
    R = {}
    for p in sorted(D.glob("*.json")):
        r = json.loads(p.read_text()); R[(r["learner"], r["arm"])] = r
    return R


def main():
    R = load()
    learners = sorted({n for n, _ in R}); arms = sorted({a for _, a in R})
    base = {}
    for n in learners:
        h = R[(n, "head")]["sealed"]
        assert h["s3_f_pred_identical_t0"] == 1.0 and h["s3_u_pred_identical_t0"] == 1.0
        base[n] = dict(old_f=h["s3_f_old"], old_u=h["s3_u_old"], chain=h["chain_exact"])
    rows = {}
    for (n, a), r in R.items():
        s = r["sealed"]; b = base[n]
        ret_f = min(s["s3_f_old"] / max(b["old_f"], 1e-9), 1.0); ret_u = min(s["s3_u_old"] / max(b["old_u"], 1e-9), 1.0)
        joint = s["s3_f_old"] >= b["old_f"] - 0.01 and s["s3_u_old"] >= b["old_u"] - 0.02 and s["s3_f_new"] >= 0.90
        c = r["cost"]
        rows[(n, a)] = dict(type=TY(n), ret_f=ret_f, ret_u=ret_u, new_f=s["s3_f_new"], new_u=s["s3_u_new"],
                            score=(ret_f + ret_u + s["s3_f_new"] + s["s3_u_new"]) / 4, joint=bool(joint),
                            joint_strong=bool(joint and s["s3_u_new"] >= 0.90),
                            chain=s["chain_exact"], chain_drop=b["chain"] - s["chain_exact"], W_dist=s["W_dist"],
                            pred_identity_f=s["s3_f_pred_identical_t0"], logit_maxdiff=s["s3_f_logit_maxdiff_t0"],
                            logit_probe=s["final_diag"]["logit_probe"], dep_L1=s["final_diag"]["dep_L1"],
                            recomb=s["final_diag"]["recomb_agree"],
                            accepted=c["accepted"], rejected=c["rejected"], previews=c["preview_fwd"] / 256,
                            learner_fwd=c["learner_fwd"], hvp=c["hvp"], rollbacks=c["rollbacks"], sup_bwd=c["sup_bwd"],
                            predictor_calls=c["predictor_calls"], sup_seconds=c["sup_seconds"], wall=r["wall"])
    for n in learners:
        best = max(rows[(n, a)]["score"] for a in arms if (n, a) in rows)
        for a in arms:
            if (n, a) in rows: rows[(n, a)]["regret"] = best - rows[(n, a)]["score"]
    tab = {}
    keys = ("score", "regret", "ret_f", "ret_u", "new_f", "new_u", "chain_drop", "W_dist", "logit_probe", "dep_L1",
            "accepted", "rejected", "previews", "wall")
    for a in arms:
        for t in TYPES:
            L_ = [v for (n, aa), v in rows.items() if aa == a and v["type"] == t]
            if not L_: continue
            tab[f"{t}|{a}"] = dict(n=len(L_), joint=sum(v["joint"] for v in L_), joint_strong=sum(v["joint_strong"] for v in L_),
                                   **{k: med([v[k] for v in L_]) for k in keys})
    col = lambda a, k, t: [v[k] for (n, aa), v in rows.items() if aa == a and v["type"] == t]
    V = {}
    # P1 dense monitoring (unres): first update with monitor familiar old (raw) < 0.95; first with buffer-derived signal
    det = {}
    for n in learners:
        lg = R[(n, "unres")]["log"]
        fail = next((x["t"] for x in lg if x["mon_f_old_raw"] < 0.95), None)
        sig = next((x["t"] for x in lg if x["d_recomb_agree"] < 0.99), None)
        det[n] = dict(exam_fail_t=fail, signal_t=sig)
    V["1_dense"] = dict(per_learner=det,
                        fail_within_10={t: sum(1 for n, d in det.items() if TY(n) == t and d["exam_fail_t"] is not None and d["exam_fail_t"] <= 10) for t in TYPES},
                        signal_at_or_before_fail=sum(1 for d in det.values() if d["exam_fail_t"] is not None and d["signal_t"] is not None and d["signal_t"] <= d["exam_fail_t"]),
                        n_fail=sum(1 for d in det.values() if d["exam_fail_t"] is not None))
    V["2_prevent_preserves"] = {t: dict(ret_f_ge_098=sum(x >= 0.98 for x in col("prevent", "ret_f", t)), n=len(col("prevent", "ret_f", t)),
                                        new_f_prevent=med(col("prevent", "new_f", t)), new_f_unres=med(col("unres", "new_f", t))) for t in TYPES}
    V["3_not_lr"] = {t: dict(prevent=med(col("prevent", "score", t)), lr_matched=med(col("lr_matched", "score", t)),
                             mag_matched=med(col("mag_matched", "score", t))) for t in TYPES}
    V["3_not_lr"]["holds_types"] = sum(1 for t in TYPES if V["3_not_lr"][t]["prevent"] > max(V["3_not_lr"][t]["lr_matched"], V["3_not_lr"][t]["mag_matched"]))
    V["4_redirect"] = {t: dict(prevent_new=med(col("prevent", "new_f", t)), trust_new=med(col("trust_kl", "new_f", t)),
                               prevent_ret=med(col("prevent", "ret_f", t)), trust_ret=med(col("trust_kl", "ret_f", t))) for t in TYPES}
    V["5_preview_vs_prediction"] = {t: dict(prevent=med(col("prevent", "ret_f", t)), predictive=med(col("predictive", "ret_f", t))) for t in TYPES}
    V["6_reactive"] = {t: dict(prevent=med(col("prevent", "ret_f", t)), reactive=med(col("reactive", "ret_f", t))) for t in TYPES}
    V["7_learned"] = {t: dict(prevent=med(col("prevent", "ret_f", t)), trained=med(col("prevent_trained", "ret_f", t)),
                              hybrid=med(col("prevent_hybrid", "ret_f", t)), prev_previews=med(col("prevent", "previews", t)),
                              hyb_previews=med(col("prevent_hybrid", "previews", t))) for t in TYPES}
    V["8_counts"] = {a: dict(joint=sum(v["joint"] for (n, aa), v in rows.items() if aa == a),
                             joint_strong=sum(v["joint_strong"] for (n, aa), v in rows.items() if aa == a),
                             n=sum(1 for (n, aa) in rows if aa == a)) for a in arms}
    V["9_optimizer"] = {t: {a: dict(new_f=med(col(a, "new_f", t)), ret_f=med(col(a, "ret_f", t)))
                            for a in ("unres", "opt_fresh", "opt_reset_m", "opt_reset_v", "opt_rescale_v", "opt_adaptive",
                                      "opt_freshdir_histnorm", "opt_histdir_freshnorm")} for t in ("T", "H", "HT")}
    V["9_optimizer"]["adaptive_choices"] = {n: next((s.get("opt_choice") for s in R[(n, "opt_adaptive")]["steps"] if "opt_choice" in s), None)
                                           for n in learners if (n, "opt_adaptive") in R}
    mv = [(n, a, v["W_dist"], v["ret_f"], v["chain_drop"]) for (n, a), v in rows.items()
          if v["W_dist"] >= 0.05 and v["ret_f"] >= 0.99 and v["chain_drop"] <= 0.05]
    V["10_movement_with_preservation"] = dict(n=len(mv), cases=mv[:40])
    res = dict(base=base, rows={f"{n}|{a}": v for (n, a), v in rows.items()}, by_type_arm=tab, verdicts=V)
    (ROOT / "runs/u3/dev_analysis.json").write_text(json.dumps(res, indent=1))
    # print
    show = ["unres", "head", "expand", "replay", "adaptive_replay", "reactive", "predictive", "prevent", "trust_kl",
            "researcher", "temp_release", "refit5", "transport5", "gpm", "lr_matched", "mag_matched", "prevent_trained", "prevent_hybrid"]
    print(f"{'arm':16s} " + " | ".join(f"{t:^44s}" for t in TYPES))
    for a in show:
        cells = []
        for t in TYPES:
            b = tab.get(f"{t}|{a}")
            cells.append(" " * 44 if b is None else f"S{b['score']:.2f} j{b['joint']}/{b['n']} js{b['joint_strong']} rf{b['ret_f']:.2f} ru{b['ret_u']:.2f} nf{b['new_f']:.2f} nu{b['new_u']:.2f} W{b['W_dist']:.3f}")
        print(f"{a:16s} " + " | ".join(cells))
    for k, v in V.items():
        if k in ("1_dense",): print(k, {kk: vv for kk, vv in v.items() if kk != "per_learner"})
        elif k == "10_movement_with_preservation": print(k, v["n"], v["cases"][:10])
        else: print(k, json.dumps(v)[:1500])


if __name__ == "__main__":
    main()
