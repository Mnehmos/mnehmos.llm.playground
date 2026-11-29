"""Registered selection rules (interpolation only).

  python selection.py grid  -> writes selected.lr_ref / selected.K into registered_plan.json
  python selection.py p3    -> writes Phase 3 jobs into registered_plan.json

Neither rule ever reads an extrapolation score.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "registered_plan.json")


def runs(phase):
    out = []
    for rd in sorted(glob.glob(os.path.join(HERE, "runs", f"{phase}_*"))):
        s = json.load(open(os.path.join(rd, "summary.json")))
        r = dict(id=os.path.basename(rd), arm=s["args"]["arm"], size=s["args"]["size"],
                 K=s["config"]["n_loop"], lr=s["args"]["lr"], seed=s["args"]["seed"],
                 diverged=s["diverged"])
        for f in glob.glob(os.path.join(rd, "score_interpolate_*.json")):
            sc = json.load(open(f))
            r[f"interp_{sc['start']}_{sc['per_module']}"] = 0.0 if s["diverged"] else sc["mean"]
        out.append(r)
    return out


def main():
    plan = json.load(open(PLAN))
    if sys.argv[1] == "grid":
        rs = runs("grid")
        sel = {}
        for base in ("T", "L"):
            cand = [r for r in rs if r["arm"] == base]
            # highest interp; ties -> smaller lr, then K=8
            cand.sort(key=lambda r: (-r["interp_0_200"], r["lr"], 0 if r["K"] == 8 else 1))
            for r in cand:
                print(base, r["K"], r["lr"], r["interp_0_200"])
            sel[base] = cand[0]
        plan["selected"] = dict(lr_ref=dict(T=sel["T"]["lr"], L=sel["L"]["lr"]), K=sel["L"]["K"],
                                grid_rule="max interp items 0-199; ties smaller lr then K=8")
        print("SELECTED", plan["selected"])
    elif sys.argv[1] == "p3":
        rs = runs("p1") + runs("p2")
        by = defaultdict(list)
        for r in rs:
            if r["size"] == "8M":
                by[r["arm"]].append(r["interp_0_1000"])
        means = {a: float(np.mean(v)) for a, v in by.items()}
        print("8M seed-mean dev interpolation:", means)
        win = max(means, key=means.get)
        K = plan["selected"]["K"] if win.startswith("L") else 1
        key = f"{win}|8M|K{K}"
        ex_s = plan["throughput_train_ex_per_cpu_s"][key]
        size = "8M"
        # registered fallback: training 2 CPU-h + full exam (142k q) must fit 4 CPU-h
        exam_q = 2000 * 71
        dec = None
        for f in glob.glob(os.path.join(HERE, "runs", f"p*_{win.replace('+', 'p')}_8M_*", "score_*_0_1000.json")):
            sc = json.load(open(f))
            dec = (dec or []) + [sc["n_questions"] / max(sc["cpu_s"], 1e-9)]
        q_per_s = float(np.mean(dec)) if dec else None
        exam_cpu = exam_q / q_per_s if q_per_s else None
        print(f"winner {win}: measured decode {q_per_s} q/CPU-s -> exam {exam_cpu} CPU-s")
        if exam_cpu is None or 7200 + exam_cpu > 4 * 3600:
            size = "2M"
        plan["phases"]["p3"]["jobs"] = [dict(arm=win, size=size, seed=s) for s in (10, 11, 12)]
        plan["phase3_choice"] = dict(arm=win, size=size, interp_means_8M=means,
                                     decode_q_per_cpu_s=q_per_s, exam_cpu_s=exam_cpu)
        print("PHASE3", plan["phase3_choice"])
    json.dump(plan, open(PLAN, "w"), indent=1)


if __name__ == "__main__":
    main()
