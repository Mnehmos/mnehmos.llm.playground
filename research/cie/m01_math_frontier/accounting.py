"""Compute ledger and checkpoint SHA-256 manifest from measured logs.

  python accounting.py -> results/compute.md, results/checkpoint_manifest_sha256.json

Every number is summed from files written by the runs themselves
(summary.json train_cpu_s / eval_cpu_s, score_*.json cpu_s, generation_log.jsonl).
"""
import glob
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def main():
    by_phase = defaultdict(lambda: defaultdict(float))
    manifest = {}
    for rd in sorted(glob.glob(os.path.join(HERE, "runs", "*"))):
        sp = os.path.join(rd, "summary.json")
        if not os.path.exists(sp):
            continue
        rid = os.path.basename(rd)
        ph = rid.split("_")[0]
        s = json.load(open(sp))
        by_phase[ph]["runs"] += 1
        by_phase[ph]["train_cpu_s"] += s["train_cpu_s"]
        by_phase[ph]["panel_cpu_s"] += s.get("eval_cpu_s", 0.0)
        for f in glob.glob(os.path.join(rd, "score_*.json")):
            sc = json.load(open(f))
            k = "score_extrap_cpu_s" if sc["split"] == "extrapolate" else "score_interp_cpu_s"
            by_phase[ph][k] += sc["cpu_s"]
            by_phase[ph]["questions_scored"] += sc["n_questions"]
        manifest[rid] = [dict(step=c["step"], file=os.path.basename(c["path"]), sha256=c["sha256"])
                         for c in s.get("ckpt_manifest", [])]
    gen = sum(json.loads(l)["seconds"] for l in open("/home/user/m01_data/generation_log.jsonl"))
    cols = ["runs", "train_cpu_s", "panel_cpu_s", "score_interp_cpu_s", "score_extrap_cpu_s", "questions_scored"]
    lines = ["| Phase | " + " | ".join(cols) + " | total CPU-h |", "|---|" + "---|" * (len(cols) + 1)]
    tot = defaultdict(float)
    for ph in ("smoke", "grid", "p1", "p2", "p3"):
        if ph not in by_phase:
            continue
        d = by_phase[ph]
        h = (d["train_cpu_s"] + d["panel_cpu_s"] + d["score_interp_cpu_s"] + d["score_extrap_cpu_s"]) / 3600
        for c in cols:
            tot[c] += d[c]
        tot["h"] += h
        lines.append(f"| {ph} | " + " | ".join(f"{d[c]:,.0f}" for c in cols) + f" | {h:.2f} |")
    lines.append("| **all runs** | " + " | ".join(f"{tot[c]:,.0f}" for c in cols) + f" | {tot['h']:.2f} |")
    lines.append(f"\nData generation (sum of per-shard wall seconds, 4 worker processes): {gen:,.0f} core-s = {gen/3600:.2f} core-h.")
    lines.append("Calibration (Phase 0): 18 configurations × 60 CPU-s of training plus decode timing.")
    lines.append("Excluded: work lost to the interruptions in `runs/interruptions.jsonl` (killed evaluations and the "
                 "restarted p1_L_2M s0 training), the discarded first generation attempt, and tests.")
    open(os.path.join(OUT, "compute.md"), "w").write("\n".join(lines) + "\n")
    json.dump(manifest, open(os.path.join(OUT, "checkpoint_manifest_sha256.json"), "w"), indent=1)
    print("\n".join(lines))
    print(sum(len(v) for v in manifest.values()), "checkpoint hashes")


if __name__ == "__main__":
    main()
