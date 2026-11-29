"""CIE-M01 frontier plots and tables from runs/*/.

  python frontier.py            -> results/frontier.png, results/runs_table.md, results/runs.json
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
COLORS = {"T": "#1f77b4", "L": "#d62728", "T+D": "#2ca02c", "L+D": "#9467bd"}


def collect():
    rows = []
    for rd in sorted(glob.glob(os.path.join(HERE, "runs", "*"))):
        sp = os.path.join(rd, "summary.json")
        if not os.path.isdir(rd) or not os.path.exists(sp):
            if os.path.isdir(rd):
                rows.append(dict(id=os.path.basename(rd), status="no_summary"))
            continue
        s = json.load(open(sp))
        a = s["args"]
        r = dict(id=os.path.basename(rd), phase=os.path.basename(rd).split("_")[0],
                 arm=a["arm"], size=a["size"], K=s["config"]["n_loop"], seed=a["seed"],
                 lr=a["lr"], params=s["n_params"], steps=s["steps_done"],
                 diverged=s["diverged"], train_cpu_s=s["train_cpu_s"],
                 train_wall_s=s["train_wall_s"], examples=s["examples_seen"],
                 tokens=s["tokens_seen"], status="diverged" if s["diverged"] else "ok")
        logs = [json.loads(l) for l in open(os.path.join(rd, "log.jsonl"))]
        losses = [l["loss"] for l in logs if "loss" in l]
        r["final_loss"] = losses[-1] if losses else None
        panel = [l["panel_interp_acc"] for l in logs if "panel_interp_acc" in l]
        r["final_panel"] = panel[-1] if panel else None
        for f in glob.glob(os.path.join(rd, "score_*.json")):
            sc = json.load(open(f))
            key = f"{sc['split'][:6]}_{sc['start']}_{sc['per_module']}"
            r[key] = sc["mean"]
            r[key + "_eval_cpu_s"] = sc["cpu_s"]
        rows.append(r)
    return rows


def plot(rows, phases, xkey_i, xkey_e, fname, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, name in ((axes[0], xkey_e, "Extrapolation (15 modules)"),
                          (axes[1], xkey_i, "Interpolation (56 modules)")):
        groups = defaultdict(list)
        for r in rows:
            if r.get("phase") in phases and key in r:
                groups[r["arm"]].append(r)
        for arm, rs in sorted(groups.items()):
            c = COLORS.get(arm, "k")
            ax.scatter([r["params"] for r in rs], [r[key] for r in rs], color=c, alpha=0.6, s=22)
            by = defaultdict(list)
            for r in rs:
                by[r["size"]].append(r)
            pts = sorted((np.mean([r["params"] for r in v]), np.mean([r[key] for r in v])) for v in by.values())
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=c, label=arm, ms=4)
        ax.set_xscale("log"); ax.set_xlabel("parameters (exact, incl. embeddings)")
        ax.set_ylabel("exact-match accuracy"); ax.set_title(name); ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = collect()
    json.dump(rows, open(os.path.join(OUT, "runs.json"), "w"), indent=1)
    cols = ["id", "status", "params", "steps", "examples", "train_cpu_s", "final_loss",
            "interp_0_1000", "extrap_0_1000", "interp_0_200", "interp_0_2000", "extrap_0_2000"]
    with open(os.path.join(OUT, "runs_table.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            vals = []
            for c in cols:
                v = r.get(c, "")
                vals.append(f"{v:.4f}" if isinstance(v, float) and c not in ("train_cpu_s",) else
                            (f"{v:.0f}" if isinstance(v, float) else str(v)))
            f.write("| " + " | ".join(vals) + " |\n")
    if any(r.get("phase") in ("p1", "p2") for r in rows):
        plot(rows, ("p1", "p2"), "interp_0_1000", "extrap_0_1000", "frontier.png",
             "CIE-M01 frontier, Phases 1-2 (dev scoring, 1,000 q/module, final checkpoint, 0.5 CPU-h/run)")
    print(f"{len(rows)} runs collected")


if __name__ == "__main__":
    main()
