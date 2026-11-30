"""Apply the registered decision rules and build report tables.

  python analyze.py   -> results/decisions.md, results/phase3_modules.md, results/error_analysis.md
"""
import glob
import json
import os
import random
import re
from collections import defaultdict

import numpy as np

from frontier import collect

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def ext_of(r, key="extrap_0_1000"):
    return 0.0 if r.get("diverged") else r.get(key)


def wins(a_vals, b_vals):
    spread = max(a_vals) - min(a_vals)
    return (np.mean(a_vals) - np.mean(b_vals)) > spread


def decisions(rows):
    by = defaultdict(list)
    for r in rows:
        if r.get("phase") in ("p1", "p2") and ext_of(r) is not None:
            by[(r["arm"], r["size"])].append(r)
    lines = ["| Comparison | Size | A seeds (ext) | B seeds (ext) | mean A − mean B | spread A | spread B | Outcome |",
             "|---|---|---|---|---|---|---|---|"]
    verdict = {}

    def cmp(A, B, size):
        ra, rb = by.get((A, size)), by.get((B, size))
        if not ra or not rb:
            return None
        ea = [ext_of(r) for r in sorted(ra, key=lambda r: r["seed"])]
        eb = [ext_of(r) for r in sorted(rb, key=lambda r: r["seed"])]
        if wins(ea, eb):
            out = f"{A} wins"
        elif wins(eb, ea):
            out = f"{B} wins"
        else:
            out = "tie"
        lines.append(f"| {A} vs {B} | {size} | {', '.join(f'{x:.4f}' for x in ea)} | {', '.join(f'{x:.4f}' for x in eb)} | "
                     f"{np.mean(ea)-np.mean(eb):+.4f} | {max(ea)-min(ea):.4f} | {max(eb)-min(eb):.4f} | {out} |")
        return out

    h1 = [cmp("L", "T", s) for s in ("0.1M", "0.5M", "2M", "8M")]
    nL, nT = h1.count("L wins"), h1.count("T wins")
    verdict["H1"] = "supported" if nL >= 3 else ("refuted" if nT >= 3 else "inconclusive")
    verdict["H1_counts"] = dict(L_wins=nL, T_wins=nT, ties=h1.count("tie"), missing=h1.count(None))
    for X in ("T", "L"):
        res = [cmp(X + "+D", X, s) for s in ("2M", "8M")]
        if None in res:
            verdict[f"H2_{X}"] = "not run"
            continue
        nD, nX = res.count(f"{X}+D wins"), res.count(f"{X} wins")
        verdict[f"H2_{X}"] = "supported" if nD == 2 else ("refuted" if nX == 2 else "inconclusive")
    return "\n".join(lines), verdict


def module_table(run_dirs, split):
    per = defaultdict(list)
    for rd in run_dirs:
        f = os.path.join(rd, f"score_{split}_0_2000.json")
        if os.path.exists(f):
            for m, v in json.load(open(f))["modules"].items():
                per[m].append(v)
    return {m: v for m, v in per.items()}


def heldout_interp(rd):
    """Interpolation on items 1000-1999 only (never used for any choice)."""
    acc = defaultdict(list)
    for l in open(os.path.join(rd, "score_interpolate_0_2000.preds.jsonl")):
        r = json.loads(l)
        if r["i"] >= 1000:
            acc[r["module"]].append(r["ok"])
    return float(np.mean([np.mean(v) for v in acc.values()]))


NUM = re.compile(r"^-?\d+(\.\d+)?$")


def classify(a, p):
    def kind(s):
        if NUM.match(s):
            return "num"
        if "," in s:
            return "list"
        if s in ("True", "False"):
            return "bool"
        return "expr"
    if kind(a) != kind(p) or (kind(a) == "list" and a.count(",") != p.count(",") and not NUM.match(p.split(",")[0].strip() or "x")):
        return "format"
    if p.lstrip("-") == a.lstrip("-"):
        return "sign"
    if "." in a or "." in p:
        fa = a.split(".")[1] if "." in a else ""
        fp = p.split(".")[1] if "." in p else ""
        if a.split(".")[0] == p.split(".")[0] or len(fa) != len(fp):
            return "decimal"
    da, dp = re.sub(r"\D", "", a), re.sub(r"\D", "", p)
    if kind(a) == "list":
        if a.count(",") != p.count(","):
            return "length"
    if len(da) != len(dp):
        return "length"
    if da != dp:
        return "carry"
    return "other"


def main():
    rows = collect()
    table, verdict = decisions(rows)
    with open(os.path.join(OUT, "decisions.md"), "w") as f:
        f.write(table + "\n\n" + json.dumps(verdict, indent=1) + "\n")
    print(table); print(verdict)
    p3 = sorted(glob.glob(os.path.join(HERE, "runs", "p3_*")))
    p3 = [d for d in p3 if os.path.exists(os.path.join(d, "score_extrapolate_0_2000.json"))]
    if not p3:
        return
    lines = []
    for split in ("extrapolate", "interpolate"):
        per = module_table(p3, split)
        means = {m: float(np.mean(v)) for m, v in per.items()}
        weakest = set(sorted(means, key=means.get)[:5])
        lines.append(f"\n### {split} ({len(per)} modules, 2,000 questions each, seeds: {', '.join(os.path.basename(d).split('_')[-1] for d in p3)})\n")
        lines.append("| Module | " + " | ".join(os.path.basename(d).split("_")[-1] for d in p3) + " | mean |")
        lines.append("|---|" + "---|" * (len(p3) + 1))
        for m in sorted(per):
            name = f"**{m}** (weakest 5)" if m in weakest else m
            lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in per[m]) + f" | {means[m]:.4f} |")
        lines.append(f"| **mean over modules** | " + " | ".join(
            f"{np.mean([per[m][i] for m in per]):.4f}" for i in range(len(p3))) + f" | {np.mean(list(means.values())):.4f} |")
    ho = {os.path.basename(d): heldout_interp(d) for d in p3}
    lines.append("\nInterpolation on items 1,000–1,999 only (never used for any choice): " +
                 ", ".join(f"{k}: {v:.4f}" for k, v in ho.items()))
    open(os.path.join(OUT, "phase3_modules.md"), "w").write("\n".join(lines) + "\n")
    # error analysis on seed 10
    s10 = [d for d in p3 if d.endswith("_s10")][0]
    wrong = [json.loads(l) for l in open(os.path.join(s10, "score_extrapolate_0_2000.preds.jsonl"))]
    wrong = [w for w in wrong if not w["ok"]]
    random.Random(0).shuffle(wrong)
    pick = wrong[:20]
    pick.sort(key=lambda w: classify(w["a"], w["pred"]))
    el = ["| # | Type | Module | Question | Answer | Prediction |", "|---|---|---|---|---|---|"]
    counts = defaultdict(int)
    for i, w in enumerate(pick):
        t = classify(w["a"], w["pred"])
        counts[t] += 1
        q = w["q"].replace("|", "\\|")
        el.append(f"| {i+1} | {t} | {w['module']} | {q} | `{w['a']}` | `{w['pred']}` |")
    el.append("\nCounts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) +
              f". Total wrong extrapolation answers for seed 10: {len(wrong)}.")
    open(os.path.join(OUT, "error_analysis.md"), "w").write("\n".join(el) + "\n")
    print("\n".join(lines)); print("\n".join(el))


if __name__ == "__main__":
    main()
