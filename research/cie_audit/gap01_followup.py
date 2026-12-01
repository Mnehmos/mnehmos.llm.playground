"""Exploratory follow-up to Gap Closure 01 Experiment A (registered in research/cie_audit/AUDIT_BATCH01.md §B.3
before execution). Uses the ORIGINAL S07 experiment code and frozen parent bank unchanged; only the task stream
seed (GF1) or the task order (GF2) changes. OMP selector only (the neural ranker matched OMP exactly at n=64).

GF1 stream replication : seeds 620001 + n + 1000*k, k = 1..5, n in {20, 64}; growing vs fixed bank.
GF2 order control      : original stream (seed 620001 + n), 5 random permutations (seed 9000+k) of task order.
Outcome per run        : supported-task total calls (fixed vs growing), qualification, false accepts, retention
                         is not re-run (not needed for cost); saving = 1 - grow/fixed.

    python gap01_followup.py REPLAY_DIR     # REPLAY_DIR holds cumulative.py and s07/ (a copy, never the archive)
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPLAY = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None


def run(arg):
    kind, n, k, grow = arg
    sys.path.insert(0, str(REPLAY)); sys.path.insert(0, str(REPLAY / "s07"))
    import cumulative as Cm
    E = Cm.E
    E.P = REPLAY / "followup_scratch" / f"{kind}_{n}_{k}_{grow}"; E.P.mkdir(parents=True, exist_ok=True)
    S = Cm.Space(n)
    if kind == "GF1":
        tasks = E.generate(S, 620001 + n + 1000 * k)
    else:
        tasks = E.generate(S, 620001 + n)
        order = np.random.default_rng(9000 + k).permutation(len(tasks))
        tasks = [tasks[i] for i in order]
    bank = S.parent(); rows = []
    for t in tasks:
        b, row, v, h = E.acquire(S, t, bank, "omp", None); rows.append(row)
        if grow: bank = b
    sup = [r for r in rows if r["tag"] not in ("dense", "cubic", "hidden")]
    return dict(kind=kind, n=n, k=k, grow=grow, qualified=sum(r["cert"] and r["exam"] == 32 for r in sup),
                n_supported=len(sup), total=sum(r["total"] for r in sup), all_total=sum(r["total"] for r in rows),
                false_accept=sum(r["accepted"] and not r["cert"] for r in rows), bank=len(bank),
                by_tag={tag: sum(r["total"] for r in rows if r["tag"] == tag) for tag in sorted({r["tag"] for r in rows})})


if __name__ == "__main__":
    jobs = [(kind, n, k, g) for kind in ("GF1", "GF2") for n in (20, 64) for k in range(1, 6) for g in (False, True)]
    out = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run, jobs):
            out.append(r); print(json.dumps({x: r[x] for x in ("kind", "n", "k", "grow", "qualified", "total", "false_accept")}), flush=True)
    Path(__file__).with_name("gap01_followup.json").write_text(json.dumps(out, indent=1))
