"""Build registered_plan.json and the throughput table in REGISTRATION.md from
results/calibration.jsonl.  Run once, before any training."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cal = [json.loads(l) for l in open(os.path.join(HERE, "results", "calibration.jsonl"))]
tp = {f"{c['arm']}|{c['size']}|K{c['K'] if c['arm'].startswith('L') else 1}": c["train_ex_per_cpu_s"] for c in cal}

D1 = [("interpolate", 0, 1000), ("extrapolate", 0, 1000)]
plan = dict(
    throughput_train_ex_per_cpu_s=tp,
    selected={},  # filled after the grid by select_grid.py (lr_ref per base arm, K)
    phases=dict(
        grid=dict(cpu_s=900, scores=[("interpolate", 0, 200)],
                  jobs=[dict(arm="T", size="0.5M", seed=100, lr=lr) for lr in (3e-4, 1e-3, 3e-3)] +
                       [dict(arm="L", size="0.5M", seed=100, lr=lr, K=K) for K in (4, 8) for lr in (3e-4, 1e-3, 3e-3)]),
        p1=dict(cpu_s=1800, scores=D1,
                jobs=[dict(arm=a, size=s, seed=sd) for s in ("0.1M", "0.5M", "2M", "8M") for a in ("T", "L") for sd in (0, 1)]),
        p2=dict(cpu_s=1800, scores=D1,
                jobs=[dict(arm=a, size=s, seed=sd) for s in ("2M", "8M") for a in ("T+D", "L+D") for sd in (0, 1)]),
        p3=dict(cpu_s=7200, ckpt_every=500,
                scores=[("interpolate", 0, 2000), ("extrapolate", 0, 2000)],
                jobs=[]),  # filled by the registered Phase 3 rule
    ),
)
json.dump(plan, open(os.path.join(HERE, "registered_plan.json"), "w"), indent=1)

rows = ["| Arm | Size | K | Params | Train ex / CPU-s | Interp decode q / CPU-s | Extrap decode q / CPU-s | Steps @ 900 s | Steps @ 1,800 s | Steps @ 7,200 s |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for c in cal:
    ex = c["train_ex_per_cpu_s"]
    rows.append(f"| {c['arm']} | {c['size']} | {c['K'] if c['arm'].startswith('L') else 1} | {c['params']:,} | {ex} | "
                f"{c['interp_q_per_cpu_s']} | {c['extrap_q_per_cpu_s']} | {int(900*ex/64)} | {int(1800*ex/64)} | {int(7200*ex/64)} |")
note = ("\nMeasured by `calibrate.py`, 60 CPU-s of training per configuration, 1 thread, 4 configurations "
        "running at once, on the full training cache. Decode throughput uses untrained weights on "
        "4 questions per module, so it is a rough guide only: untrained models often decode all 31 tokens.\n")
p = os.path.join(HERE, "REGISTRATION.md")
s = open(p).read().replace("THROUGHPUT_TABLE", "\n".join(rows) + "\n" + note)
open(p, "w").write(s)
print("\n".join(rows))
