"""Run a registered phase: a queue of (train -> score interpolate -> score
extrapolate) jobs, --parallel at a time, one Torch thread each.

  python orchestrate.py --phase grid|p1|p2|p3 [--parallel 4]

Each job is idempotent (skipped if its outputs exist) and writes everything
under runs/<run_id>/.  Extrapolation is scored exactly once per finished run,
after training, from the final checkpoint (no checkpoint selection).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import threading

# At most 2 concurrent 8M evaluations: 4 at once exceeded the 15 GB memory cgroup (OOM kill).
BIG_EVAL = threading.Semaphore(2)
# CPU slots: one per core; a thread waiting for BIG_EVAL holds no CPU slot.
CPU = threading.Semaphore(4)

HERE = os.path.dirname(os.path.abspath(__file__))
REG = json.load(open(os.path.join(HERE, "registered_plan.json")))
PY = sys.executable


def lr_for(arm, size, lr_ref):
    """Registered LR transfer: lr = lr*(0.5M) * sqrt(d_0.5M / d_size)."""
    from model import LADDER
    base = arm[0]
    d = LADDER[size][base][0]
    d_ref = LADDER["0.5M"][base][0]
    return lr_ref * math.sqrt(d_ref / d)


def steps_for(arm, size, K, cpu_s):
    key = f"{arm}|{size}|K{K if arm.startswith('L') else 1}"
    ex_s = REG["throughput_train_ex_per_cpu_s"][key]
    return max(1, int(cpu_s * ex_s / 64))


def run(cmd, log):
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n"); f.flush()
        with CPU:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    return r.returncode


def job(j):
    rd = os.path.join(HERE, "runs", j["id"])
    os.makedirs(rd, exist_ok=True)
    log = os.path.join(rd, "stdout.log")
    t0 = time.time()
    if not os.path.exists(os.path.join(rd, "summary.json")):
        cmd = [PY, "train.py", "--arm", j["arm"], "--size", j["size"], "--K", str(j["K"]),
               "--seed", str(j["seed"]), "--lr", repr(j["lr"]), "--steps", str(j["steps"]),
               "--run_dir", rd, "--ckpt_every", str(j.get("ckpt_every", 100)), "--evals", "5"]
        # Resume after an interruption (machine restart) from the latest
        # checkpoint; resume is bit-exact (tests/test_m01.py).  Log lines past the
        # checkpoint step are moved to log.pre_interrupt.jsonl, and the event is recorded.
        ckd = os.path.join("/home/user/m01_ckpt", j["id"])
        cks = sorted(f for f in os.listdir(ckd) if f.startswith("step")) if os.path.isdir(ckd) else []
        if cks:
            resume = os.path.join(ckd, cks[-1])
            rstep = int(cks[-1][4:11])
            lp = os.path.join(rd, "log.jsonl")
            if os.path.exists(lp):
                lines = open(lp).read().splitlines()
                os.replace(lp, os.path.join(rd, f"log.pre_interrupt_{int(time.time())}.jsonl"))
                with open(lp, "w") as f:
                    for l in lines:
                        if json.loads(l)["step"] <= rstep:
                            f.write(l + "\n")
            with open(os.path.join(HERE, "runs", "interruptions.jsonl"), "a") as f:
                f.write(json.dumps(dict(id=j["id"], resumed_from=resume, step=rstep, t=time.time())) + "\n")
            cmd += ["--resume", resume]
        elif os.path.exists(os.path.join(rd, "log.jsonl")):
            os.replace(os.path.join(rd, "log.jsonl"), os.path.join(rd, f"log.pre_interrupt_{int(time.time())}.jsonl"))
            with open(os.path.join(HERE, "runs", "interruptions.jsonl"), "a") as f:
                f.write(json.dumps(dict(id=j["id"], resumed_from=None, note="restarted from scratch, no checkpoint")) + "\n")
        rc = run(cmd, log)
        if rc != 0:
            return dict(j, status=f"train_failed rc={rc}")
    ck = json.load(open(os.path.join(rd, "summary.json")))["final_ckpt"]
    for split, start, n in j["scores"]:
        out = os.path.join(rd, f"score_{split}_{start}_{n}.json")
        if os.path.exists(out):
            continue
        preds = out.replace(".json", ".preds.jsonl")
        cmd = [PY, "evaluate.py", "--ckpt", ck, "--split", split, "--start", str(start),
               "--per_module", str(n), "--out", out, "--preds", preds]
        if j["size"] == "8M":
            with BIG_EVAL:
                rc = run(cmd, log)
        else:
            rc = run(cmd, log)
        if rc != 0:
            return dict(j, status=f"eval_failed {split} rc={rc}")
    return dict(j, status="ok", wall_s=round(time.time() - t0))


def build(phase):
    P = REG["phases"][phase]
    jobs = []
    for spec in P["jobs"]:
        arm, size, seed = spec["arm"], spec["size"], spec["seed"]
        K = spec.get("K", REG.get("selected", {}).get("K", 8)) if arm.startswith("L") else 1
        if "lr" in spec:
            lr = spec["lr"]
        else:
            lr = lr_for(arm, size, REG["selected"]["lr_ref"][arm[0]])
        steps = steps_for(arm, size, K, P["cpu_s"])
        jid = f"{phase}_{arm.replace('+', 'p')}_{size}_K{K}_lr{lr:.2e}_s{seed}"
        jobs.append(dict(id=jid, arm=arm, size=size, K=K, seed=seed, lr=lr, steps=steps,
                         scores=P["scores"], ckpt_every=P.get("ckpt_every", 100)))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    phases = a.phase.split(",")
    jobs = []
    for ph in phases:
        for j in build(ph):
            j["phase"] = ph
            jobs.append(j)
    # L runs decode slowest: start them first for packing (8M first)
    order = {"8M": 0, "2M": 1, "0.5M": 2, "0.1M": 3}
    jobs.sort(key=lambda j: (0 if j["arm"][0] == "L" else 1, order[j["size"]]))
    for j in jobs:
        print(json.dumps({k: j[k] for k in ("id", "steps", "lr")}), flush=True)
    if a.dry:
        return
    os.environ["OMP_NUM_THREADS"] = "1"
    global CPU
    CPU = threading.Semaphore(a.parallel)
    with ThreadPoolExecutor(2 * a.parallel) as ex:
        for r in ex.map(job, jobs):
            print(json.dumps(dict(id=r["id"], status=r["status"], wall_s=r.get("wall_s"))), flush=True)
            with open(os.path.join(HERE, "runs", "ledger.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
