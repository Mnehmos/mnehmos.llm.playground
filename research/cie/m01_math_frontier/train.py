"""CIE-M01 training.

  python train.py --arm T --size 0.5M --seed 0 --lr 1e-3 --steps 2000 --run_dir runs/X

The compute budget is registered in CPU-hours and converted to a fixed number
of updates per configuration from the measured throughput table
(REGISTRATION.md), so a run's schedule does not depend on wall-clock jitter and
the run is deterministic given (config, seed, threads).  Actual CPU and wall
time are logged.  Training CPU time excludes dev-panel evaluation and
checkpoint I/O, which are timed separately.

Checkpoints (model, optimizer, scheduler, RNG, data-stream state) are written
every --ckpt_every updates to --ckpt_dir (outside Git).  Retention: the latest
3 rolling checkpoints, every --keep_every-th update permanently, and final.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import TrainStream, load_regime, sha256_file
from evaluate import score
from model import MathLM, make_config


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def masked_loss(model, x, lm, train_offset=True):
    logits = model(x[:, :-1], train_offset=train_offset)
    tgt = x[:, 1:]
    m = lm[:, :-1]
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
    return (ce * m.reshape(-1)).sum() / m.sum()


def rng_state(stream, pending):
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), py=random.getstate(),
                stream=stream.state(), pending=pending)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)            # T, L, T+D, L+D
    ap.add_argument("--size", required=True)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data", default="/home/user/m01_data")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ckpt_dir", default="")
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--keep_every", type=int, default=1000)
    ap.add_argument("--evals", type=int, default=10, help="dev-panel evaluations per run")
    ap.add_argument("--panel_per_module", type=int, default=10)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    os.makedirs(a.run_dir, exist_ok=True)
    ckpt_dir = a.ckpt_dir or os.path.join("/home/user/m01_ckpt", os.path.basename(a.run_dir.rstrip("/")))
    os.makedirs(ckpt_dir, exist_ok=True)

    cfg = make_config(a.arm, a.size, K=a.K, digit=a.arm.endswith("+D"))
    model = MathLM(cfg)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd),
                             dict(params=no_decay, weight_decay=0.0)],
                            lr=a.lr, betas=(0.9, 0.98), eps=1e-8)
    warmup = max(1, int(a.warmup_frac * a.steps))
    stream = TrainStream(os.path.join(a.data, "train_cache.npz"), seed=1000 + a.seed)
    panel = load_regime(a.data, "interpolate")
    panel = {m: v[:a.panel_per_module] for m, v in panel.items()}

    meta = dict(args=vars(a), config=cfg.to_dict(), n_params=model.n_params(),
                torch=torch.__version__, warmup=warmup)
    step, pending = 0, []
    train_cpu, train_wall, eval_cpu, n_ex, n_tok = 0.0, 0.0, 0.0, 0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        torch.set_rng_state(ck["rng"]["torch"]); np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["py"]); stream.load_state(ck["rng"]["stream"])
        pending = ck["rng"]["pending"]
        train_cpu, train_wall, eval_cpu, n_ex, n_tok = ck["counters"]
    with open(os.path.join(a.run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    logf = open(os.path.join(a.run_dir, "log.jsonl"), "a")
    print(f"[train] {a.arm} {a.size} K={cfg.n_loop} seed={a.seed} lr={a.lr} params={model.n_params()} steps={a.steps}", flush=True)
    eval_at = set(int(round(a.steps * (i + 1) / a.evals)) for i in range(a.evals))
    manifest = []
    loss_ema, diverged = None, False

    def save(tag):
        ck = dict(model=model.state_dict(), opt=opt.state_dict(), step=step,
                  sched=dict(peak=a.lr, warmup=warmup, total=a.steps),
                  rng=rng_state(stream, pending), config=cfg.to_dict(), args=vars(a),
                  counters=(train_cpu, train_wall, eval_cpu, n_ex, n_tok))
        p = os.path.join(ckpt_dir, f"{tag}.pt")
        torch.save(ck, p)
        return p

    model.train()
    win_c, win_w, win_tok, win_loss, win_n = 0.0, 0.0, 0, 0.0, 0
    while step < a.steps:
        c0, w0 = time.process_time(), time.time()
        if not pending:
            pending = stream.bucketed_batches(a.bs)
        x, lm = pending.pop(0)
        x, lm = torch.from_numpy(x), torch.from_numpy(lm)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, warmup)
        loss = masked_loss(model, x, lm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        dc, dw = time.process_time() - c0, time.time() - w0
        train_cpu += dc; train_wall += dw
        ntok = int((x != 0).sum())
        n_ex += x.shape[0]; n_tok += ntok
        win_c += dc; win_w += dw; win_tok += ntok; win_loss += loss.item(); win_n += 1
        lv = loss.item()
        if not math.isfinite(lv):
            diverged = True
        if step % 50 == 0 or step == a.steps or diverged:
            rec = dict(step=step, loss=win_loss / win_n, lr=opt.param_groups[0]["lr"],
                       grad_norm=float(gn), tok_per_s=win_tok / max(win_w, 1e-9),
                       ex=n_ex, train_cpu_s=round(train_cpu, 1))
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            win_c = win_w = win_loss = 0.0; win_tok = win_n = 0
        if step in eval_at and not diverged:
            e0 = time.process_time()
            acc, _ = score(model, panel)
            model.train()
            eval_cpu += time.process_time() - e0
            rec = dict(step=step, panel_interp_acc=acc, train_cpu_s=round(train_cpu, 1))
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"[train] step {step}/{a.steps} loss {lv:.4f} panel_interp {acc:.4f} cpu {train_cpu:.0f}s", flush=True)
        if step % a.ckpt_every == 0 or step == a.steps or diverged:
            p = save(f"step{step:07d}")
            keep = step % a.keep_every == 0 or step == a.steps or diverged
            manifest.append(dict(step=step, path=p, keep=keep))
            rolling = [m for m in manifest if not m["keep"] and os.path.exists(m["path"])]
            for m in rolling[:-3]:
                os.remove(m["path"])
        if diverged:
            print(f"[train] DIVERGED at step {step} (loss={lv})", flush=True)
            break

    final = save("final")
    manifest_out = []
    for m in manifest + [dict(step=step, path=final, keep=True)]:
        if os.path.exists(m["path"]):
            manifest_out.append(dict(step=m["step"], path=m["path"], sha256=sha256_file(m["path"])))
    summary = dict(meta, steps_done=step, diverged=diverged, train_cpu_s=round(train_cpu, 1),
                   train_wall_s=round(train_wall, 1), eval_cpu_s=round(eval_cpu, 1),
                   examples_seen=n_ex, tokens_seen=n_tok, final_ckpt=final,
                   ckpt_manifest=manifest_out)
    with open(os.path.join(a.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[train] done step={step} train_cpu={train_cpu:.0f}s examples={n_ex} diverged={diverged}", flush=True)


if __name__ == "__main__":
    main()
