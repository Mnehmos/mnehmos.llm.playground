"""Throughput calibration: train each config for --seconds of CPU at 1 thread
(length-bucketed batches of 64, as in train.py) and time greedy decoding of a
fixed set of interpolate and extrapolate questions.  Output: JSON lines."""
import argparse, json, time, sys
import torch
from data import TrainStream, load_regime
from evaluate import score
from model import MathLM, make_config
from train import masked_loss

ap = argparse.ArgumentParser()
ap.add_argument("--arm"); ap.add_argument("--size"); ap.add_argument("--K", type=int, default=8)
ap.add_argument("--seconds", type=float, default=40); ap.add_argument("--data", default="/home/user/m01_tiny")
a = ap.parse_args()
torch.set_num_threads(1); torch.manual_seed(0)
m = MathLM(make_config(a.arm, a.size, K=a.K, digit=a.arm.endswith("+D")))
opt = torch.optim.AdamW(m.parameters(), 1e-3)
st = TrainStream(f"{a.data}/train_cache.npz", 0)
pend = []; n = 0; steps = 0; c_start = None
while True:
    if not pend: pend = st.bucketed_batches(64)
    x, lm = pend.pop(0); x = torch.from_numpy(x); lm = torch.from_numpy(lm)
    loss = masked_loss(m, x, lm); opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    if steps == 3: c_start = time.process_time(); n = 0
    elif steps > 3: n += 64
    if c_start and time.process_time() - c_start > a.seconds: break
tr = n / (time.process_time() - c_start)
res = dict(arm=a.arm, size=a.size, K=a.K, params=m.n_params(), train_ex_per_cpu_s=round(tr, 2))
for split in ("interpolate", "extrapolate"):
    d = {k: v[:4] for k, v in load_regime(a.data, split).items()}
    c0 = time.process_time(); score(m, d); dt = time.process_time() - c0
    res[f"{split[:6]}_q_per_cpu_s"] = round(sum(len(v) for v in d.values()) / dt, 2)
print(json.dumps(res), flush=True)
