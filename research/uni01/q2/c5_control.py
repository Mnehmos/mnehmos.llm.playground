"""C5 disclosed post-registration control (added at b2 supervision): agreement between two
independent rank-384 sketches of the SAME state (the parent). Distinguishes sketch instability
from developmental rotation in the overlap measure. -> results/c5/sketch_stability.json"""
import json, os, time
import numpy as np
import c5

st = c5.state_io.load(os.path.join(c5.HERE, "..", "state", c5.PARENT)); r0 = st.theta
F, prot = c5.Flat(r0), c5.prot_set()
U0, _ = c5.load("U0.pkl"); P0 = c5.load("P0.pkl")
t = time.process_time()
U2, s2 = c5.sketch(r0, F, prot, c5.K, seed=2); U2 = U2.astype(np.float32)
R = {"overlap_seed0_vs_seed2": {k: c5.overlap(U0[:, :k], U2[:, :k]) for k in (32, 128, 384)},
     "capture_seed2": c5.capture(U2, P0), "capture_seed0": c5.capture(U0, P0),
     "capture_union_768": c5.capture(np.linalg.qr(np.hstack([U0, U2]).astype(np.float64))[0], P0),
     "cpu_s": round(time.process_time() - t, 1), "passes": c5.K * c5.toks(prot)}
json.dump(R, open(os.path.join(c5.OUT, "sketch_stability.json"), "w"), indent=1)
print(R)
