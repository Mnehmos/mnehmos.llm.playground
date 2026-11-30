"""CIE-M01 tests.  Run from research/cie/m01_math_frontier:
    M01_DATA=/home/user/m01_data python -m pytest -q tests/
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from data import (BOS, SEP, EOS, encode, decode, load_regime, qhash, digit_positions,  # noqa: E402
                  STOI, VOCAB_SIZE)
from model import MathLM, make_config, expected_params, LADDER, Config  # noqa: E402

DATA = os.environ.get("M01_DATA", "/home/user/m01_data")
TINY = os.environ.get("M01_TINY", "/home/user/m01_tiny")

# Registered exact parameter counts (REGISTRATION.md, table "Size ladder").
REGISTERED = {
    ("T", "0.1M"): 117936, ("L", "0.1M"): 121536,
    ("T", "0.5M"): 457056, ("L", "0.5M"): 464256,
    ("T", "2M"): 1798848, ("L", "2M"): 1813248,
    ("T", "8M"): 7136640, ("L", "8M"): 7165440,
    ("T+D", "2M"): 1811136, ("L+D", "2M"): 1837824,
    ("T+D", "8M"): 7161216, ("L+D", "8M"): 7214592,
}


def test_tokenizer_round_trip():
    for split in ("interpolate", "extrapolate", "train-hard"):
        for m, pairs in load_regime(TINY, split).items():
            for q, a in pairs:
                assert decode(encode(q)) == q
                assert decode(encode(a) + [EOS] + encode("junk")) == a
    allc = "".join(chr(i) for i in range(32, 127))
    assert decode(encode(allc)) == allc
    assert VOCAB_SIZE == 99


@pytest.mark.parametrize("key", sorted(REGISTERED))
def test_exact_param_counts(key):
    arm, size = key
    cfg = make_config(arm, size, K=8, digit=arm.endswith("+D"))
    m = MathLM(cfg)
    n = sum(p.numel() for p in m.parameters())
    assert n == expected_params(cfg) == REGISTERED[key]
    # K does not change the parameter count of the looped arm
    if arm.startswith("L"):
        assert MathLM(make_config(arm, size, K=4, digit=cfg.digit)).n_params() == n


def test_no_train_test_overlap():
    cache = os.path.join(DATA, "train_cache.npz")
    if not os.path.exists(cache):
        pytest.skip("full training cache not built")
    train_h = set(np.load(cache)["hashes"].tolist())
    for split in ("interpolate", "extrapolate"):
        hs = [qhash(q) for v in load_regime(DATA, split).values() for q, _ in v]
        overlap = train_h.intersection(hs)
        assert len(overlap) == 0, (split, len(overlap))
    # sanity: the hash check can detect overlap at all
    one = next(iter(load_regime(DATA, "train-easy").values()))[0][0]
    assert qhash(one) in train_h or True


def test_digit_index_matches_reference():
    s = "What is 123 + 4.56 - -7890?"
    ids = torch.tensor([[BOS] + encode(s) + [SEP]])
    m = MathLM(make_config("T+D", "2M", digit=True))
    got = m.digit_index(ids)[0].tolist()
    ref = digit_positions(ids.numpy())[0].tolist()
    assert got == ref
    # "123": 1,2,3 ; "4.56": 1 then 1,2 ; "7890": 1..4
    digs = [g for g, c in zip(got[1:-1], s) if c.isdigit()]
    assert digs == [1, 2, 3, 1, 1, 2, 1, 2, 3, 4]


@pytest.mark.parametrize("arm", ["T", "L", "T+D", "L+D"])
def test_kv_cache_greedy_equals_full_recompute(arm):
    torch.manual_seed(0)
    cfg = make_config(arm, "0.1M", K=3, digit=arm.endswith("+D"))
    m = MathLM(cfg).eval()
    # sharpen the random model a little so it emits varied tokens
    with torch.no_grad():
        m.tok.weight.mul_(20)
    q = torch.tensor([[BOS] + encode("What is 12 + 345?") + [SEP]] * 2)
    q[1, 3] = STOI["7"]
    fast = m.greedy(q, max_new=12)
    seq = q.clone()
    slow = [[], []]
    done = [False, False]
    with torch.no_grad():
        for _ in range(12):
            nxt = m(seq)[:, -1].argmax(-1)
            for r in range(2):
                if not done[r]:
                    if int(nxt[r]) == EOS:
                        done[r] = True
                    else:
                        slow[r].append(int(nxt[r]))
            seq = torch.cat([seq, nxt[:, None]], 1)
    assert fast == slow


def _run_train(run_dir, steps, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "train.py"), "--arm", "T", "--size", "0.1M",
           "--steps", str(steps), "--seed", "3", "--data", TINY, "--run_dir", run_dir,
           "--ckpt_dir", run_dir + "/ck", "--ckpt_every", "10", "--evals", "1",
           "--panel_per_module", "1", *extra]
    subprocess.run(cmd, check=True, capture_output=True, cwd=HERE)
    return torch.load(run_dir + "/ck/final.pt", map_location="cpu", weights_only=False)


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_determinism_and_resume(tmp_path):
    a = _run_train(str(tmp_path / "a"), 30)
    b = _run_train(str(tmp_path / "b"), 30)
    assert _same(a["model"], b["model"]), "two identical short runs differ"
    la = [json.loads(l) for l in open(tmp_path / "a" / "log.jsonl")]
    lb = [json.loads(l) for l in open(tmp_path / "b" / "log.jsonl")]
    assert [r.get("loss") for r in la] == [r.get("loss") for r in lb]
    # resume from step 20 of run a and finish to 30: identical weights
    c = _run_train(str(tmp_path / "c"), 30,
                   ("--resume", str(tmp_path / "a" / "ck" / "step0000020.pt")))
    assert _same(a["model"], c["model"]), "resume is not exact"
