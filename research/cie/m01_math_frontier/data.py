"""CIE-M01 data layer: seeded generation, tokenizer, decontamination, batching.

Generation reuses the unmodified DeepMind ``mathematics_dataset`` package
(``generate.init_modules(train_split=True)`` + ``generate.sample_from_module``),
exactly as ``generate_to_file`` does, but with fixed seeds per
(regime, module, shard) so that every file is reproducible, and with
multiprocessing so generation is parallel.  No generator code is patched.

Usage:
  python data.py throughput --n 20             # measure generator speed
  python data.py generate --out DIR --per_train_module N --per_test_module M
  python data.py manifest --out DIR            # sha256 of every file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

# --------------------------------------------------------------------------
# Tokenizer (character level).  Vocabulary = generator character set + specials
# --------------------------------------------------------------------------
import string

PAD, BOS, SEP, EOS = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<sep>", "<eos>"]
CHARS = [" "] + list(string.ascii_letters + string.digits + string.punctuation)
ITOS = SPECIALS + CHARS
STOI = {c: i for i, c in enumerate(ITOS) if i >= len(SPECIALS)}
VOCAB_SIZE = len(ITOS)  # 4 + 95 = 99
DIGIT_IDS = {STOI[d] for d in string.digits}
MAX_Q, MAX_A = 160, 30
MAX_LEN = 1 + MAX_Q + 1 + MAX_A + 1  # bos q sep a eos = 193


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids) -> str:
    out = []
    for i in ids:
        i = int(i)
        if i == EOS:
            break
        if i >= len(SPECIALS):
            out.append(ITOS[i])
    return "".join(out)


def digit_positions(ids: np.ndarray) -> np.ndarray:
    """Abacus-style index: 1-based position of each digit inside its run of
    consecutive digits (counted from the run's most significant digit);
    0 for non-digits.  Computed from the token stream only, so it is available
    identically at train and at greedy-decoding time."""
    ids = np.asarray(ids)
    is_d = np.isin(ids, list(DIGIT_IDS))
    out = np.zeros(ids.shape, dtype=np.int64)
    flat_d = is_d.reshape(-1, ids.shape[-1])
    flat_o = out.reshape(-1, ids.shape[-1])
    for r in range(flat_d.shape[0]):
        c = 0
        row = flat_d[r]
        for t in range(row.shape[0]):
            c = c + 1 if row[t] else 0
            flat_o[r, t] = c
    return out


# --------------------------------------------------------------------------
# Seeded generation (driver around the unmodified generator)
# --------------------------------------------------------------------------
REGIME_SEED = {"train-easy": 11, "train-medium": 12, "train-hard": 13,
               "interpolate": 21, "extrapolate": 31}


def _init_generator(per_train, per_test):
    from absl import flags
    from mathematics_dataset import generate  # noqa: F401  (defines flags)
    if not flags.FLAGS.is_parsed():
        flags.FLAGS([sys.argv[0], f"--per_train_module={per_train}",
                     f"--per_test_module={per_test}"])
    generate.init_modules(train_split=True)
    return generate


def _seed_for(regime, module, shard):
    return (REGIME_SEED[regime] * 1_000_003 + zlib.crc32(module.encode()) * 7919 + shard) % (2**31 - 1)


def _job(args):
    regime, module_name, shard, n, per_train, per_test, out_path = args
    import warnings
    warnings.filterwarnings("ignore")
    gen = _init_generator(per_train, per_test)
    module = gen.filtered_modules[regime][module_name]
    seed = _seed_for(regime, module_name, shard)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    t0 = time.time()
    dropped = errors = 0
    with open(out_path, "w") as f:
        written = 0
        while written < n:
            try:
                problem, d = gen.sample_from_module(module)
            except AssertionError:
                # Upstream generator occasionally fails an internal assertion
                # (sample/polynomials.py:integers_with_sum).  The draw is
                # rejected and resampled (like over-long questions) and counted.
                errors += 1
                continue
            dropped += d
            f.write(str(problem.question) + "\n" + str(problem.answer) + "\n")
            written += 1
    return regime, module_name, shard, n, (dropped, errors), time.time() - t0


def module_names(regime):
    gen = _init_generator(3, 1)
    return list(gen.filtered_modules[regime].keys())


def generate_all(out, per_train_module, per_test_module, shard_size, workers,
                 regimes=None):
    regimes = regimes or list(REGIME_SEED)
    jobs = []
    for regime in regimes:
        n_total = per_train_module // 3 if regime.startswith("train") else per_test_module
        d = os.path.join(out, regime)
        os.makedirs(d, exist_ok=True)
        for m in module_names(regime):
            for shard, start in enumerate(range(0, n_total, shard_size)):
                n = min(shard_size, n_total - start)
                p = os.path.join(d, f"{m}.{shard:04d}.txt")
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    continue  # resumable
                jobs.append((regime, m, shard, n, per_train_module, per_test_module, p + ".tmp"))
    # largest/slowest first is unknown; shuffle deterministically for balance
    random.Random(0).shuffle(jobs)
    t0 = time.time()
    log = open(os.path.join(out, "generation_log.jsonl"), "a")
    with Pool(workers) as pool:
        for i, (regime, m, shard, n, dropped, dt) in enumerate(
                pool.imap_unordered(_job, jobs)):
            final = os.path.join(out, regime, f"{m}.{shard:04d}.txt")
            os.replace(final + ".tmp", final)
            rec = dict(regime=regime, module=m, shard=shard, n=n, dropped=dropped[0], assertion_rejects=dropped[1],
                       seconds=round(dt, 3), seed=_seed_for(regime, m, shard))
            log.write(json.dumps(rec) + "\n"); log.flush()
            if i % 50 == 0:
                print(f"[gen] {i+1}/{len(jobs)} jobs, {time.time()-t0:.0f}s", flush=True)
    print(f"[gen] done {len(jobs)} jobs in {time.time()-t0:.0f}s", flush=True)


def read_pairs(path):
    with open(path) as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    assert len(lines) % 2 == 0, path
    return list(zip(lines[0::2], lines[1::2]))


def load_regime(out, regime, limit_per_module=None):
    """Returns {module: [(q, a), ...]} for a regime (shards concatenated in order)."""
    d = os.path.join(out, regime)
    res = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"):
            continue
        m = fn.split(".")[0]
        res.setdefault(m, []).extend(read_pairs(os.path.join(d, fn)))
    if limit_per_module:
        res = {m: v[:limit_per_module] for m, v in res.items()}
    return res


def qhash(q: str) -> str:
    return hashlib.sha1(q.encode()).hexdigest()[:16]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(out):
    rows = {}
    for root, _, files in os.walk(out):
        for fn in sorted(files):
            if fn.endswith(".txt"):
                p = os.path.join(root, fn)
                rows[os.path.relpath(p, out)] = sha256_file(p)
    return dict(sorted(rows.items()))


# --------------------------------------------------------------------------
# Training cache: tokenized, decontaminated against interpolate+extrapolate
# --------------------------------------------------------------------------
def build_train_cache(out, cache_path):
    test_hashes = set()
    for regime in ("interpolate", "extrapolate"):
        for m, pairs in load_regime(out, regime).items():
            test_hashes.update(qhash(q) for q, _ in pairs)
    toks, offs, mods, removed = [], [0], [], 0
    hashes = []
    names = []
    for regime in ("train-easy", "train-medium", "train-hard"):
        for m, pairs in load_regime(out, regime).items():
            if m not in names:
                names.append(m)
            mi = names.index(m)
            for q, a in pairs:
                h = qhash(q)
                if h in test_hashes:
                    removed += 1
                    continue
                seq = [BOS] + encode(q) + [SEP] + encode(a) + [EOS]
                toks.extend(seq)
                offs.append(len(toks))
                mods.append(mi)
                hashes.append(h)
    np.savez(cache_path, toks=np.array(toks, dtype=np.uint8),
             offs=np.array(offs, dtype=np.int64), mods=np.array(mods, dtype=np.int16),
             hashes=np.array(hashes), names=np.array(names))
    return dict(examples=len(mods), removed_overlap=removed, tokens=len(toks))


class TrainStream:
    """Seeded uniform sampling (with reshuffled epochs) from the cache."""

    def __init__(self, cache_path, seed):
        z = np.load(cache_path)
        self.toks, self.offs = z["toks"], z["offs"]
        self.n = len(self.offs) - 1
        self.rng = np.random.default_rng(seed)
        self.perm = self.rng.permutation(self.n)
        self.pos = 0

    def state(self):
        return dict(rng=self.rng.bit_generator.state, perm=self.perm, pos=self.pos)

    def load_state(self, s):
        self.rng.bit_generator.state = s["rng"]
        self.perm, self.pos = s["perm"], s["pos"]

    def _draw(self, n):
        idx = []
        while len(idx) < n:
            take = min(n - len(idx), self.n - self.pos)
            idx.extend(self.perm[self.pos:self.pos + take])
            self.pos += take
            if self.pos >= self.n:
                self.perm = self.rng.permutation(self.n)
                self.pos = 0
        return idx

    def bucketed_batches(self, bs, pool=32):
        """Draw pool*bs examples, sort by length, cut into `pool` batches and
        shuffle them (length bucketing: same data distribution, less padding)."""
        idx = self._draw(bs * pool)
        lens = np.array([self.offs[i + 1] - self.offs[i] for i in idx])
        order = np.argsort(lens, kind="stable")
        idx = [idx[i] for i in order]
        chunks = [idx[i * bs:(i + 1) * bs] for i in range(pool)]
        perm = self.rng.permutation(pool)
        return [self._collate(chunks[p]) for p in perm]

    def _collate(self, idx):
        seqs = [self.toks[self.offs[i]:self.offs[i + 1]] for i in idx]
        L = max(len(s) for s in seqs)
        x = np.full((len(idx), L), PAD, dtype=np.int64)
        lossmask = np.zeros((len(idx), L), dtype=np.float32)
        for r, s in enumerate(seqs):
            x[r, :len(s)] = s
            sep = int(np.where(s == SEP)[0][0])
            lossmask[r, sep:len(s) - 1] = 1.0  # predict answer chars + eos
        return x, lossmask

    def next_batch(self, bs):
        idx = []
        while len(idx) < bs:
            take = min(bs - len(idx), self.n - self.pos)
            idx.extend(self.perm[self.pos:self.pos + take])
            self.pos += take
            if self.pos >= self.n:
                self.perm = self.rng.permutation(self.n)
                self.pos = 0
        seqs = [self.toks[self.offs[i]:self.offs[i + 1]] for i in idx]
        L = max(len(s) for s in seqs)
        x = np.full((bs, L), PAD, dtype=np.int64)
        lossmask = np.zeros((bs, L), dtype=np.float32)
        for r, s in enumerate(seqs):
            x[r, :len(s)] = s
            sep = int(np.where(s == SEP)[0][0])
            lossmask[r, sep:len(s) - 1] = 1.0  # predict answer chars + eos
        return x, lossmask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["throughput", "generate", "manifest", "cache"])
    ap.add_argument("--out", default="/home/user/m01_data")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--per_train_module", type=int, default=30000)
    ap.add_argument("--per_test_module", type=int, default=1000)
    ap.add_argument("--shard_size", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regimes", default="")
    a = ap.parse_args()
    if a.cmd == "throughput":
        rows = []
        for regime in ("train-hard", "interpolate", "extrapolate"):
            for m in module_names(regime):
                p = f"/tmp/_tp_{regime}_{m}.txt"
                r = _job((regime, m, 0, a.n, 3, 1, p))
                rows.append(dict(regime=regime, module=m, per_sec=round(a.n / r[5], 1)))
                os.remove(p)
        tot = {}
        for r in rows:
            tot.setdefault(r["regime"], []).append(r["per_sec"])
        for r in sorted(rows, key=lambda r: r["per_sec"])[:12]:
            print(r)
        for k, v in tot.items():
            secs_per_ex = np.mean([1 / x for x in v])
            print(f"{k}: mean {1/secs_per_ex:.1f} ex/s/core (harmonic over {len(v)} modules), min {min(v)}")
    elif a.cmd == "generate":
        generate_all(a.out, a.per_train_module, a.per_test_module, a.shard_size,
                     a.workers, a.regimes.split(",") if a.regimes else None)
    elif a.cmd == "manifest":
        print(json.dumps(manifest(a.out), indent=0))
    elif a.cmd == "cache":
        print(build_train_cache(a.out, os.path.join(a.out, "train_cache.npz")))


if __name__ == "__main__":
    main()
