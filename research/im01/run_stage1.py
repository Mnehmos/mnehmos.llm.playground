"""CIE-IM01 Stage 1 driver (IM01_REGISTRATION.md §3-§6).

    python run_stage1.py sweep      # IM-T and IM-H capability-size sweeps (select panel only)
    python run_stage1.py qualify    # canonical selection by the registered rule; one-time qualification; certificates
    python run_stage1.py negative   # Proposition 1 negative control (single-pass MUL cell)
"""
from __future__ import annotations

import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from im01 import account as AC, bench as BN, cells as CE, machine as MA, train as TR, verify as VE  # noqa: E402

OUT = Path(__file__).parent / "runs/stage1"
MODELS = Path(__file__).parent / "models"
SEEDS = (0, 1, 2)
T_GRID = [(h, m) for h in (4, 8, 16, 32) for m in (1, 2, 4)]
H_GRID = [4, 8, 16]


def select_eval(cell):
    mach = MA.Machine(cell); res = {}
    for L in (8, 32, 128):
        for op in BN.SINGLE_PASS:
            A, B, C, M = BN.panel("select", op, L, 256); ok, n = VE.evaluate(mach, op, A, B, C, M, L); res[f"{op}|{L}"] = ok / n
    for op in BN.OPS:
        A, B, C, M = BN.panel("select", op, 8, 256); ok, n = VE.evaluate(mach, op, A, B, C, M, 8); res[f"{op}|8all"] = ok / n
    res["qualified_select"] = all(v == 1.0 for v in res.values())
    return res


def make_cell(kind, cfg, seed):
    if kind in ("T", "T1b"): return CE.TrainedCell(cfg[0], cfg[1], layers=2, seed=seed)
    if kind in ("H", "H1b", "H1c"): return CE.HybridCell(cfg, 2, seed=seed)
    if kind == "H2": return CE.HybridCellV2(cfg, 2, seed=seed)
    raise ValueError(kind)


def sweep_job(job):
    kind, cfg, seed = job
    f = OUT / "sweep" / f"{kind}_{cfg}_s{seed}.json"
    if f.exists(): return job
    torch.set_num_threads(1)
    cell = make_cell(kind, cfg, seed)
    stage1b = kind in ("T1b", "H1b", "H2", "H1c")
    tr = TR.train(cell, steps=8000 if stage1b else 4000, bs=512, lr=3e-3, seed=seed, exclude_negneg=not stage1b)
    sel = select_eval(cell)
    acct = AC.cell_params(cell)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cell.state_dict(), f.with_suffix(".pt"))
    f.write_text(json.dumps(dict(kind=kind, cfg=cfg, seed=seed, train=tr, select=sel, params=acct)))
    return job


def sweep(stage="1"):
    if stage == "1c":
        jobs = [("H1c", h, s) for h in (16, 24, 32) for s in (3, 4, 5)]
    elif stage == "1":
        jobs = [("T", c, s) for c in T_GRID for s in SEEDS] + [("H", h, s) for h in H_GRID for s in SEEDS]
    else:
        jobs = [("H2", h, s) for h in H_GRID for s in SEEDS] + [("T1b", (h, m), s) for h in (8, 16, 32) for m in (2, 4) for s in SEEDS] + \
               [("H1b", h, s) for h in H_GRID for s in SEEDS]
    with ProcessPoolExecutor(3) as ex:
        for j in ex.map(sweep_job, jobs): print("done", j, flush=True)


def qualify_cell(cell):
    mach = MA.Machine(cell); q = {}; t0 = time.time()
    for L in (4, 8):
        for op in BN.OPS:
            A, B, C, M = BN.exhaustive(op, L); ok, n = VE.evaluate(mach, op, A, B, C, M, L); q[f"{op}|exh{L}"] = [ok, n]
    for L in (16, 64, 256):
        for op in BN.OPS:
            A, B, C, M = BN.panel("qual", op, L, 256); ok, n = VE.evaluate(mach, op, A, B, C, M, L); q[f"{op}|{L}"] = [ok, n]
    for op in BN.SINGLE_PASS:
        A, B, C, M = BN.panel("qual", op, 1024, 256); ok, n = VE.evaluate(mach, op, A, B, C, M, 1024); q[f"{op}|1024"] = [ok, n]
    q["_qualified"] = all(v[0] == v[1] for k, v in q.items() if not k.startswith("_"))
    q["_seconds"] = time.time() - t0
    return q


def sha_state(sd):
    h = hashlib.sha256()
    for k in sorted(sd): h.update(k.encode()); h.update(sd[k].detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def choose(kind):
    recs = [json.loads(p.read_text()) for p in sorted((OUT / "sweep").glob(f"{kind}_*.json"))]
    by = {}
    for r in recs: by.setdefault(json.dumps(r["cfg"]), []).append(r)
    rows = []
    for cfg, rs in by.items():
        nq = sum(r["select"]["qualified_select"] for r in rs)
        rows.append(dict(cfg=json.loads(cfg), bits=rs[0]["params"]["encoded_bits"], n_qual=nq, n=len(rs)))
    rows.sort(key=lambda r: r["bits"])
    all3 = [r for r in rows if r["n_qual"] == r["n"]]
    if all3: pick, rule = all3[0], "smallest qualifying at all seeds"
    else:
        any1 = [r for r in rows if r["n_qual"] > 0]
        pick, rule = (any1[0], "smallest qualifying at >=1 seed (SEED-FRAGILE)") if any1 else (None, "none qualified")
    if pick is None: return None, rule, rows
    cand = [r for r in recs if r["cfg"] == pick["cfg"] and r["select"]["qualified_select"]]
    # median-qualifying seed by select-panel mean accuracy (ties -> lowest seed)
    cand.sort(key=lambda r: (sum(v for k, v in r["select"].items() if k != "qualified_select"), -r["seed"]))
    chosen = cand[len(cand) // 2]
    return chosen, rule, rows


def build(kind, rec):
    cell = make_cell(kind, rec["cfg"], rec["seed"])
    cfg = tuple(rec["cfg"]) if isinstance(rec["cfg"], list) else rec["cfg"]
    cell.load_state_dict(torch.load(OUT / "sweep" / f"{kind}_{cfg}_s{rec['seed']}.pt")); return cell


def qualify(stage="1"):
    torch.set_num_threads(1)
    MODELS.mkdir(parents=True, exist_ok=True); summary = {}
    if stage == "1":
        canon = {"IM-P": (CE.ProgrammedCell(), dict(rule="programmed construction", record=None))}
        kinds = (("T", "IM-T"), ("H", "IM-H"))
    elif stage == "1c":
        canon = {}; kinds = (("H1c", "IM-H"),)
    else:
        canon = {}; kinds = (("T1b", "IM-T"), ("H2", "IM-H"), ("H1b", "IM-H-v1-1b-control"))
    for kind, name in kinds:
        rec, rule, rows = choose(kind)
        summary[f"{name}_curve"] = rows
        if rec is None: summary[name] = dict(rule=rule); continue
        if name.endswith("control"): continue        # controls are reported from the select panel only; qual reserved for canonicals
        canon[name] = (build(kind, rec), dict(rule=rule, record=dict(kind=kind, cfg=rec["cfg"], seed=rec["seed"], train=rec["train"])))
    for name, (cell, meta) in canon.items():
        t0 = time.time(); q = qualify_cell(cell); cert = VE.certificate(cell)
        acct = AC.cell_params(cell)
        prof = AC.execution_profile(cell, BN.OPS, (8, 64), BN)
        ver = {"1": 1, "1b": 2, "1c": 1}[stage]
        sd = cell.state_dict(); torch.save(sd, MODELS / f"{name}.v{ver}.pt")
        lineage = dict(model=name, version=ver, stage=f"IM01 Stage {stage}", state_sha256=sha_state(sd), cell_class=type(cell).__name__,
                       file_sha256=hashlib.sha256((MODELS / f"{name}.v{ver}.pt").read_bytes()).hexdigest(), selection=meta)
        (MODELS / f"{name}.v{ver}.lineage.json").write_text(json.dumps(lineage, indent=1))
        summary[name] = dict(selection=meta, qualification=q, certificate=cert, params=acct,
                             macs_per_cell_eval=AC.macs_per_eval(cell), state_dim=cell.init_state(1).shape[1],
                             profile=prof, verification_seconds=time.time() - t0, lineage=lineage)
        print(name, "qualified:", q["_qualified"], {k: v["certified"] for k, v in cert.items() if not k.startswith("_")}, acct, flush=True)
    summary["controller_bytes"] = AC.controller_bytes()
    (OUT / f"qualification_stage{stage}.json").write_text(json.dumps(summary, indent=1))


def negative():
    """Proposition 1 control: a fixed-size cell trained to MULTIPLY in a single pass (product tape), 1-3 bit operands
    (tapes of length 2L), tested at larger magnitudes."""
    torch.set_num_threads(1)
    import torch.nn.functional as F
    res = {}
    for seed in SEEDS:
        g = torch.Generator().manual_seed(100 + seed)
        cell = CE.TrainedCell(32, 4, layers=2, seed=seed); opt = torch.optim.Adam(cell.parameters(), lr=3e-3)
        def data(L, N):
            a = torch.randint(0, 1 << L, (N,), generator=g); b = torch.randint(0, 1 << L, (N,), generator=g); p = a * b
            T = 2 * L; bits = lambda x: ((x[:, None] >> torch.arange(T)) & 1).float()
            return bits(a), bits(b), bits(p), T
        for step in range(4000):
            L = int(torch.randint(1, 4, (1,), generator=g)); A, B, Pb, T = data(L, 512)
            op = CE.onehot("ADD", 512); s = cell.init_state(512); loss = 0
            for i in range(T):
                logit, _, s = cell.step(op, A[:, i], B[:, i], torch.zeros(512), torch.full((512,), float(i == 0)), torch.full((512,), float(i == T - 1)), s)
                loss = loss + F.binary_cross_entropy_with_logits(logit, Pb[:, i])
            opt.zero_grad(); loss.backward(); opt.step()
        acc = {}
        with torch.no_grad():
            for L in range(1, 9):
                A, B, Pb, T = data(L, 2048); op = CE.onehot("ADD", 2048); s = cell.init_state(2048); ok = torch.ones(2048, dtype=torch.bool)
                for i in range(T):
                    logit, _, s = cell.step(op, A[:, i], B[:, i], torch.zeros(2048), torch.full((2048,), float(i == 0)), torch.full((2048,), float(i == T - 1)), s)
                    ok &= ((logit > 0).float() == Pb[:, i])
                acc[L] = float(ok.float().mean())
        res[seed] = acc; print("negative control seed", seed, acc, flush=True)
    (OUT / "negative_control.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    fn = {"sweep": sweep, "qualify": qualify, "negative": negative}[sys.argv[1]]
    fn(*sys.argv[2:])
