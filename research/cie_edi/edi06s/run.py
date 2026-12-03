"""EDI06S experiments.  `python3 -I run.py <experiment> [n]` writes results/<experiment>.json.

Experiments:
  regress   EDI06 `regress` and `controls` run through EDI06S. Results are compared
            with the recorded EDI06 results.
  main06    EDI06 `main` (n = 3 store, 708 modules, reorganization, persistence) run
            through EDI06S. The persisted EDI06 fields are compared bit for bit with
            ../edi06/results/edi06_state.npz.
  geometry  Takes n. Matched policies S0 / S1 / S2 / S2+retain / S2+p0 / S2-norules, plus
            the sig_trust negative control, on one workload. Then save, restore and a
            replay phase.
  controls  Ingestion noninterference, causal environment, mid-ingest restore,
            support-cut and sig-trust negative controls.

The host loop uses only H_init, H_clock, H_env and H_obs. Workloads come from
reference06s.workload (seeded). Every audit uses reference06s / plain Python integers.
"""
import hashlib, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
E05, E06 = HERE.parent / 'edi05', HERE.parent / 'edi06'
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(E06)); sys.path.insert(2, str(E05))
from gates import bits, num                       # noqa: E402
from edi06s import EDI06S                         # noqa: E402
import reference06s as Q                          # noqa: E402

OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
KC = 64
IGNORED = ('activations', 'resources', 'seconds', 'counters', 'observed_bits')   # observed_bits = state size, which EDI06S enlarges


def dump(name, obj):
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in obj.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 800}, indent=1)[:5000], flush=True)


def load_r6():
    spec = importlib.util.spec_from_file_location('edi06_run', E06 / 'run.py')
    R6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(R6)
    return R6


def diff(a, b, path=''):
    """Recursive comparison that ignores activation / resource / timing fields
    (EDI06S adds scheduling gates, so activation counts legitimately differ)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if any(x in k for x in IGNORED):
                continue
            if k not in a or k not in b:
                out.append(f'{path}/{k} missing'); continue
            out += diff(a[k], b[k], f'{path}/{k}')
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f'{path} length {len(a)} != {len(b)}']
        return sum((diff(x, y, f'{path}[{i}]') for i, (x, y) in enumerate(zip(a, b))), [])
    return [] if a == b else [f'{path}: {a!r} != {b!r}']


# ====================================================================== EDI06 preservation
def exp_regress():
    R6 = load_r6()
    R6.EDI06 = EDI06S                       # the same experiments, through the extended machine
    R6.OUT = OUT / 'edi06_through_edi06s'; R6.OUT.mkdir(exist_ok=True)
    t0 = time.time(); R6.exp_regress(); R6.exp_controls()
    rows = {}
    for name in ['regress', 'controls']:
        new = json.loads((R6.OUT / f'{name}.json').read_text())
        old = json.loads((E06 / 'results' / f'{name}.json').read_text())
        d = diff(new, old)
        rows[name] = dict(differences=d, identical_decisions=not d)
    dump('regress', dict(rows=rows, seconds=round(time.time() - t0, 1)))


def exp_main06():
    R6 = load_r6()
    R6.EDI06 = EDI06S
    R6.OUT = OUT / 'edi06_through_edi06s'; R6.OUT.mkdir(exist_ok=True)
    t0 = time.time(); R6.exp_main()
    new = json.loads((R6.OUT / 'main.json').read_text())
    old = json.loads((E06 / 'results' / 'main.json').read_text())
    d = [x for x in diff(new, old) if 'checkpoint_sha256' not in x and 'state_hash' not in x]
    z_new, z_old = np.load(R6.OUT / 'edi06_state.npz'), np.load(E06 / 'results' / 'edi06_state.npz')
    from edi06 import EDI06
    fields = {k: bool(np.array_equal(z_new[k], z_old[k])) for k in EDI06.FIELDS}
    dump('main06', dict(json_differences=d, identical_decisions=not d, edi06_fields_bitwise_equal=fields,
                        all_edi06_fields_equal=all(fields.values()), seconds=round(time.time() - t0, 1)))


# ====================================================================== geometry
def load_ckt(m, c):
    G = np.zeros((m.KC, 2, m.RB), np.uint8)
    for j, (a, b) in enumerate(c['gates']):
        G[j, 0] = bits(a, m.RB); G[j, 1] = bits(b, m.RB)
    return m.tick(('ckt', G, bits(c['out'], m.RB), bits(len(c['gates']), m.GB)))


def run_to_idle(m):
    t = 0; outcomes = {}
    while not m.halted():
        r = m.tick(); t += 1
        assert r['action'] == 'ingest', r
        outcomes[r['outcome']] = outcomes.get(r['outcome'], 0) + 1
    return t, outcomes


def ids(row):
    return int(''.join(str(int(x)) for x in row), 2)


def structural_support(n, st, tt):
    sup = {}
    for i in sorted(tt):
        if i < n:
            sup[i] = {i}
        elif i < n + 2:
            sup[i] = set()
        else:
            sup[i] = sup[ids(st['n_a'][i])] | sup[ids(st['n_b'][i])]
    return sup


def audit(m, wl, slots, check_log):
    n, st = m.n, m.observe()
    W = 2 ** n; full = (1 << W) - 1
    tts = [Q.tt_circuit(n, c['gates'], c['out'])[0] for c in wl]
    cid = [ids(st['cid'][s]) for s in slots]
    pairs = [(i, j) for i in range(len(wl)) for j in range(i)]
    pair_err = sum((cid[i] == cid[j]) != (tts[i] == tts[j]) for i, j in pairs)
    unsound = sum(cid[i] == cid[j] and tts[i] != tts[j] for i, j in pairs)
    ntt, bad = Q.node_tables(n, st)
    rep = {i: ids(st['n_rep'][i]) for i in ntt}
    isrep = {i: int(st['n_isrep'][i]) for i in ntt}
    member_ok = sum(ntt[i] == ntt.get(rep[i]) for i in ntt)
    reps = [i for i in ntt if isrep[i]]
    rep_tts = [ntt[i] for i in reps]
    dup_rep = len(rep_tts) - len(set(rep_tts))
    out_class_ok = sum(ntt.get(c) == t for c, t in zip(cid, tts))
    act = [i for i in range(m.SW) if st['pact'][i]]
    pts = [tuple(int(x) for x in st['obs'][i]) for i in act]
    pts_distinct = len(set(pts)) == len(pts)
    sig_ok = sum(all(int(st['n_sig'][i][p]) == Q.point_value(ntt[i], n, pts[k]) for k, p in enumerate(act)) for i in reps)
    memo = {}
    tree_ok = sum(ids(st['n_tree'][i]) == Q.tree_size(st, i, memo) for i in ntt if not st['n_tsat'][i])
    sup = structural_support(n, st, ntt)
    supp_ok = sum({k for k in range(n) if st['n_supp'][i][k]} == sup[i] for i in ntt)
    chk = dict(checks=len(check_log), verdict_correct=0, cex_separates=0, support_correct=0)
    for e in check_log:
        newt = full ^ (ntt[e['a']] & ntt[e['b']])
        truth = newt == ntt[e['cand']]
        chk['verdict_correct'] += int(e['equal'] == truth)
        if not e['equal']:
            chk['cex_separates'] += int(Q.point_value(newt, n, e['cex']) != Q.point_value(ntt[e['cand']], n, e['cex']))
        chk['support_correct'] += int(e['support'] == len(sup[e['a']] | sup[e['b']] | sup[e['cand']]))
    # tree vs circuit vs stable identity per class (members = rep + retained alternatives)
    classes = {}                                           # class id -> all members, representative included
    for i in ntt:
        classes.setdefault(rep[i], []).append(i)
    classes = {c: ms for c, ms in classes.items() if any(j >= n + 2 for j in ms)}
    cone_sz = {i: len([j for j in Q.cone(st, [i]) if st['n_int'][j]]) for i in ntt}
    multi = {c: ms for c, ms in classes.items() if len(ms) > 1}
    best_ok = sum(cone_sz[ids(st['c_best'][c])] == min(cone_sz[j] for j in ms) for c, ms in classes.items())
    tree_vs_circuit = sum(min(ms, key=lambda j: (Q.tree_size(st, j, memo), j)) != min(ms, key=lambda j: (cone_sz[j], j)) for ms in multi.values())
    first_not_best = sum(cone_sz[c] > min(cone_sz[j] for j in ms) for c, ms in multi.items())
    return dict(circuits=len(wl), pair_errors=pair_err, unsound_pairs=unsound, classes_assigned=len(set(cid)),
                true_classes=len(set(tts)), output_class_function_correct=out_class_ok,
                nodes=len(ntt), structural_violations=bad, member_function_equals_class=member_ok,
                representatives=len(reps), duplicate_function_representatives=dup_rep,
                rep_signatures_correct=sig_ok, active_points=len(act),
                active_points_distinct=pts_distinct, tree_register_correct=tree_ok,
                support_register_correct=supp_ok, check_audit=chk, classes_with_alternatives=len(multi),
                best_member_minimal_cone=best_ok, classes=len(classes),
                tree_optimal_differs_from_circuit_optimal=tree_vs_circuit,
                stable_id_member_not_circuit_optimal=first_not_best)


CONFIGS = [('S0_full', dict(policy='full')),
           ('S1_proof', dict(policy='proof')),
           ('S2_selective', dict(policy='selective')),
           ('S2_retain', dict(policy='selective', retain=True)),
           ('S2_p32', dict(policy='selective', p0=32)),
           ('S2_norules', dict(policy='selective', rules=False)),
           ('X_sig_trust', dict(policy='sig_trust', p0=8))]


def make(n, nodes, circuits, cfg):
    cfg = dict(cfg)
    p = min(cfg.pop('p0', 0), 2 ** n // 2)                 # at most half the assignment space
    rng = random.Random(7700 + n)                          # H_init constant: seeded initial points
    p0 = list(dict.fromkeys(tuple(rng.randrange(2) for _ in range(n)) for _ in range(p)))   # distinct, order kept
    m = EDI06S(n=n, cap=max(8, n + 2), modules=1, nodes=nodes, kc=KC, circuits=circuits, pmax=256, p0=p0, **cfg)
    m.seeded_points = dict(requested=p, distinct=len(p0))      # recorded for the report (H_init)
    return m


def regions(m):
    return {k: int(v) for k, v in sorted(m.g.by_region.items())}


def exp_geometry(n):
    n = int(n)
    wl = Q.workload(n, 6000 + n, KC)
    rng = random.Random(6100 + n)
    replay = [c for c in wl if c['family'] == 'F1']; rng.shuffle(replay)
    nodes = 1536
    rows = []
    for name, cfg in CONFIGS:
        t0 = time.time()
        m = make(n, nodes, len(wl) + len(replay), cfg)
        try:
            slots = [load_ckt(m, c)['slot'] for c in wl]
            tA, outA = run_to_idle(m)
        except RuntimeError as e:                          # capacity exhaustion is reported, not hidden
            rows.append(dict(config=name, settings=cfg, error=str(e), counters=dict(m.counters))); continue
        actA, regA, cntA = m.g.ticks, regions(m), dict(m.counters)
        aud = audit(m, wl, slots, m.check_log)
        ck = OUT / f'geometry_n{n}_{name}.npz'
        h0 = m.state_hash(); m.save(ck)
        m2 = EDI06S.load(ck); h1 = m2.state_hash()
        m2.check_log = []
        slotsB = [load_ckt(m2, c)['slot'] for c in replay]
        tB, outB = run_to_idle(m2)
        audB = audit(m2, wl + replay, slots + slotsB, m2.check_log)
        st = m.observe()
        nn = int(st['n_v'].sum())
        rows.append(dict(
            config=name, settings={k: v for k, v in cfg.items()}, n=n, seeded_points=m.seeded_points, node_capacity=nodes, signature_lanes=m.SW,
            phaseA=dict(ticks=tA, outcomes=outA, activations=actA, regions=regA, counters=cntA, audit=aud),
            persistence=dict(identical=h0 == h1, checkpoint=ck.name, sha256=hashlib.sha256(ck.read_bytes()).hexdigest()),
            replay=dict(circuits=len(replay), ticks=tB, outcomes=outB, activations=m2.g.ticks, regions=regions(m2),
                        counters=dict(m2.counters), audit=audB),   # counters restart at restore
            storage=dict(nodes_used=nn, bits_per_node=m.node_bits(), node_bits=nn * m.node_bits(),
                         point_bits=int(st['pact'].sum()) * n),
            seconds=round(time.time() - t0, 1)))
        ck.unlink()                                        # restore test done; keep the repository small
        print(name, n, rows[-1]['seconds'], 's', 'actA', actA, 'pair_err', aud['pair_errors'], 'unsound', aud['unsound_pairs'],
              'replay act', m2.g.ticks, flush=True)
    fam = {f: sum(c['family'] == f for c in wl) for f in ['F1', 'F2', 'F3']}
    dump(f'geometry_n{n}', dict(n=n, workload_seed=6000 + n, circuits=len(wl), families=fam,
                                gates=sum(len(c['gates']) for c in wl), replay_circuits=len(replay), rows=rows))


# ====================================================================== controls
def trace(m, wl, observe_every=False, snapshot_at=None):
    hs = []
    for c in wl:
        load_ckt(m, c); hs.append(m.state_hash())
    snap = None
    while not m.halted():
        m.tick()
        if observe_every:
            m.observe()
        hs.append(m.state_hash())
        if snapshot_at is not None and m.steps == snapshot_at:
            snap = OUT / 'controls_snapshot.npz'; m.save(snap)
    return hs, snap


def exp_controls():
    n = 4
    wl = Q.workload(n, 4242, KC, bases=6, variants=3, randoms=6, near=3)
    alt = Q.workload(n, 4343, KC, bases=6, variants=3, randoms=6, near=3)
    mk = lambda **kw: EDI06S(n=n, cap=8, modules=1, nodes=256, kc=KC, circuits=len(wl), pmax=16, **kw)
    h1, _ = trace(mk(), wl)
    h2, _ = trace(mk(), wl, observe_every=True)
    h3, _ = trace(mk(), alt)
    first_div = next((i for i, (a, b) in enumerate(zip(h1, h3)) if a != b), None)
    # restore mid-ingest: pick a tick with a partially ingested circuit
    probe = mk(); [load_ckt(probe, c) for c in wl]; t_mid = None
    while not probe.halted():
        probe.tick()
        if num(probe.s['gptr']) > 3 and probe.steps > len(wl) + 40:
            t_mid = probe.steps; break
    h4, snap = trace(mk(), wl, snapshot_at=t_mid)
    m5 = EDI06S.load(snap); hs5 = [m5.state_hash()]
    while not m5.halted():
        m5.tick(); hs5.append(m5.state_hash())
    restore_ok = hs5 == h4[t_mid - 1:]        # h4[i] is the hash after tick i + 1
    # support-cut negative control (targeted, at the check datapath): after ingesting
    # g = (x0 & x1) | (x1 & x3) and t = NAND(x0, x1), check NAND(t, t) (= x0 & x1, support {0, 1})
    # against g (support {0, 1, 3}).  Intact: joint support {0, 1, 3} -> refuted.  Cut: only the new
    # node's support {0, 1} (x3 fixed 0) -> wrongly "equal".
    gexp = ('or', ('and', ('var', 0), ('var', 1)), ('and', ('var', 1), ('var', 3)))
    gs, o = Q.compile_expr(gexp, n)
    sc = {}
    for cut in (False, True):
        m = EDI06S(n=n, cap=8, modules=1, nodes=128, kc=KC, circuits=1, pmax=16, support_cut=cut)
        load_ckt(m, dict(gates=gs, out=o)); run_to_idle(m)
        cg = m.s['cid'][0]
        hit = m.s['n_v'] & m.s['n_int'] & (m.s['n_a'] == bits(0, m.IB)).all(1) & (m.s['n_b'] == bits(1, m.IB)).all(1)
        tnode = m.nkeys[int(np.flatnonzero(hit)[0])]
        supp = m.s['n_supp'][int(np.flatnonzero(hit)[0])]
        m.check_log = []
        eq, cex = m._check(tnode, tnode, cg, supp, {})
        sc['cut' if cut else 'intact'] = dict(verdict_equal=int(eq), truth_equal=0, support_used=m.check_log[-1]['support'],
                                              cex=cex.tolist())
    # support cut on a whole workload (n = 6)
    wl6 = Q.workload(6, 6006, KC)
    m = EDI06S(n=6, cap=8, modules=1, nodes=1536, kc=KC, circuits=len(wl6), pmax=64, support_cut=True)
    sl = [load_ckt(m, c)['slot'] for c in wl6]; run_to_idle(m)
    sc['cut_workload_n6'] = {k: v for k, v in audit(m, wl6, sl, m.check_log).items()
                             if k in ('pair_errors', 'unsound_pairs', 'classes_assigned', 'true_classes', 'member_function_equals_class', 'nodes')}
    # sig-trust negative control (targeted near collision at n = 6, 8 seeded random points)
    rng = random.Random(77)
    st_rows = []
    for q in range(8):
        f = Q.rand_expr(rng, 6, 4); mt = Q.minterm(rng, 6)
        trio = [dict(family='T', tag=f'{q}.{i}', **dict(zip(['gates', 'out'], Q.compile_expr(e, 6)))) for i, e in enumerate([f, ('xor', f, mt)])]
        res = {}
        for pol in ('sig_trust', 'selective'):
            p0 = list(dict.fromkeys(tuple(rng.randrange(2) for _ in range(6)) for _ in range(8))) if pol == 'sig_trust' else []
            m = EDI06S(n=6, cap=8, modules=1, nodes=256, kc=KC, circuits=2, pmax=64, policy=pol, p0=p0)
            sl = [load_ckt(m, c)['slot'] for c in trio]; run_to_idle(m)
            res[pol] = audit(m, trio, sl, m.check_log)['unsound_pairs']
        st_rows.append(res)
    snap.unlink()
    dump('controls', dict(
        observation_noninterference=dict(identical_traces=h1 == h2, ticks=len(h1)),
        environment_is_causal=dict(traces_differ=h1 != h3, first_divergence=first_div),
        checkpoint_restore=dict(snapshot_tick=t_mid, continued_trace_identical=restore_ok, continued_ticks=len(hs5)),
        support_cut=sc,
        sig_trust_near_collisions=dict(rows=st_rows, sig_trust_unsound=sum(r['sig_trust'] for r in st_rows),
                                       selective_unsound=sum(r['selective'] for r in st_rows))))


# ====================================================================== persist (Lean certificate input)
def exp_persist():
    """Re-run S2_retain phase A at n = 4 and n = 6, keep the checkpoint for the Lean kernel
    certificate C6S, and compare its audit with the one recorded by `geometry` (determinism)."""
    out = {}
    for n in (4, 6):
        wl = Q.workload(n, 6000 + n, KC)
        replay = [c for c in wl if c['family'] == 'F1']
        m = make(n, 1536, len(wl) + len(replay), dict(policy='selective', retain=True))
        slots = [load_ckt(m, c)['slot'] for c in wl]
        run_to_idle(m)
        ck = OUT / f'edi06s_n{n}_retain.npz'
        m.save(ck)
        sha = hashlib.sha256(ck.read_bytes()).hexdigest()
        rec = {r['config']: r for r in json.loads((OUT / f'geometry_n{n}.json').read_text())['rows']}['S2_retain']
        (OUT / f'workload_n{n}.json').write_text(json.dumps([dict(slot=s, family=c['family'], gates=c['gates'], out=c['out'])
                                                             for s, c in zip(slots, wl)]))
        aud = audit(m, wl, slots, m.check_log)
        # npz bytes carry zip timestamps, so determinism is compared on the audited content
        out[n] = dict(checkpoint=ck.name, sha256=sha, state_hash=m.state_hash(),
                      audit_equals_geometry_phaseA=json.loads(json.dumps(aud)) == rec['phaseA']['audit'], audit=aud)
    dump('persist', out)


if __name__ == '__main__':
    exp = sys.argv[1]
    {'regress': exp_regress, 'main06': exp_main06, 'geometry': lambda: exp_geometry(sys.argv[2]),
     'controls': exp_controls, 'persist': exp_persist}[exp]()
