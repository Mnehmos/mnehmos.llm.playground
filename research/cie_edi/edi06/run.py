"""EDI06 experiments.  `python3 -I run.py <experiment>` writes results/<experiment>.json.

Experiments:  regress  main  sparse  sketch  controls
The host loop uses only H_init, H_clock, H_env and H_obs.  Exactly one experiment
uses an H_init migration: `main` initializes program memory from the persisted
EDI05 checkpoint.  Two experiments deliberately corrupt state as labelled
adversarial interventions: `controls` (certificate test).
"""
import hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
E05 = HERE.parent / 'edi05'
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(E05))
from gates import bits, num                       # noqa: E402
from edi06 import EDI06                           # noqa: E402
import reference as R                             # noqa: E402
import reference06 as Q                           # noqa: E402

spec = importlib.util.spec_from_file_location('edi05_run', E05 / 'run.py')
R5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(R5)   # program families, EDI05 helpers
HANDOFF = HERE.parent / 'handoff'
OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
K = 8
CLOSURE3 = R.closure(3)


def dump(name, obj):
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in obj.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 600}, indent=1)[:4000], flush=True)


def resources(m, extra=None):
    r = R5.resources(m, extra)
    r['counters'] = dict(m.counters)
    return r


def construct(m, max_ticks=10 ** 7):
    t0 = time.time(); levels = []
    while int(m.s['inited']) and not int(m.s['closed']):
        r = m.tick(); assert r['action'] == 'construct', r
        if r['round_end']:
            levels.append(dict(level=num(m.s['lvl']) - (0 if int(m.s['closed']) else 1), occupancy=int(m.s['v'].sum()), tick=m.steps))
        assert m.steps < max_ticks
    return dict(ticks=m.steps, seconds=round(time.time() - t0, 1), level_log=levels)


def table(st):
    return {R.lane_int(k): R.lane_int(c) for k, c, v in zip(st['key'], st['cost'], st['v']) if v}


def store_audit(m, opt_all=None):
    st = m.observe(); n = m.n
    tab = table(st)
    bad, recon = R.check_store(st, n)
    ent = Q.store_entries(st)
    dag_ok = dag_le_cost = 0; savings = {}
    for s, e in ent.items():
        internal, _ = Q.witness_internal(ent, s)
        d = num(st['dag'][s])
        dag_ok += d == (0 if e[2] else len(internal))
        dag_le_cost += d <= e[1]
        if not e[2]:
            savings[e[1] - d] = savings.get(e[1] - d, 0) + 1
    out = dict(stored=len(tab), violations=bad, reconstruction_size_equals_cost=all(c == s for c, s in recon.values()),
               dag_register_correct=dag_ok, dag_le_tree_cost=dag_le_cost,
               tree_minus_dag_histogram={str(k): v for k, v in sorted(savings.items())},
               mask_lanes=int(st['mask'].sum()), lanes=m.W,
               mask_separates_store=Q.mask_separates(tab.keys(), [int(i) for i in np.flatnonzero(st['mask'])], m.W),
               lane_lower_bound=int(np.ceil(np.log2(max(len(tab), 1)))))
    if opt_all is not None:
        so = {k: opt_all.get(k) for k in tab}
        known = {k: o for k, o in so.items() if o is not None}
        out.update(exact=sum(tab[k] == o for k, o in known.items()), inexact=sum(tab[k] != o for k, o in known.items()),
                   optimum_unknown=len(tab) - len(known),
                   stored_cost_histogram=np.bincount(list(tab.values())).tolist())
        if len(known) == len(tab):
            dc, miss = Q.downward_closed(so, opt_all)
            out.update(downward_closed=dc, missing_below_top=miss)
    return out, tab


# ====================================================================== regress
def exp_regress():
    """EDI02 stream through the EDI06 (sketch) bank; EDI03 n=1,2 tables; EDI01 n=2 layers."""
    recorded = json.loads((HANDOFF / 'EDI02' / 'results.json').read_text())['bank']
    rng = np.random.default_rng(4202); rows, mism = [], 0
    for (n, cap), rec in zip([(2, 16), (3, 64), (4, 128)], recorded):
        m = EDI06(n=n, cap=cap, modules=1); ref = {}; accept = replace = full = 0
        for i in range(600):
            s = rng.integers(0, 2, 2 ** n, dtype=np.uint8) if not ref or rng.random() < .55 else \
                np.array(list(list(ref)[int(rng.integers(len(ref)))]), dtype=np.uint8)
            k = tuple(s); c = int(rng.integers(256)); old = ref.get(k)
            exp = (int((old is None and len(ref) < cap) or (old is not None and c < old[0])), int(old is not None),
                   int(old is None and len(ref) == cap))
            r = m.tick(('txn', s, bits(c, 8), bits(i, 16)))
            mism += (r['write'], r['match'], r['full']) != exp
            if exp[0]:
                ref[k] = (c, i); accept += 1; replace += exp[1]
            full += exp[2]
            st = m.s
            state = {tuple(int(x) for x in kk): (num(cc), num(pp)) for vv, kk, cc, pp in zip(st['v'], st['key'], st['cost'], st['pay']) if vv}
            mism += state != ref
        rows.append(dict(n=n, capacity=cap, accepted=accept, replacements=replace, full=full, occupied=len(ref),
                         matches_recorded=(accept, replace, full, len(ref)) == (rec['accepted'], rec['replacements'], rec['full'], rec['occupied']),
                         mask_lanes=int(m.s['mask'].sum()), lanes=2 ** n, collisions=m.counters['collisions'],
                         memory_activations=m.g.by_region.get('memory', 0), certify_activations=m.g.by_region.get('certify', 0),
                         edi02_recorded_activations=rec['ticks']))
    e3 = []
    rec3 = json.loads((HANDOFF / 'EDI03' / 'results.json').read_text())['rows']
    for n, cap, r in [(1, 4, rec3[0]), (2, 16, rec3[1])]:
        m = EDI06(n=n, cap=cap, modules=1); m.init_leaves()
        c = construct(m); a, tab = store_audit(m)
        edi03 = {i: num(cc) for i, (cc, v) in enumerate(zip(r['state']['c'], r['state']['v'])) if v}
        e3.append(dict(n=n, functions=len(tab), equals_edi03_recorded_table=tab == edi03, equals_independent_closure=tab == R.closure(n),
                       audit=a, ticks=c['ticks'], activations=m.g.ticks, edi03_recorded_ticks=r.get('ticks'),
                       cost_histogram=np.bincount(list(tab.values())).tolist(), resources=resources(m)))
    e01 = json.loads((HANDOFF / 'EDI01' / 'results.json').read_text())['rows'][0]['quotient']['layer_sizes']
    e3[1]['edi01_n2_layer_sizes'] = e01
    e3[1]['edi01_n2_reproduced'] = e3[1]['cost_histogram'][:len(e01)] == e01
    dump('regress', dict(edi02_rows=rows, edi02_transactions=1800, edi02_mismatches=int(mism), edi03_rows=e3))


# ====================================================================== module families
def repeated_programs(seed, count, family='H3'):
    """H3: random 2-input NAND formulas compiled *without sharing* (every occurrence
    of a subexpression is rebuilt), at most K gates — repeated reconstruction."""
    rng = np.random.default_rng(seed); progs = []
    while len(progs) < count:
        def tree(d):
            if d == 0 or rng.random() < .25:
                return int(rng.integers(4))
            a = tree(d - 1)
            b = a if rng.random() < .35 else tree(d - 1)        # deliberate repeated subtree
            return (a, b)
        t = tree(4)
        prog = []

        def emit(x):
            if isinstance(x, int):
                return x
            a, b = emit(x[0]), emit(x[1])
            prog.append((a, b)); return 3 + len(prog)
        o = emit(t)
        if isinstance(t, int) or len(prog) > K or len(prog) < 2:
            continue
        progs.append(dict(family=family, idx=len(progs), prog=prog + [(0, 0)] * (K - len(prog)), out=o))
    return progs


def audit_modules(m, mods, slots, phase_store):
    """Per-module audit against the original program (protected interface) and the
    reorganization reference computed on the store snapshot."""
    st = m.observe(); rep = []
    for md, i in zip(mods, slots):
        wf = R.well_formed(md['prog'], md['out'])
        d = dict(family=md['family'], name=md.get('name'), slot=i, fault=int(st['fault'][i]), well_formed=wf,
                 fault_correct=int(st['fault'][i]) == int(not wf))
        if not wf:
            d['untouched'] = num(st['out'][i]) == md['out'] and int(st['committed'][i]) == 0 and int(st['reorg_commit'][i]) == 0
            rep.append(d); continue
        P = [(num(st['prog'][i, g, 0]), num(st['prog'][i, g, 1])) for g in range(K)]
        P0 = [(num(st['prog0'][i, g, 0]), num(st['prog0'][i, g, 1])) for g in range(K)]
        o = num(st['out'][i])
        e_out, _ = R.edit_reference(md['prog'], md['out'])
        e_live = R.live(md['prog'], e_out)
        rc, rp, ro, info = Q.reorg_reference(phase_store, m.n, md['prog'], e_out, e_live, K)
        f0 = R.module_wires(md['prog'])[md['out']]
        d.update(prog0_recorded=P0 == [tuple(x) for x in md['prog']],
                 function_preserved=R.module_wires(P)[o] == f0, valid=R.well_formed(P, o),
                 live0=R.live(md['prog'], md['out']), live_after_edit=e_live, live=R.live(P, o),
                 cur_register_correct=num(st['cur'][i]) == R.live(P, o),
                 reorg_commit=int(st['reorg_commit'][i]), ref_reorg_commit=int(rc),
                 matches_reference=(P == [tuple(x) for x in rp] and o == ro),
                 tree_opt=CLOSURE3.get(Q.embed(f0, m.n)) if m.n == 3 else None,
                 witness_dag=info.get('witness_dag'), hit=int(st['hit'][i]))
        rep.append(d)
    fam = {}
    for d in rep:
        f = fam.setdefault(d['family'], {})
        inc = lambda k, x=1: f.__setitem__(k, f.get(k, 0) + int(x))
        inc('modules'); inc('faults', d['fault']); inc('fault_correct', d['fault_correct'])
        if not d['well_formed']:
            inc('faults_untouched', d['untouched']); continue
        for k in ['prog0_recorded', 'function_preserved', 'valid', 'cur_register_correct', 'matches_reference',
                  'reorg_commit', 'ref_reorg_commit', 'hit']:
            inc(k, d[k])
        inc('live_cost_original', d['live0']); inc('live_cost_after_edit', d['live_after_edit']); inc('live_cost_final', d['live'])
        if d['tree_opt'] is not None:
            inc('final_live_above_tree_opt', d['live'] > d['tree_opt'])
            inc('final_live_below_tree_opt', d['live'] < d['tree_opt'])
        inc('final_live_above_witness_dag', d['witness_dag'] is not None and d['live'] > d['witness_dag'])
    return rep, fam


def run_until_halted(m):
    acts = {}
    reorgs = []
    while not m.halted():
        r = m.tick(); acts[r['action']] = acts.get(r['action'], 0) + 1
        assert r['action'] in ('edit', 'reorg', 'construct'), r
        if r['action'] == 'reorg':
            reorgs.append(r)
    return acts, reorgs


# ====================================================================== main (persistent machine)
def exp_main():
    t0 = time.time()
    ck5 = E05 / 'results' / 'edi05_state.npz'
    z5 = np.load(ck5)
    m = EDI06(n=3, cap=256, modules=768)
    # H_init migration: program memory of the persisted EDI05 machine (488 modules).
    M5 = int(z5['_meta'][3])
    for k in ['prog', 'out', 'orig', 'loaded', 'done', 'fault', 'committed', 'cur', 'hit', 'opt']:
        m.s[k][:M5] = z5[k]
    m.s['prog0'][:M5] = z5['prog']
    m.init_leaves()
    mods5 = R5.edi04_programs() + R5.adversarial_programs() + R5.heldout_programs(5005, 120, 'H1') + R5.heldout_programs(6006, 120, 'H2')
    migrated_equal = all(
        [(num(z5['prog'][i, g, 0]), num(z5['prog'][i, g, 1])) for g in range(K)] == [tuple(x) for x in md['prog']]
        for i, md in enumerate(mods5))
    # phase 1: construction (layered, sketch)
    c = construct(m)
    st5 = {R.lane_int(k): R.lane_int(cc) for k, cc, v in zip(z5['key'], z5['cost'], z5['v']) if v}
    audit, tab = store_audit(m, R.closure(3))
    snap_store = m.observe()
    # phase 2: reorganize migrated modules
    acts1, reorgs1 = run_until_halted(m)
    # phase 3: new held-out families through H_env
    new = repeated_programs(8008, 120, 'H3') + R5.heldout_programs(8118, 60, 'H1b')
    slots_new = [m.tick(('load', md['prog'], md['out']))['slot'] for md in new]
    acts2, reorgs2 = run_until_halted(m)
    rep, fam = audit_modules(m, mods5 + new, list(range(len(mods5))) + slots_new, snap_store)
    # persistence
    ck = OUT / 'edi06_state.npz'
    h_before = m.state_hash(); m.save(ck)
    m2 = EDI06.load(ck); h_after = m2.state_hash()
    post = repeated_programs(9009, 40, 'H3post')
    ps = [m2.tick(('load', md['prog'], md['out']))['slot'] for md in post]
    acts3, _ = run_until_halted(m2)
    rep_post, fam_post = audit_modules(m2, post, ps, snap_store)
    st, st2 = m.observe(), m2.observe()
    nmods = len(mods5) + len(new)
    res = dict(
        config=dict(n=3, capacity=256, cost_bits=m.CB, module_slots=m.M, gates_per_module=K, layered=True, sketch=True),
        migration=dict(source=str(ck5.relative_to(HERE.parent)), source_sha256=hashlib.sha256(ck5.read_bytes()).hexdigest(),
                       modules=M5, programs_equal_to_sources=migrated_equal),
        construction=dict(c, functions=len(tab), equals_independent_closure=tab == R.closure(3),
                          equals_edi05_persisted_store=tab == st5, audit=audit,
                          edi05_construct_ticks=193221, edi05_construct_plus_memory_activations=19702165707 + 22359534120),
        actions=dict(migrated=acts1, new=acts2),
        modules=dict(by_family=fam, per_module=rep),
        persistence=dict(checkpoint=ck.name, checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
                         identical=h_before == h_after, state_hash=h_before, post_restore=fam_post,
                         store_unchanged=all(np.array_equal(st2[k], st[k]) for k in ['v', 'key', 'cost', 'pay', 'leaf', 'dag', 'reach']),
                         earlier_modules_unchanged=all(np.array_equal(st2[k][:nmods], st[k][:nmods]) for k in ['prog', 'prog0', 'out', 'cur', 'done', 'fault', 'hit', 'reorg_commit'])),
        resources=resources(m), seconds=round(time.time() - t0, 1))
    dump('main', res)


# ====================================================================== sparse
def exp_sparse():
    rows = []
    configs = [(4, 256, True), (4, 128, True), (5, 256, True), (4, 256, False)]
    opts = {4: Q.opt_levels(4, 6)[0], 5: Q.opt_levels(5, 4)[0]}
    for n, cap, layered in configs:
        m = EDI06(n=n, cap=cap, modules=1, layered=layered); m.init_leaves()
        c = construct(m, max_ticks=3 * 10 ** 6)
        a, tab = store_audit(m, opts[n])
        row = dict(n=n, capacity=cap, layered=layered, construction={k: v for k, v in c.items() if k != 'level_log'},
                   levels=len(c['level_log']), audit=a, resources=resources(m))
        if not layered:
            # P5.4 diagnosis of inexact entries against the whole-space optimum
            extra, _, ok = Q.opt_levels(n, 10, stop_when=lambda o: all(k in o for k in tab), max_pairs=4 * 10 ** 8)
            row['optimum_search_complete'] = ok and all(k in extra for k in tab)
            inex = [(k, tab[k], extra[k]) for k in tab if k in extra and tab[k] != extra[k]]
            row['inexact_vs_true_optimum'] = len(inex)
            row['excess_histogram'] = {str(d): sum(1 for _, s, o in inex if s - o == d) for d in sorted({s - o for _, s, o in inex})}
            row['stored_by_true_optimum'] = np.bincount([extra[k] for k in tab if k in extra]).tolist()
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'resources'})[:1500], flush=True)
    dump('sparse', dict(rows=rows))


# ====================================================================== sketch ablation
def exp_sketch():
    rows = []
    for n, cap in [(3, 256), (4, 256), (5, 256)]:
        pair = {}
        for sk in (True, False):
            m = EDI06(n=n, cap=cap, modules=1, sketch=sk); m.init_leaves()
            c = construct(m)
            pair[sk] = (m, c)
        (ms, cs), (mf, cf) = pair[True], pair[False]
        same = all(np.array_equal(ms.s[k], mf.s[k]) for k in ['v', 'key', 'cost', 'pay', 'leaf', 'dag', 'reach', 'lvl', 'top'])
        sact = ms.g.by_region.get('memory', 0) + ms.g.by_region.get('certify', 0)
        fact = mf.g.by_region.get('memory', 0)
        a, tab = store_audit(ms)
        rows.append(dict(n=n, capacity=cap, lanes=2 ** n, identical_store_and_trace_ticks=same and cs['ticks'] == cf['ticks'],
                         mask_lanes=int(ms.s['mask'].sum()), lane_lower_bound=a['lane_lower_bound'],
                         mask_separates_store=a['mask_separates_store'], collisions=ms.counters['collisions'],
                         certifications=ms.counters['certifications'], ticks=cs['ticks'],
                         sketch_match_activations=sact, full_match_activations=fact,
                         ratio=round(sact / fact, 4), total_activations_sketch=ms.g.ticks, total_activations_full=mf.g.ticks))
        print(rows[-1], flush=True)
    dump('sketch', dict(rows=rows))


# ====================================================================== controls
def small_machine(mods, observe_every=False, snapshot_at=None, cert_cut=False, corrupt=None):
    m = EDI06(n=2, cap=16, modules=64, cert_cut=cert_cut); m.init_leaves()
    hashes, obs_bits, snap = [], 0, None
    queue = list(mods)
    while True:
        env = None
        if queue and int(m.s['closed']):
            md = queue.pop(0); env = ('load', md['prog'], md['out'])
        if env is None and m.halted():
            break
        if corrupt is not None and int(m.s['closed']) and not corrupt.get('done'):
            corrupt['fn'](m); corrupt['done'] = True
        m.tick(env)
        if observe_every:
            o = m.observe(); obs_bits += sum(v.size for v in o.values())
        hashes.append(m.state_hash())
        if snapshot_at is not None and m.steps == snapshot_at:
            snap = OUT / 'controls_snapshot.npz'; m.save(snap)
    return m, hashes, obs_bits, snap


def exp_controls():
    mods = repeated_programs(1234, 12, 'C')
    a, ha, _, snap = small_machine(mods, snapshot_at=60)
    b, hb, ob, _ = small_machine(mods, observe_every=True)
    c, hc, _, _ = small_machine(repeated_programs(4321, 12, 'C'))
    r = EDI06.load(snap); hr = []
    queue = [md for md in mods]
    # replay: the environment stream after the snapshot is the same as in run A
    loaded = int(r.s['loaded'].sum()); queue = queue[loaded:]
    while True:
        env = None
        if queue and int(r.s['closed']):
            md = queue.pop(0); env = ('load', md['prog'], md['out'])
        if env is None and r.halted():
            break
        r.tick(env); hr.append(r.state_hash())
    res = dict(
        observation_noninterference=dict(ticks=len(ha), observed_bits=int(ob), identical_traces=ha == hb),
        environment_is_causal=dict(traces_differ=ha != hc, first_divergence=next((i for i, (x, y) in enumerate(zip(ha, hc)) if x != y), None)),
        checkpoint_restore=dict(snapshot_tick=60, continued_trace_identical=hr == ha[60:]))
    # certificate control: corrupt one stored witness pointer (labelled adversarial state intervention)
    c2 = R.closure(2)

    def reorg_cheaper(md):
        e_out, _ = R.edit_reference(md['prog'], md['out'])
        o = c2[Q.embed(R.module_wires(md['prog'])[md['out']], 2)]
        return 1 <= o < R.live(md['prog'], e_out)
    target = next(md for md in mods if reorg_cheaper(md))
    f = Q.embed(R.module_wires(target['prog'])[target['out']], 2)

    def corrupt_fn(m):
        ent = Q.store_entries(m.observe())
        hs = [s for s, e in ent.items() if e[0] == f][0]
        internal, _ = Q.witness_internal(ent, hs)
        root = internal[-1]
        a = ent[root][3]
        wrong = next(s for s in (0, 1, 2, 3) if s != a)          # another allowed leaf: valid but unsound
        p = m.s['pay'][root].copy(); p[:8] = bits(wrong, 8); m.s['pay'][root] = p
        corrupt_fn.info = dict(slot=int(root), child_was=int(a), child_now=int(wrong))
    out = {}
    for cut in (False, True):
        mm, _, _, _ = small_machine([target], cert_cut=cut, corrupt=dict(fn=corrupt_fn))
        st = mm.observe(); i = 0
        P = [(num(st['prog'][i, g, 0]), num(st['prog'][i, g, 1])) for g in range(K)]
        o = num(st['out'][i])
        out['certificate_cut' if cut else 'certificate_active'] = dict(
            reorg_committed=int(st['reorg_commit'][i]),
            function_preserved=R.module_wires(P)[o] == R.module_wires(target['prog'])[target['out']])
    res['corrupted_witness'] = dict(intervention=corrupt_fn.info, **out)
    dump('controls', res)


# ====================================================================== persisted sparse stores (for Lean C6.a)
def exp_persist():
    rows = []
    opts = {4: Q.opt_levels(4, 6)[0], 5: Q.opt_levels(5, 4)[0]}
    for n in (4, 5):
        m = EDI06(n=n, cap=256, modules=1); m.init_leaves()
        c = construct(m)
        a, tab = store_audit(m, opts[n])
        ck = OUT / f'edi06_n{n}_store.npz'; m.save(ck)
        m2 = EDI06.load(ck)
        rows.append(dict(n=n, checkpoint=ck.name, sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
                         restore_identical=m2.state_hash() == m.state_hash(), final_level=num(m.s['lvl']),
                         full=int(m.s['full_seen']), ticks=c['ticks'], audit=a))
    dump('persist', dict(rows=rows))


if __name__ == '__main__':
    {'regress': exp_regress, 'main': exp_main, 'sparse': exp_sparse, 'sketch': exp_sketch,
     'controls': exp_controls, 'persist': exp_persist}[sys.argv[1]]()
