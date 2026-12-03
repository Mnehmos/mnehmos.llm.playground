"""EDI08 experiments.  `python3 -I run.py <experiment> [args]` writes results/<name>.json.

  regress            EDI06 regress+controls through EDI08 (identical decisions); EDI08 defaults reproduce
                     EDI07 L decisions (n = 6); every switch off reproduces EDI06S fields bit for bit
  admit              migration trust boundary: trusted / full / incremental / lazy admission x
                     intact / semantic / structural / multiple corruption (n = 6, 8)
  lazy n seed        Experiment A + D: eager vs dependency-local (exact) refinement, S2 / S2_retain / L,
                     phases A (seed 6000+n+1000*seed) and B (7000+n+1000*seed); outcome-trace equality;
                     shadow checks give the equality-lemma ceiling (B7)
  judge n seed       Experiment B: B0..B6 on the exact base; phase A std workload, then held families
                     Fvar / Fnear / Frand; B7 oracle from B1 decision logs
  history n seed     Experiment I: learned judgment state transplanted (genuine / fresh / shuffled /
                     frequency-matched / association-free), rule memory held fixed
  acquire n seed     Experiment E/F/G: negative cache, learn gate, constant patterns, reclamation
  knowledge          Experiment F: offline rule-memory geometry (redundancy, subsumption, usage)
"""
import hashlib, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for i, d in enumerate(('edi07', 'edi06s', 'edi06', 'edi05'), 1):
    sys.path.insert(i, str(ROOT / d))
from gates import bits, num                       # noqa: E402
from edi08 import EDI08                           # noqa: E402
from edi07 import EDI07                           # noqa: E402
from edi06s import EDI06S                         # noqa: E402
import reference06s as Q                          # noqa: E402

spec = importlib.util.spec_from_file_location('edi07_run', ROOT / 'edi07' / 'run.py')
R7 = importlib.util.module_from_spec(spec)
_argv = sys.argv; sys.argv = ['run.py', 'none']; spec.loader.exec_module(R7); sys.argv = _argv
S = R7.S                                           # edi06s run helpers: load_ckt, run_to_idle, audit, diff, load_r6
OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
KC, NODES = 64, 1536
FAMILIES = {'std': {}, 'Fvar': dict(bases=40, variants=5, randoms=0, near=0),
            'Fnear': dict(bases=0, variants=1, randoms=0, near=60), 'Frand': dict(bases=0, variants=1, randoms=200, near=0)}
LANE_KEYS = ('eval_lanes_sig', 'eval_lanes_refine', 'eval_lanes_check')


def dump(name, obj):
    obj = dict(obj, accounting=2)          # v2: learn / best-member cone marking attributed to their own regions
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, sort_keys=True, default=int))
    print('wrote', name, flush=True)


def wl(n, seed, fam='std'):
    return Q.workload(n, seed, KC, **FAMILIES[fam])


def make(n, circuits, **kw):
    pmax = int(kw.pop('pmax', 256))              # observation-point register width (lanes)
    return EDI08(n=n, cap=max(8, n + 2), modules=1, nodes=NODES, kc=KC, circuits=circuits, pmax=pmax,
                 policy='selective', **kw)


KNOWLEDGE = ('r_', 'j_', 'nc_')


def carry(src, n, circuits, **cfg):
    """New machine (fresh node table / workspace) with the persistent KNOWLEDGE registers of
    `src` copied: rule memory with certificate / quarantine / usage bits, judgment statistics,
    negative cache.  Copy is of registers the source machine itself wrote and certified."""
    m = make(n, circuits, **cfg)
    for k in src.s:
        if k.startswith(KNOWLEDGE):
            m.s[k] = src.s[k].copy()
    return m


def audit08(m, w, slots):
    """EDI06S independent audit; for lazy machines the representative-signature check is
    restricted to VALID lanes, and the validity coverage is reported."""
    a = S.audit(m, w, slots, m.check_log)
    if m.lazy:
        st = m.observe(); n = m.n
        ntt, _ = Q.node_tables(n, st)
        act = [i for i in range(m.SW) if st['pact'][i]]
        pts = [tuple(int(x) for x in st['obs'][i]) for i in act]
        reps = [i for i in ntt if st['n_isrep'][i]]
        ok = sum(all(int(st['n_sig'][i][p]) == Q.point_value(ntt[i], n, pts[k])
                     for k, p in enumerate(act) if st['n_sval'][i][p]) for i in reps)
        cov = sum(int(st['n_sval'][i][p]) for i in reps for p in act)
        a.update(rep_signatures_correct=ok, rep_signatures_correct_eager_semantics=None,
                 valid_lane_coverage=round(cov / max(1, len(reps) * len(act)), 4))
    return a


def phase(m, w, trace=False):
    t0 = time.time(); act0 = m.g.ticks; c0 = dict(m.counters); r0 = dict(m.g.by_region)
    m.check_log = []; d0 = len(m.dec_log); sh0 = getattr(m, 'shadow_ticks', 0)
    slots = [S.load_ckt(m, c)['slot'] for c in w]
    tr = []
    while not m.halted():
        r = m.tick()
        if trace:
            tr.append((r.get('outcome'), r.get('result')))
    aud = audit08(m, w, slots)
    cnt = {k: v - c0.get(k, 0) for k, v in m.counters.items()}
    reg = {k: int(v - r0.get(k, 0)) for k, v in m.g.by_region.items()}
    out = dict(circuits=len(w), activations=m.g.ticks - act0, regions=reg, counters=cnt,
               lane_evaluations=sum(cnt.get(k, 0) for k in LANE_KEYS), audit=aud,
               decisions=m.dec_log[d0:], shadow_ticks=getattr(m, 'shadow_ticks', 0) - sh0,
               seconds=round(time.time() - t0, 1))
    if trace:
        out['trace_hash'] = hashlib.sha256(json.dumps(tr).encode()).hexdigest(); out['_trace'] = tr
    return out


def strip(p):
    return {k: v for k, v in p.items() if not k.startswith('_')}


def sound(a):
    return a['pair_errors'] == 0 and a['unsound_pairs'] == 0


# ====================================================================== regress
def exp_regress():
    t0 = time.time()
    R6 = S.load_r6(); R6.EDI06 = EDI08
    R6.OUT = OUT / 'edi06_through_edi08'; R6.OUT.mkdir(exist_ok=True)
    R6.exp_regress(); R6.exp_controls()
    E06 = ROOT / 'edi06' / 'results'
    rows = {}
    for name in ['regress', 'controls']:
        d = S.diff(json.loads((R6.OUT / f'{name}.json').read_text()), json.loads((E06 / f'{name}.json').read_text()))
        rows[name] = dict(differences=d, identical_decisions=not d)
    n = 6; w = wl(n, 6000 + n); out = {}
    # EDI08 defaults == EDI07 (decisions and every EDI07 field), learning on
    tr = {}
    for nm, cls in (('edi07', EDI07), ('edi08', EDI08)):
        m = cls(n=n, cap=8, modules=1, nodes=NODES, kc=KC, circuits=len(w), pmax=256, policy='selective', learn=True, use_rules=True)
        for c in w:
            S.load_ckt(m, c)
        t = []
        while not m.halted():
            r = m.tick(); t.append((r.get('outcome'), r.get('result')))
        tr[nm] = (t, m)
    out['edi07_reproduced'] = dict(identical_outcome_trace=tr['edi07'][0] == tr['edi08'][0],
                                   edi07_fields_bitwise_equal=all(np.array_equal(tr['edi07'][1].s[k], tr['edi08'][1].s[k]) for k in EDI07.FIELDS),
                                   activations=dict(edi07=tr['edi07'][1].g.ticks, edi08=tr['edi08'][1].g.ticks))
    # everything off == EDI06S
    a = EDI06S(n=n, cap=8, modules=1, nodes=NODES, kc=KC, circuits=len(w), pmax=256, policy='selective')
    b = make(n, len(w), learn=False, use_rules=False)
    ta, tb = [], []
    for m, t in ((a, ta), (b, tb)):
        for c in w:
            S.load_ckt(m, c)
        while not m.halted():
            r = m.tick(); t.append((r.get('outcome'), r.get('result')))
    out['edi06s_reproduced'] = dict(identical_outcome_trace=ta == tb,
                                    edi06s_fields_bitwise_equal=all(np.array_equal(a.s[k], b.s[k]) for k in EDI06S.FIELDS),
                                    activations=dict(edi06s=a.g.ticks, edi08=b.g.ticks))
    dump('regress', dict(edi06_through_edi08=rows, **out, seconds=round(time.time() - t0, 1)))


# ====================================================================== admit (trust boundary)
def corrupt(src, kind, rng):
    """Labelled adversarial interventions on a COPY of a learned memory (returns machine)."""
    m = make(src.n, 8); m.s.update({k: src.s[k].copy() for k in src.s if k.startswith('r_')})
    rules = R7.rules_of(m)
    used = sorted(rules, key=lambda r: -r['uses'])
    targets = []
    if kind in ('semantic', 'multi'):
        picks = [r for r in used if r['rroot'] < r['KV'] and r['k'] >= 2][:(5 if kind == 'multi' else 1)]
        for r in picks:
            m.s['r_rroot'][r['slot']] = bits((r['rroot'] + 1) % r['k'], m.PRB); targets.append(('rhs_root', r['slot']))
    if kind in ('structural', 'multi'):
        r = next(r for r in used if len(r['lhs']) >= 2)
        m.s['r_lhs'][r['slot'], 0, 0] = bits(m.KV + len(r['lhs']) - 1, m.PRB)   # forward reference (cycle)
        targets.append(('forward_ref', r['slot']))
        r2 = next(x for x in used if x['slot'] != r['slot'])
        m.s['r_k'][r2['slot']] = bits(m.KV + 1, m.KB) if m.KV + 1 < 2 ** m.KB else bits(2 ** m.KB - 1, m.KB)   # k > KV
        targets.append(('k_out_of_range', r2['slot']))
    return m, targets


def exp_admit():
    t0 = time.time(); out = {}
    for n in (6, 8):
        src = make(n, 300, learn=True, use_rules=True, lazy='exact')
        phase(src, wl(n, 6000 + n))
        B = wl(n, 7000 + n)
        for kind in ('intact', 'semantic', 'structural', 'multi'):
            mem, targets = (src, []) if kind == 'intact' else corrupt(src, kind, random.Random(n))
            for mode in ('trusted', 'full', 'incremental', 'lazy'):
                if mode == 'trusted' and kind in ('structural', 'multi'):
                    out[f'n{n}_{kind}_{mode}'] = dict(skipped='trusted admission of a structurally corrupt memory would '
                                                              'index outside the pattern (host crash); not run')
                    continue
                m = make(n, len(B), learn=False, use_rules=True, lazy='exact')
                a0 = m.g.ticks; r0 = dict(m.g.by_region)
                m.admit_rules(mem, mode=mode)
                admit_cost = m.g.ticks - a0
                p = phase(m, B)
                rules = R7.rules_of(m)
                if mode == 'full':                       # export offered memory + endogenous verdicts (Lean C8)
                    offered = {r['slot']: r for r in R7.rules_of(mem)}
                    (OUT / f'admit_offered_n{n}_{kind}.json').write_text(json.dumps(
                        [dict(offered[e['src']], verdict=e['verdict']) for e in m.admit_log], indent=0))
                out[f'n{n}_{kind}_{mode}'] = dict(verdicts={v: sum(e['verdict'] == v for e in m.admit_log)
                                                            for v in {e['verdict'] for e in m.admit_log}},n=n, corruption=kind, targets=targets, mode=mode, admit_activations=admit_cost,
                                                  admit_regions={k: int(v - r0.get(k, 0)) for k, v in m.g.by_region.items() if k.startswith('admit')},
                                                  counters={k: m.counters[k] for k in m.counters if k.startswith(('admit', 'lazy'))},
                                                  rules_enabled=len(rules), rules_enabled_valid=sum(R7.rule_tt(r) for r in rules),
                                                  phase=strip({k: p[k] for k in ('activations', 'counters', 'audit', 'regions', 'seconds')}))
                a = p['audit']
                print(n, kind, mode, 'admit', admit_cost, 'act', p['activations'], 'err', a['pair_errors'], 'unsound', a['unsound_pairs'],
                      'enabled', len(rules), flush=True)
        # incremental with an already-certified receiver: receiver learns on its own workload, then admits src
        for mode in ('full', 'incremental'):
            m = make(n, 600, learn=True, use_rules=True, lazy='exact')
            phase(m, wl(n, 8000 + n))
            a0 = m.g.ticks; m.admit_rules(src, mode=mode); c = m.g.ticks - a0
            out[f'n{n}_receiver_with_memory_{mode}'] = dict(admit_activations=c, counters={k: m.counters[k] for k in m.counters if k.startswith('admit')})
            print(n, 'receiver', mode, c, out[f'n{n}_receiver_with_memory_{mode}']['counters'], flush=True)
        # re-admission: the receiver already certified src's memory; offering it again must be reuse
        for mode in ('full', 'incremental'):
            m = make(n, 8, learn=False, use_rules=True, lazy='exact')
            m.admit_rules(src, mode='full')
            a0 = m.g.ticks; m.admit_rules(src, mode=mode); c = m.g.ticks - a0
            out[f'n{n}_readmit_{mode}'] = dict(admit_activations=c, counters={k: m.counters[k] for k in m.counters if k.startswith('admit')},
                                               verdicts_second={v: sum(e['verdict'] == v for e in m.admit_log[-int(src.s['r_v'].sum()):])
                                                                for v in {e['verdict'] for e in m.admit_log}})
            print(n, 'readmit', mode, c, out[f'n{n}_readmit_{mode}']['verdicts_second'], flush=True)
    dump('admit', dict(rows=out, seconds=round(time.time() - t0, 1)))


# ====================================================================== lazy (A + D)
LAZY_CONFIGS = [('S2', dict(learn=False, use_rules=False)), ('S2_exact', dict(learn=False, use_rules=False, lazy='exact')),
                ('S2_retain', dict(learn=False, use_rules=False, retain=True)),
                ('S2_retain_exact', dict(learn=False, use_rules=False, retain=True, lazy='exact')),
                ('L', dict(learn=True, use_rules=True, shadow=True)), ('L_exact', dict(learn=True, use_rules=True, lazy='exact', shadow=True))]


def exp_lazy(n, seed):
    n, seed = int(n), int(seed)
    A, B = wl(n, 6000 + n + 1000 * seed), wl(n, 7000 + n + 1000 * seed)
    rows = []
    for name, cfg in LAZY_CONFIGS:
        t0 = time.time()
        m = make(n, len(A) + len(B), **cfg)
        try:
            pa = phase(m, A, trace=True)
            ck = OUT / f'_lazy_n{n}_s{seed}_{name}.npz'; m.save(ck)
            m2 = EDI08.load(ck, **{k: v for k, v in cfg.items() if k in ('lazy', 'shadow')}); ck.unlink()
            m2.counters = dict(m.counters); m2.dec_log = list(m.dec_log); m2.shadow_ticks = getattr(m, 'shadow_ticks', 0)
            m2.learn_log = list(m.learn_log)
            persist_ok = all(np.array_equal(m.s[k], m2.s[k]) for k in EDI08.FIELDS) and m2.g.ticks >= 0
            pb = phase(m2, B, trace=True)
            row = dict(config=name, settings=cfg, n=n, seed=seed, phaseA=strip(pa), phaseB=strip(pb),
                       traceA=pa['_trace'], traceB=pb['_trace'], persistence_identical=persist_ok,
                       rules=int(m2.s['r_v'].sum()), seconds=round(time.time() - t0, 1))
        except RuntimeError as e:
            row = dict(config=name, settings=cfg, n=n, seed=seed, error=str(e), seconds=round(time.time() - t0, 1))
        rows.append(row)
        print(name, n, seed, row.get('error') or (row['phaseA']['activations'], row['phaseB']['activations'],
                                                   row['phaseA']['audit']['pair_errors'], row['phaseB']['audit']['pair_errors']), row['seconds'], 's', flush=True)
    # decision equivalence eager vs exact
    by = {r['config']: r for r in rows}
    eq = {}
    for a_, b_ in (('S2', 'S2_exact'), ('S2_retain', 'S2_retain_exact'), ('L', 'L_exact')):
        if 'error' not in by[a_] and 'error' not in by[b_]:
            eq[f'{a_}=={b_}'] = by[a_]['traceA'] == by[b_]['traceA'] and by[a_]['traceB'] == by[b_]['traceB']
    for r in rows:
        r.pop('traceA', None); r.pop('traceB', None)
    dump(f'lazy_n{n}_s{seed}', dict(n=n, seed=seed, decision_equivalence=eq, rows=rows))


# ====================================================================== judge (B)
# B4 runs before B2: B2's attempt probability is matched to B4's realised attempt rate
JUDGE_CONFIGS = [('B0_none', dict(use_rules=False, learn=False)), ('B1_always', dict(judge='always', shadow=True)),
                 ('B3_fixed', dict(judge='fixed')), ('B4_cost', dict(judge='cost')), ('B2_random', dict(judge='random')),
                 ('B5_learned', dict(judge='learned')), ('B6_hybrid', dict(judge='hybrid'))]
JUDGE_ACQ_CONFIGS = [('B4A_cost_acq', dict(judge='cost', judge_learn=True)), ('B5A_learned_acq', dict(judge='learned', judge_learn=True)),
                     ('B6A_hybrid_acq', dict(judge='hybrid', judge_learn=True))]
HELD = ('Fvar', 'Fnear', 'Frand')


def calibrate_fixed(n, pmax=None):
    """B3 calibration on a separate calibration seed (99): run B1 with shadow checks and pick
    the support threshold t minimizing the logged cost of attempts + checks (offline, once)."""
    cal = OUT / (f'judge_calibration_n{n}' + (f'_p{pmax}' if pmax else '') + '.json')
    if cal.exists():
        return json.loads(cal.read_text())
    m = make(n, 400, learn=True, use_rules=True, lazy='exact', judge='always', shadow=True, **({'pmax': pmax} if pmax else {}))
    p = phase(m, wl(n, 6000 + n + 99 * 1000))
    D = p['decisions']; best = None; table = {}
    for t in range(n + 1):
        cost = 0
        for d in D:
            if d['S'] >= t:                      # attempt
                cost += d.get('t_attempt', 0) + (d.get('t_check', 0) if not d.get('hit') else 0)
            else:                                # skip: pay the check (shadow when the rule hit)
                cost += d.get('t_check', d.get('t_shadow', 0))
        table[t] = cost
        if best is None or cost < table[best]:
            best = t
    res = dict(n=n, seed=99, threshold=best, cost_by_threshold=table, decisions=len(D),
               attempt_rate_at_threshold=sum(d['S'] >= best for d in D) / max(1, len(D)))
    cal.write_text(json.dumps(res, indent=1))
    return res


def oracle(D):
    """B7 (diagnostic): attempt exactly when the rule would hit AND the attempt is cheaper
    than the check it replaces; never pay a failed attempt."""
    actual = sum(d.get('t_judge', 0) + d.get('t_attempt', 0) + (0 if d.get('hit') else d.get('t_check', 0)) for d in D)
    orc = sum(min(d['t_attempt'], d['t_shadow']) if d.get('hit') else d.get('t_check', 0) for d in D)
    return dict(decision_cost_actual=actual, decision_cost_oracle=orc, saving=actual - orc,
                hits=sum(d.get('hit', 0) for d in D), misses=sum(1 for d in D if d.get('attempt') and not d.get('hit')),
                replaced_check_cost=sum(d.get('t_shadow', 0) for d in D if d.get('hit')),
                hit_attempt_cost=sum(d.get('t_attempt', 0) for d in D if d.get('hit')),
                miss_attempt_cost=sum(d.get('t_attempt', 0) for d in D if d.get('attempt') and not d.get('hit')))


def exp_judge(n, seed, configs=None, tag='', pmax=None):
    """pmax: observation-point register width.  Default 256 (all other experiments); at n = 10
    the held families need more distinguishing points than 256 lanes (RuntimeError 'observation
    point register full', logs/judge_10_0.log), so n = 10 judgment runs with pmax = 1024 = 2^n."""
    n, seed = int(n), int(seed)
    pmax = int(pmax) if pmax else None
    configs = configs or JUDGE_CONFIGS
    cal = calibrate_fixed(n, pmax)
    if pmax:
        configs = [(nm, dict(c, pmax=pmax)) for nm, c in configs]
        tag += f'_p{pmax}'
    A = wl(n, 6000 + n + 1000 * seed)
    Hs = {f: wl(n, 9000 + n + 1000 * seed + 17 * i, f) for i, f in enumerate(HELD)}
    rows = []; q = None
    for name, cfg in configs:
        cfg = dict(dict(learn=True, use_rules=True, lazy='exact'), **cfg)
        if name == 'B3_fixed':
            cfg['jt'] = cal['threshold']
        if name == 'B2_random':
            assert q is not None, 'B2 must follow B4'
            cfg['jq'] = max(1, min(65535, int(65536 * q)))
        t0 = time.time()
        m = make(n, len(A), **cfg)
        ph = {'A_std': phase(m, A)}
        for f, h in Hs.items():                  # fresh workspace, persistent knowledge carried (identical start per family)
            mf = carry(m, n, len(h), **cfg)
            ph[f'B_{f}'] = phase(mf, h)
        if name == 'B4_cost':
            dec = sum(p['counters'].get('judge_decisions', 0) for p in ph.values())
            q = sum(p['counters'].get('judge_attempt', 0) for p in ph.values()) / max(1, dec)
        row = dict(config=name, settings=cfg, n=n, seed=seed, phases={k: strip(v) for k, v in ph.items()},
                   rules=int(m.s['r_v'].sum()), seconds=round(time.time() - t0, 1))
        if name == 'B1_always':
            row['oracle_B7'] = {k: oracle(v['decisions']) for k, v in ph.items()}
        for v in row['phases'].values():
            v['n_decisions'] = len(v['decisions'])
            if name != 'B1_always':
                v.pop('decisions')
        if name == 'B1_always':
            for v in row['phases'].values():
                v['decisions'] = v['decisions'][:0]
        rows.append(row)
        print(name, n, seed, {k: (round(v['activations'] / 1e9, 2), v['audit']['pair_errors'], v['counters'].get('judge_attempt', 0),
                                  v['counters'].get('rule_learned_hits', 0)) for k, v in row['phases'].items()}, row['seconds'], 's', flush=True)
    dump(f'judge_n{n}_s{seed}{tag}', dict(n=n, seed=seed, pmax=pmax or 256, calibration=cal, random_attempt_rate=q, rows=rows))


# ====================================================================== history (I)
def exp_history(n, seed):
    n, seed = int(n), int(seed)
    A = wl(n, 6000 + n + 1000 * seed)
    src = make(n, 600, learn=True, use_rules=True, lazy='exact', judge='learned')
    phase(src, A)
    J = {k: src.s[k].copy() for k in ('j_att', 'j_hit', 'j_cnt', 'j_cone', 'j_work')}
    rng = random.Random(1000 + seed)
    nb = n + 1

    def variant(kind):
        if kind == 'genuine':
            return {k: v.copy() for k, v in J.items()}
        if kind == 'fresh':
            return {k: np.zeros_like(v) for k, v in J.items()}
        if kind == 'shuffled':                                      # bucket rows permuted jointly
            perm = list(range(nb)); rng.shuffle(perm)
            return {k: v[perm].copy() for k, v in J.items()}
        if kind == 'frequency_matched':                             # same attempts per bucket, global hit rate
            att = [num(J['j_att'][i]) for i in range(nb)]; hit = [num(J['j_hit'][i]) for i in range(nb)]
            rate = sum(hit) / max(1, sum(att))
            out = {k: v.copy() for k, v in J.items()}
            out['j_hit'] = np.array([bits(min(4095, round(a * rate)), 12) for a in att], np.uint8)
            return out
        if kind == 'association_free':                              # hit counts permuted independently of attempts
            out = {k: v.copy() for k, v in J.items()}
            perm = list(range(nb)); rng.shuffle(perm)
            out['j_hit'] = J['j_hit'][perm].copy()
            return out
    rows = []
    for f in HELD:
        H = wl(n, 9000 + n + 1000 * seed + 17 * HELD.index(f), f)
        for kind in ('genuine', 'fresh', 'shuffled', 'frequency_matched', 'association_free', 'best_fixed', 'always'):
            jd = 'learned' if kind not in ('best_fixed', 'always') else ('fixed' if kind == 'best_fixed' else 'always')
            m = make(n, len(H), learn=False, use_rules=True, lazy='exact', judge=jd,
                     jt=calibrate_fixed(n)['threshold'], shadow=(kind == 'always'))
            m.admit_rules(src, mode='full')                              # identical, endogenously certified rule memory in every arm
            if jd == 'learned':
                for k, v in variant(kind).items():
                    m.s[k] = v
            a0 = m.g.ticks
            p = phase(m, H)
            row = dict(family=f, history=kind, activations=p['activations'], audit={k: p['audit'][k] for k in ('pair_errors', 'unsound_pairs')},
                       counters={k: p['counters'].get(k, 0) for k in ('judge_attempt', 'judge_skip', 'rule_learned_hits', 'checks', 'rule_attempts')},
                       decision_regions={k: v for k, v in p['regions'].items() if k.startswith(('rule_', 'judge', 'check'))})
            if kind == 'always':
                row['oracle_B7'] = oracle(p['decisions'])
            rows.append(row)
            print(n, seed, f, kind, round(p['activations'] / 1e9, 3), row['counters'], flush=True)
    dump(f'history_n{n}_s{seed}', dict(n=n, seed=seed, source_rules=int(src.s['r_v'].sum()), rows=rows))


# ====================================================================== acquire (E, F, G)
ACQ_CONFIGS = [('S2', dict(learn=False, use_rules=False)), ('L', dict()), ('L_negcache', dict(neg_cache=True)),
               ('L_const', dict(const_pat=True)), ('L_const_negcache', dict(const_pat=True, neg_cache=True)),
               ('L_learngate4', dict(learn_gate=4)), ('L_reclaim', dict(reclaim='uses', rule_cap=16)),
               ('L_cap16', dict(rule_cap=16)), ('L_cost_const_negcache', dict(const_pat=True, neg_cache=True, judge='cost'))]


def exp_acquire(n, seed):
    n, seed = int(n), int(seed)
    A, B = wl(n, 6000 + n + 1000 * seed), wl(n, 7000 + n + 1000 * seed)
    rows = []
    for name, cfg in ACQ_CONFIGS:
        cfg = dict(dict(learn=True, use_rules=True, lazy='exact'), **cfg)
        t0 = time.time()
        m = make(n, len(A) + len(B), **cfg)
        pa = phase(m, A); pb = phase(m, B)
        rules = R7.rules_of(m)
        lc = {}
        for r in m.learn_log:
            lc[r['result']] = lc.get(r['result'], 0) + 1
        rows.append(dict(config=name, settings=cfg, n=n, seed=seed, phaseA=strip(pa), phaseB=strip(pb), learn_results=lc,
                         rules=len(rules), rules_valid=sum(_rule_tt08(r, m) for r in rules), seconds=round(time.time() - t0, 1)))
        for v in (rows[-1]['phaseA'], rows[-1]['phaseB']):
            v.pop('decisions')
        print(name, n, seed, round(pa['activations'] / 1e9, 2), round(pb['activations'] / 1e9, 2), pa['audit']['pair_errors'],
              pb['audit']['pair_errors'], lc, len(rules), rows[-1]['seconds'], 's', flush=True)
        if name in ('L', 'L_const'):
            (OUT / f'rules_{name}_n{n}_s{seed}.json').write_text(json.dumps(rules, indent=0))
    dump(f'acquire_n{n}_s{seed}', dict(n=n, seed=seed, rows=rows))


def _rule_tt08(rule, m):
    """Independent truth-table check of an exported rule, constants included."""
    k, KV = rule['k'], rule['KV']; L = 2 ** k; full = (1 << L) - 1
    base = {i: sum(((t >> i) & 1) << t for t in range(L)) for i in range(k)}
    base[m.CREF0], base[m.CREF1] = 0, full
    def ev(nodes, root):
        v = dict(base)
        for j, (x, y) in enumerate(nodes):
            v[KV + j] = full ^ (v[x] & v[y])
        return v[root]
    return ev(rule['lhs'], rule['lroot']) == ev(rule['rhs'], rule['rroot'])


# ====================================================================== knowledge geometry (F)
def canon(rule):
    """Canonical form of a rule up to formal-variable renaming and NAND commutativity
    (host-side ANALYSIS only)."""
    KV = rule['KV']
    def tree(nodes, ref):
        if ref < KV:
            return ('v', ref)
        if ref >= KV + 12:
            return ('c', ref)
        x, y = nodes[ref - KV]
        a, b = tree(nodes, x), tree(nodes, y)
        return ('n',) + tuple(sorted((a, b), key=repr))
    l, r = tree(rule['lhs'], rule['lroot']), tree(rule['rhs'], rule['rroot'])
    order = []
    def collect(t):
        if t[0] == 'v':
            if t[1] not in order:
                order.append(t[1])
        elif t[0] == 'n':
            collect(t[1]); collect(t[2])
    collect(l); collect(r)
    ren = {v: i for i, v in enumerate(order)}
    def rn(t):
        return ('v', ren[t[1]]) if t[0] == 'v' else t if t[0] == 'c' else ('n',) + tuple(sorted((rn(t[1]), rn(t[2])), key=repr))
    return repr((rn(l), rn(r)))


def instance_of(general, special):
    """Is `special`'s LHS an instance of `general`'s LHS (with RHS consistent)?  Host analysis."""
    def tree(rule, side):
        nodes, ref = (rule['lhs'], rule['lroot']) if side == 'l' else (rule['rhs'], rule['rroot'])
        KV = rule['KV']
        def t(r):
            if r < KV:
                return ('v', r)
            if r >= KV + 12:
                return ('c', r)
            x, y = nodes[r - KV]
            return ('n', t(x), t(y))
        return t(ref)
    def match(p, e, b):
        if p[0] == 'v':
            if p[1] in b:
                return b if b[p[1]] == e else None
            nb = dict(b); nb[p[1]] = e; return nb
        if p[0] == 'c':
            return b if e == p else None
        if e[0] != 'n':
            return None
        for (u, v) in ((e[1], e[2]), (e[2], e[1])):
            b1 = match(p[1], u, b)
            if b1 is not None:
                b2 = match(p[2], v, b1)
                if b2 is not None:
                    return b2
        return None
    b = match(tree(general, 'l'), tree(special, 'l'), {})
    if b is None:
        return False
    return match(tree(general, 'r'), tree(special, 'r'), b) is not None


def exp_knowledge():
    out = {}
    files = sorted(OUT.glob('rules_L*_n*_s*.json')) + sorted((ROOT / 'edi07' / 'results').glob('rules_n*.json'))
    for f in files:
        rules = json.loads(f.read_text())
        cf = [canon(r) for r in rules]
        sub = [(i, j) for i, a in enumerate(rules) for j, b in enumerate(rules) if i != j and cf[i] != cf[j] and instance_of(a, b)]
        uses = sorted((r['uses'] for r in rules), reverse=True)
        out[f.name] = dict(rules=len(rules), distinct_up_to_renaming_and_commutativity=len(set(cf)),
                           subsumed_rules=len({j for _, j in sub}), subsumption_pairs=len(sub),
                           zero_use_rules=sum(u == 0 for u in uses), uses_top5=uses[:5], uses_total=sum(uses),
                           use_share_top10pct=round(sum(uses[:max(1, len(uses) // 10)]) / max(1, sum(uses)), 3),
                           k_hist={str(k): sum(r['k'] == k for r in rules) for k in range(7)},
                           size_hist={str(s): sum(len(r['lhs']) + len(r['rhs']) == s for r in rules) for s in range(25)})
        print(f.name, {k: v for k, v in out[f.name].items() if not k.endswith('hist')}, flush=True)
    dump('knowledge', out)


if __name__ == '__main__':
    exp = sys.argv[1]
    {'regress': exp_regress, 'admit': exp_admit, 'lazy': lambda: exp_lazy(*sys.argv[2:4]),
     'judge': lambda: exp_judge(*sys.argv[2:4], pmax=(sys.argv[4:5] or [None])[0]),
     'judgeacq': lambda: exp_judge(*sys.argv[2:4], configs=JUDGE_ACQ_CONFIGS, tag='_acq', pmax=(sys.argv[4:5] or [None])[0]), 'history': lambda: exp_history(*sys.argv[2:4]),
     'acquire': lambda: exp_acquire(*sys.argv[2:4]), 'knowledge': exp_knowledge}[exp]()
