"""EDI07 experiments.  `python3 -I run.py <experiment> [n]` writes results/<experiment>.json.

  regress   EDI06 regress + controls through EDI07 (decisions equal to recorded EDI06);
            EDI07 with lemma memory off reproduces EDI06S (n = 6, S2 and S2+retain) bit for bit
  learn n   phase A: workload seed 6000+n (the EDI06S workload); save/restore; phase B: a
            fresh workload (seed 7000+n, new instances).  Configs: S2 (no lemmas), L (learn+use),
            L_noindex (no discrimination index), L_sgate (lemmas tried only when the joint support is
            >= SGATE; exploratory), X_gen_cut (NEGATIVE CONTROL: no generalization certificate).  Rules are exported to results/rules_n<n>.json for the Lean certificate.
  transfer  lemma memory learned at n = 6 migrated (H_init) into fresh machines at n = 8 and n = 10
  controls  corrupted-lemma control (one learned rule's RHS redirected) on a fresh workload
"""
import hashlib, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
E06S, E06, E05 = HERE.parent / 'edi06s', HERE.parent / 'edi06', HERE.parent / 'edi05'
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(E06S)); sys.path.insert(2, str(E06)); sys.path.insert(3, str(E05))
from gates import bits, num                       # noqa: E402
from edi07 import EDI07, JUST                     # noqa: E402
from edi06s import EDI06S                         # noqa: E402
import reference06s as Q                          # noqa: E402

spec = importlib.util.spec_from_file_location('edi06s_run', E06S / 'run.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)      # load_ckt, run_to_idle, audit, diff
OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
KC, NODES = 64, 1536
SGATE = 6        # L_sgate: EXPLORATORY, chosen after the n = 6 cost diagnostic: lemmas only for checks of >= 2^6 lanes
LANE_KEYS = ('eval_lanes_sig', 'eval_lanes_refine', 'eval_lanes_check')


def dump(name, obj):
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in obj.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 800}, indent=1)[:4000], flush=True)


def make(n, circuits, **kw):
    return EDI07(n=n, cap=max(8, n + 2), modules=1, nodes=NODES, kc=KC, circuits=circuits, pmax=256,
                 policy='selective', **kw)


def regions(m):
    return {k: int(v) for k, v in sorted(m.g.by_region.items())}


def rules_of(m):
    st = m.s; out = []
    for r in np.flatnonzero(st['r_v']):
        lhs = [(num(st['r_lhs'][r, i, 0]), num(st['r_lhs'][r, i, 1])) for i in range(m.EP) if st['r_lv'][r, i]]
        rhs = [(num(st['r_rhs'][r, i, 0]), num(st['r_rhs'][r, i, 1])) for i in range(m.EP) if st['r_rv'][r, i]]
        out.append(dict(slot=int(r), k=num(st['r_k'][r]), lhs=lhs, lroot=num(st['r_lroot'][r]), rhs=rhs,
                        rroot=num(st['r_rroot'][r]), uses=num(st['r_uses'][r]), KV=m.KV))
    return out


def rule_tt(rule):
    """Independent check of a stored rule: both sides on all 2^k formal assignments."""
    k, KV = rule['k'], rule['KV']; L = 2 ** k; full = (1 << L) - 1
    base = {i: sum(((t >> i) & 1) << t for t in range(L)) for i in range(k)}
    def ev(nodes, root):
        v = dict(base)
        for j, (x, y) in enumerate(nodes):
            v[KV + j] = full ^ (v[x] & v[y])
        return v[root]
    return ev(rule['lhs'], rule['lroot']) == ev(rule['rhs'], rule['rroot'])


def phase(m, wl):
    t0 = time.time(); act0 = m.g.ticks; c0 = dict(m.counters); r0 = dict(m.g.by_region)
    m.check_log = []
    slots = [S.load_ckt(m, c)['slot'] for c in wl]
    ticks, outcomes = S.run_to_idle(m)
    aud = S.audit(m, wl, slots, m.check_log)
    cnt = {k: v - c0.get(k, 0) for k, v in m.counters.items()}
    reg = {k: int(v - r0.get(k, 0)) for k, v in m.g.by_region.items()}
    return dict(circuits=len(wl), ticks=ticks, outcomes=outcomes, activations=m.g.ticks - act0, regions=reg,
                counters=cnt, lane_evaluations=sum(cnt.get(k, 0) for k in LANE_KEYS), audit=aud,
                seconds=round(time.time() - t0, 1)), slots


# ====================================================================== regress
def exp_regress():
    t0 = time.time()
    R6 = S.load_r6(); R6.EDI06 = EDI07
    R6.OUT = OUT / 'edi06_through_edi07'; R6.OUT.mkdir(exist_ok=True)
    R6.exp_regress(); R6.exp_controls()
    rows = {}
    for name in ['regress', 'controls']:
        d = S.diff(json.loads((R6.OUT / f'{name}.json').read_text()), json.loads((E06 / 'results' / f'{name}.json').read_text()))
        rows[name] = dict(differences=d, identical_decisions=not d)
    # EDI07 with the lemma memory off == EDI06S
    n = 6; wl = Q.workload(n, 6000 + n, KC); eq = {}
    for retain in (False, True):
        a = EDI06S(n=n, cap=8, modules=1, nodes=NODES, kc=KC, circuits=len(wl), pmax=256, policy='selective', retain=retain)
        b = make(n, len(wl), retain=retain, learn=False, use_rules=False)
        ta, tb = [], []
        for m, tr in ((a, ta), (b, tb)):
            for c in wl:
                S.load_ckt(m, c)
            while not m.halted():
                r = m.tick(); tr.append((r.get('outcome'), r.get('result')))
        eq['retain' if retain else 'selective'] = dict(
            identical_outcome_trace=ta == tb, ticks=len(ta),
            edi06s_fields_bitwise_equal=all(np.array_equal(a.s[k], b.s[k]) for k in EDI06S.FIELDS))
    dump('regress', dict(edi06_through_edi07=rows, edi06s_reproduced=eq, seconds=round(time.time() - t0, 1)))


# ====================================================================== learn
CONFIGS = [('S2', dict(learn=False, use_rules=False)),
           ('L', dict(learn=True, use_rules=True)),
           ('L_noindex', dict(learn=True, use_rules=True, index=False)),
           ('L_sgate', dict(learn=True, use_rules=True, rule_min_support=SGATE)),
           ('X_gen_cut', dict(learn=True, use_rules=True, gen_cut=True))]


def exp_learn(n):
    n = int(n)
    A = Q.workload(n, 6000 + n, KC)
    B = Q.workload(n, 7000 + n, KC)
    rows = []
    for name, cfg in CONFIGS:
        t0 = time.time()
        m = make(n, len(A) + len(B), **cfg)
        pa, _ = phase(m, A)
        ck = OUT / f'learn_n{n}_{name}.npz'
        h0 = m.state_hash(); m.save(ck); m2 = EDI07.load(ck); h1 = m2.state_hash()
        m2.counters = dict(m.counters); ck.unlink()
        pb, _ = phase(m2, B)
        rules = rules_of(m2)
        lc = {}
        for r in m.learn_log:
            lc[r['result']] = lc.get(r['result'], 0) + 1
        just = {}
        for i in np.flatnonzero(m2.s['n_v']):
            j = JUST[num(m2.s['n_just'][i])]; just[j] = just.get(j, 0) + 1
        rows.append(dict(config=name, settings=cfg, n=n, phaseA=pa, phaseB=pb, persistence_identical=h0 == h1,
                         settings_restored=dict(gen_cut=m2.gen_cut == m.gen_cut, rule_min_support=m2.rule_min_support == m.rule_min_support),
                         rules=len(rules), rules_formally_valid=sum(rule_tt(r) for r in rules),
                         learn_results=lc, depth_histogram=_hist(r.get('depth', 0) for r in m.learn_log if r['result'] == 'learned'),
                         rule_uses=[r['uses'] for r in rules], node_justifications=just,
                         lemma_bits=m.RC * (1 + m.KB + 2 * m.EP * 2 * m.PRB + 2 * m.EP + 2 * m.PRB + m.UB + 4),
                         seconds=round(time.time() - t0, 1)))
        if name == 'L':
            (OUT / f'rules_n{n}.json').write_text(json.dumps(rules, indent=0))
        print(name, n, rows[-1]['seconds'], 's', 'A', pa['activations'], pa['audit']['pair_errors'], pa['counters']['checks'],
              'B', pb['activations'], pb['audit']['pair_errors'], pb['counters']['checks'], 'rules', len(rules), flush=True)
    dump(f'learn_n{n}', dict(n=n, seedA=6000 + n, seedB=7000 + n, circuitsA=len(A), circuitsB=len(B), rows=rows))


def _hist(it):
    h = {}
    for x in it:
        h[str(x)] = h.get(str(x), 0) + 1
    return h


# ====================================================================== transfer
def exp_transfer():
    src_n = 6
    src = make(src_n, 300, learn=True, use_rules=True)
    psrc, _ = phase(src, Q.workload(src_n, 6000 + src_n, KC))
    rows = []
    for n in (8, 10):
        B = Q.workload(n, 7000 + n, KC)
        for name, mig, learn in [('T0_none', False, False), ('T1_migrated_use_only', True, False),
                                 ('T2_migrated_and_learn', True, True), ('T3_learn_only', False, True)]:
            t0 = time.time()
            m = make(n, len(B), learn=learn, use_rules=True)
            if mig:
                m.migrate_rules(src)                               # H_init migration of the lemma memory
            pb, _ = phase(m, B)
            rows.append(dict(config=name, n=n, migrated=mig, learn=learn, phase=pb,
                             migrated_rules_used=int(sum(num(m.s['r_uses'][r]) > 0 for r in range(m.RC) if src.s['r_v'][r])) if mig else 0,
                             seconds=round(time.time() - t0, 1)))
            print(name, n, pb['activations'], pb['counters']['checks'], pb['audit']['pair_errors'], flush=True)
    dump('transfer', dict(source=dict(n=src_n, seed=6000 + src_n, rules=int(src.s['r_v'].sum()),
                                      activations=psrc['activations']), rows=rows))


# ====================================================================== controls
def exp_controls():
    """Corrupted lemma: redirect one used rule's RHS root to another formal variable (labelled
    adversarial intervention on the persisted lemma memory), then ingest a fresh workload."""
    n = 6
    src = make(n, 300, learn=True, use_rules=True)
    phase(src, Q.workload(n, 6006, KC))
    rules = rules_of(src)
    B = Q.workload(n, 7006, KC)
    out = {}
    for corrupt in (False, True):
        m = make(n, len(B), learn=False, use_rules=True)
        m.migrate_rules(src)
        target = None
        if corrupt:
            used = sorted(rules, key=lambda r: -r['uses'])
            for r in used:                                         # first heavily used rule whose RHS root is a variable
                if r['rroot'] < r['KV'] and r['k'] >= 2:
                    target = r; break
            if target is None:
                target = used[0]
            new_root = (target['rroot'] + 1) % target['k'] if target['rroot'] < target['KV'] else 0
            m.s['r_rroot'][target['slot']] = bits(new_root, m.PRB)
        pb, _ = phase(m, B)
        stored = rules_of(m)
        out['corrupted' if corrupt else 'intact'] = dict(
            phase={k: pb[k] for k in ('activations', 'counters')}, audit=pb['audit'],
            rules_formally_valid=sum(rule_tt(r) for r in stored), rules=len(stored),
            corrupted_rule=target and dict(slot=target['slot'], k=target['k'], uses_in_source=target['uses']))
        if corrupt:
            (OUT / 'rules_corrupted.json').write_text(json.dumps(stored, indent=0))
    dump('controls', out)


if __name__ == '__main__':
    exp = sys.argv[1]
    {'regress': exp_regress, 'learn': lambda: exp_learn(sys.argv[2]), 'transfer': exp_transfer,
     'controls': exp_controls}[exp]()
