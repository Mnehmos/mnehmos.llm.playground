"""EDI08 report: recomputes every reported number from results/*.json, evaluates the ten
qualification criteria SEPARATELY (directive §14), writes results/summary.json and SHA256SUMS.

  python3 -I report08.py
Exit status 0 even when a criterion is NOT met: criteria are findings, not tests.  The
script fails (status 1) only on an INTEGRITY violation (a soundness error, a missing
file, or a decision-equivalence failure that the documentation claims does not occur).
"""
import glob, hashlib, json, statistics, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
G = 1e9


def J(name):
    return json.loads((RES / name).read_text())


def files(pat):
    return sorted(RES.glob(pat))


integrity, crit, summary = [], {}, {}


def need(cond, msg):
    integrity.append((bool(cond), msg))


# ------------------------------------------------------------------ regress
rg = J('regress.json')
need(all(v['identical_decisions'] for v in rg['edi06_through_edi08'].values()), 'EDI06 regress+controls identical through EDI08')
need(rg['edi07_reproduced']['identical_outcome_trace'] and rg['edi07_reproduced']['edi07_fields_bitwise_equal'], 'EDI07 reproduced (trace, fields)')
need(rg['edi06s_reproduced']['identical_outcome_trace'] and rg['edi06s_reproduced']['edi06s_fields_bitwise_equal'], 'EDI06S reproduced (trace, fields)')
summary['regress'] = dict(
    edi07_activation_overhead=rg['edi07_reproduced']['activations']['edi08'] / rg['edi07_reproduced']['activations']['edi07'] - 1,
    edi06s_activation_overhead=rg['edi06s_reproduced']['activations']['edi08'] / rg['edi06s_reproduced']['activations']['edi06s'] - 1)

# ------------------------------------------------------------------ admission
ad = J('admit.json')['rows']
adm = {}
for k, r in ad.items():
    if 'skipped' in r:
        adm[k] = 'skipped'; continue
    if 'phase' not in r:
        adm[k] = dict(admit_activations=r['admit_activations'], counters=r['counters']); continue
    a = r['phase']['audit']
    adm[k] = dict(mode=r['mode'], corruption=r['corruption'], admit_activations=r['admit_activations'],
                  enabled=r['rules_enabled'], enabled_valid=r['rules_enabled_valid'], verdicts=r.get('verdicts'),
                  pair_errors=a['pair_errors'], unsound_pairs=a['unsound_pairs'], phase_activations=r['phase']['activations'])
    if r['mode'] != 'trusted':
        need(a['pair_errors'] == 0 and a['unsound_pairs'] == 0, f'admission {k}: sound')
        if r['mode'] == 'lazy':                  # lazy: uncertified residents allowed, but never used unless certified
            full = ad.get(k.replace('_lazy', '_full'), {})
            need(r['rules_enabled_valid'] >= full.get('rules_enabled', 0), f'admission {k}: all sound rules retained')
            adm[k]['resident_uncertified_unsound'] = r['rules_enabled'] - r['rules_enabled_valid']
        else:
            need(r['rules_enabled'] == r['rules_enabled_valid'], f'admission {k}: every enabled rule independently valid')
controls = {k: v for k, v in adm.items() if isinstance(v, dict) and v.get('mode') == 'trusted' and v['corruption'] != 'intact'}
need(all(v['unsound_pairs'] > 0 for v in controls.values()) and controls, 'trusted admission of corrupted memory is unsound (control has power)')
summary['admission'] = adm

# ------------------------------------------------------------------ lazy (A + D)
lz = {}
for f in files('lazy_n*_s*.json'):
    d = J(f.name); n, s = d['n'], d['seed']
    for k, v in d['decision_equivalence'].items():
        need(v, f'{f.name}: decisions {k}')
    for r in d['rows']:
        if 'error' in r:
            lz.setdefault(r['config'], {})[(n, s)] = dict(error=r['error']); continue
        need(r['persistence_identical'], f'{f.name} {r["config"]}: persistence')
        for p in ('phaseA', 'phaseB'):
            need(r[p]['audit']['pair_errors'] == 0 and r[p]['audit']['unsound_pairs'] == 0,
                 f'{f.name} {r["config"]} {p}: sound')
            need(r[p]['audit']['rep_signatures_correct'] == r[p]['audit']['representatives'], f'{f.name} {r["config"]} {p}: signatures (valid lanes)')
        lz.setdefault(r['config'], {})[(n, s)] = r
LZ = {}
for cfg, byk in lz.items():
    for (n, s), r in byk.items():
        if 'error' in r:
            continue
        for p in ('phaseA', 'phaseB'):
            x = r[p]
            LZ[(cfg, n, s, p)] = dict(act=x['activations'], regions=x['regions'], checks=x['counters'].get('checks', 0),
                                      hits=x['counters'].get('rule_learned_hits', 0), shadow=x['shadow_ticks'],
                                      coverage=x['audit'].get('valid_lane_coverage'), seconds=x['seconds'])


def ratio(c1, c0, n, p):
    v = [LZ[(c1, n, s, p)]['act'] / LZ[(c0, n, s, p)]['act'] for (c, nn, s, pp) in LZ if c == c1 and nn == n and pp == p and (c0, n, s, p) in LZ]
    return (round(statistics.mean(v), 4), round(min(v), 4), round(max(v), 4), len(v)) if v else None


ns = sorted({k[1] for k in LZ})
tab = {}
for n in ns:
    for p in ('phaseA', 'phaseB'):
        tab[f'n{n}_{p}'] = {f'{a}/{b}': ratio(a, b, n, p) for a, b in
                            (('S2_exact', 'S2'), ('S2_retain_exact', 'S2_retain'), ('L_exact', 'L'), ('L', 'S2'), ('L_exact', 'S2_exact'))}
summary['lazy_ratios(mean,min,max,seeds)'] = tab


# economic ceiling: perfect selection of equality lemmas on the exact base
def ceiling(n, s, p):
    """Upper bound on what equality lemmas can save on top of the exact base: every check they
    replaced (shadow cost), at zero attempt / match / maintenance / learning cost."""
    b, l = LZ.get(('S2_exact', n, s, p)), LZ.get(('L_exact', n, s, p))
    if not b or not l:
        return None
    return dict(base=b['act'], lemmas=l['act'], replaced_check_cost=l['shadow'],
                ceiling_fraction=round(l['shadow'] / b['act'], 4), actual_fraction=round(1 - l['act'] / b['act'], 4))


summary['equality_lemma_ceiling'] = {f'n{n}_s{s}_{p}': ceiling(n, s, p) for (c, n, s, p) in LZ if c == 'L_exact'}


# region geometry on the exact base
def geometry(cfg):
    out = {}
    for (c, n, s, p), v in LZ.items():
        if c != cfg:
            continue
        tot = v['act']
        out.setdefault(f'n{n}_{p}', []).append({k: x / tot for k, x in v['regions'].items()})
    return {k: dict(sorted(((r, round(statistics.mean(d.get(r, 0) for d in L), 4)) for r in set().union(*L)), key=lambda t: -t[1])[:14])
            for k, L in out.items()}


summary['region_share_S2'] = geometry('S2')
summary['region_share_S2_exact'] = geometry('S2_exact')
summary['region_share_L_exact'] = geometry('L_exact')

# ------------------------------------------------------------------ judgment (B)
JD = {}
NK = lambda d: str(d['n']) if d.get('pmax', 256) == 256 else f"{d['n']}_p{d['pmax']}"   # n=10 judgment runs at pmax=1024
for f in files('judge_n*_s*.json'):
    d = J(f.name)
    for r in d['rows']:
        for ph, v in r['phases'].items():
            need(v['audit']['pair_errors'] == 0 and v['audit']['unsound_pairs'] == 0, f'{f.name} {r["config"]} {ph}: sound')
            JD[(r['config'], NK(d), d['seed'], ph)] = dict(act=v['activations'], attempts=v['counters'].get('judge_attempt', 0),
                                                            hits=v['counters'].get('rule_learned_hits', 0), checks=v['counters'].get('checks', 0))
        if 'oracle_B7' in r:
            for ph, o in r['oracle_B7'].items():
                JD[('B7_oracle', NK(d), d['seed'], ph)] = dict(
                    act=JD[('B1_always', NK(d), d['seed'], ph)]['act'] - o['saving'], diagnostic=True, saving_vs_B1=o['saving'])
cfgs = sorted({k[0] for k in JD}); phs = sorted({k[3] for k in JD})
jt = {}
for n in sorted({k[1] for k in JD}):
    for ph in phs:
        row = {}
        for c in cfgs:
            v = [JD[(c, n, s, ph)]['act'] / JD[('B0_none', n, s, ph)]['act'] for (cc, nn, s, pp) in JD
                 if cc == c and nn == n and pp == ph and ('B0_none', n, s, ph) in JD]
            if v:
                row[c] = (round(statistics.mean(v), 4), round(min(v), 4), round(max(v), 4), len(v))
        jt[f'n{n}_{ph}'] = row
summary['judge_ratio_to_B0(mean,min,max,seeds)'] = jt

# ------------------------------------------------------------------ history (I)
HI = {}
for f in files('history_n*_s*.json'):
    d = J(f.name)
    for r in d['rows']:
        need(r['audit']['pair_errors'] == 0 and r['audit']['unsound_pairs'] == 0, f'{f.name} {r["family"]} {r["history"]}: sound')
        HI.setdefault((d['n'], r['family']), {}).setdefault(r['history'], []).append(r['activations'])
summary['history'] = {f'n{n}_{fam}': {h: round(statistics.mean(v) / G, 4) for h, v in hs.items()} for (n, fam), hs in HI.items()}

# ------------------------------------------------------------------ acquisition (E, F, G)
AQ = {}
for f in files('acquire_n*_s*.json'):
    d = J(f.name)
    for r in d['rows']:
        for p in ('phaseA', 'phaseB'):
            need(r[p]['audit']['pair_errors'] == 0 and r[p]['audit']['unsound_pairs'] == 0, f'{f.name} {r["config"]} {p}: sound')
        need(r['rules'] == r['rules_valid'], f'{f.name} {r["config"]}: rules independently valid')
        AQ.setdefault((d['n'], r['config']), []).append(dict(A=r['phaseA']['activations'], B=r['phaseB']['activations'],
                                                             learn=r['learn_results'], rules=r['rules'],
                                                             negc_hits=r['phaseA']['counters'].get('negc_hits', 0) + r['phaseB']['counters'].get('negc_hits', 0),
                                                             const_frontier=r['phaseA']['counters'].get('const_frontier', 0) + r['phaseB']['counters'].get('const_frontier', 0),
                                                             reclaimed=r['phaseA']['counters'].get('reclaimed', 0) + r['phaseB']['counters'].get('reclaimed', 0)))
summary['acquire'] = {f'n{n}_{c}': dict(A=round(statistics.mean(x['A'] for x in v) / G, 3), B=round(statistics.mean(x['B'] for x in v) / G, 3),
                                         seeds=len(v), learn=v[0]['learn'], rules=[x['rules'] for x in v], negc_hits=[x['negc_hits'] for x in v],
                                         const_frontier=[x['const_frontier'] for x in v], reclaimed=[x['reclaimed'] for x in v])
                      for (n, c), v in AQ.items()}
if (RES / 'knowledge.json').exists():
    summary['knowledge'] = J('knowledge.json')

# ------------------------------------------------------------------ Lean
LOGS = HERE / 'logs'
ax = (LOGS / 'axioms08.txt').read_text() if (LOGS / 'axioms08.txt').exists() else ''
bad_ax = [l for l in ax.splitlines() if 'sorryAx' in l or ('depends on axioms' in l and any(
    a not in ('propext', 'Classical.choice', 'Quot.sound') for a in l.split('[')[1].rstrip(']').replace(' ', '').split(',')))]
need(ax and not bad_ax, 'Lean E08_Local: standard axioms only')
cert = (LOGS / 'axioms08cert.txt').read_text() if (LOGS / 'axioms08cert.txt').exists() else ''
need(cert and 'sorryAx' not in cert and 'error' not in cert.lower(), 'Lean C8 certificate built, standard axioms only')
summary['lean'] = dict(e08_local_theorems=ax.count("'EDI."), c8_theorems=cert.count("'EDI."))


# ------------------------------------------------------------------ the ten criteria (§14), each separately
def mean_ratio(t, key):
    v = [r[key][0] for r in t.values() if r and r.get(key)]
    return statistics.mean(v) if v else None


lz_ex = [tab[k]['S2_exact/S2'] for k in tab if tab[k]['S2_exact/S2']]
crit['1_native_semantic_correctness'] = dict(
    met=all(ok for ok, m in integrity if 'sound' in m or 'signatures' in m),
    evidence='independent audit: 0 pair errors / 0 unsound pairs in every run; representative signatures correct on every valid lane')
crit['2_historical_preservation'] = dict(met=all(ok for ok, m in integrity if 'reproduced' in m or 'identical' in m or 'persistence' in m),
                                         evidence='EDI06 regress+controls, EDI06S and EDI07 reproduced (decisions and fields); activation overhead disclosed')
crit['3_endogenous_validation_integrity'] = dict(
    met=all(ok for ok, m in integrity if m.startswith('admission')) and bool(controls),
    evidence='receiver-side structural + semantic certification; corrupted memories quarantined; trusted control unsound; C8 kernel agreement')
crit['4_held_family_transfer'] = dict(
    met=None, evidence='see judge phases B_Fvar / B_Fnear / B_Frand and history families; reported per family in summary')
crit['5_positive_net_savings'] = dict(
    met=bool(lz_ex) and all(r[2] < 1 for r in lz_ex),
    evidence=f'S2_exact / S2 activation ratios (mean,min,max,seeds) by n/phase: {[(k, tab[k]["S2_exact/S2"]) for k in tab]}')
crit['6_reduced_dominant_refinement_expenditure'] = dict(
    met=all(LZ[k]['regions'].get('refine', 0) < 0.02 * LZ[k]['act'] for k in LZ if k[0] == 'S2_exact'),
    evidence='refine region share eager vs exact: ' + str({k: (summary['region_share_S2'].get(k, {}).get('refine'), summary['region_share_S2_exact'].get(k, {}).get('refine'))
                                                         for k in summary['region_share_S2']}))
le = [tab[k]['L_exact/S2_exact'] for k in tab if tab[k].get('L_exact/S2_exact')]
crit['7_economically_justified_acquisition'] = dict(
    met=bool(le) and all(r[2] < 1 for r in le),
    evidence=f'L_exact / S2_exact (lemma acquisition+use on the exact base): {le}; acquisition variants in summary.acquire')
best_nonzero = {}
for k, row in jt.items():
    b0 = row.get('B0_none', (1,))[0]
    prog = {c: row[c][0] for c in row if c not in ('B0_none', 'B7_oracle')}
    best_nonzero[k] = (min(prog, key=prog.get), round(min(prog.values()), 4), b0) if prog else None
crit['8_judgment_better_than_fixed_controls'] = dict(
    met=None, evidence=f'best policy per n/phase relative to B0 (lemmas off) -- see judge table: {best_nonzero}')
crit['9_genuine_history_benefit'] = dict(met=None, evidence='history arms per family in summary.history')
crit['10_native_execution_boundary'] = dict(
    met=False, evidence='host control (frontier, sorting, renumbering, deepening, recursive matching, loop scheduling) remains in Python; '
                        'counted as host_ops at declared unit cost, not gate activations (HOST_CHANNELS.md)')

# criteria 4, 8, 9 need judgment numbers
JUDGED = ('B4_cost', 'B5_learned', 'B6_hybrid', 'B4A_cost_acq', 'B5A_learned_acq', 'B6A_hybrid_acq')
FIXED = ('B0_none', 'B1_always', 'B2_random', 'B3_fixed')
if jt:
    held = {k: v for k, v in jt.items() if '_B_F' in k}
    best_j = {k: min(((v[c][0], c) for c in JUDGED if c in v), default=(9, None)) for k, v in held.items()}
    crit['4_held_family_transfer']['met'] = bool(held) and all(bj[0] < 1 for bj in best_j.values())
    crit['4_held_family_transfer']['evidence'] = ('soundness transfers (0 errors in every held-family phase); usefulness = best judged policy below '
                                                  f'B0 (lemmas off) on the held family: {best_j}')
    per = {}
    for c in JUDGED:
        rows = {k: v for k, v in jt.items() if c in v}
        if not rows:
            continue
        vs_all = all(v[c][0] < min(v[f][0] for f in FIXED if f in v) for v in rows.values())
        vs_use = sum(v[c][0] < min(v[f][0] for f in FIXED[1:] if f in v) for v in rows.values())
        per[c] = dict(beats_all_fixed_everywhere=vs_all, beats_B1_B2_B3_in=f'{vs_use}/{len(rows)}')
    crit['8_judgment_better_than_fixed_controls']['met'] = any(v['beats_all_fixed_everywhere'] for v in per.values())
    crit['8_judgment_better_than_fixed_controls']['evidence'] = f'per judged policy (fixed controls = B0..B3): {per}'
if HI:
    gen = {f'n{n}_{fam}': (round(statistics.mean(h['genuine']) / G, 4), min((round(statistics.mean(h[c]) / G, 4), c) for c in h if c not in ('genuine', 'always')))
           for (n, fam), h in HI.items() if 'genuine' in h}
    crit['9_genuine_history_benefit']['met'] = all(a < b[0] for a, b in gen.values())
    crit['9_genuine_history_benefit']['evidence'] = f'(genuine, (best control, which)) mean activations G: {gen}'


# ------------------------------------------------------------------ generated tables (results/TABLES.md)
def md(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def fmt(t):
    return '—' if not t else (f'{t[0]:.3f}' if t[3] == 1 else f'{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}] ({t[3]})')


T = ['# EDI08 generated tables', '', 'Generated by `report08.py` from `results/*.json`. Ratios: mean [min, max] (seeds).', '']
T += ['## Dependency-local refinement and the equality-lemma ceiling (activation ratios)', '']
T.append(md(['n / phase', 'S2_exact / S2', 'S2_retain_exact / S2_retain', 'L / S2', 'L_exact / S2_exact', 'lemma ceiling (replaced checks / S2_exact)'],
            [[k, fmt(v['S2_exact/S2']), fmt(v['S2_retain_exact/S2_retain']), fmt(v['L/S2']), fmt(v['L_exact/S2_exact']),
              ', '.join(f"{c['ceiling_fraction']:.3f}" for kk, c in sorted(summary['equality_lemma_ceiling'].items())
                        if c and kk.startswith(k.split('_')[0] + '_') and kk.endswith(k.split('_', 1)[1]))] for k, v in tab.items()]))
T += ['', '## Region shares (mean over seeds; top regions)', '']
for name in ('region_share_S2', 'region_share_S2_exact', 'region_share_L_exact'):
    T += [f'### {name[13:]}', '']
    T.append(md(['n / phase', 'top regions (share of activations)'],
                [[k, ', '.join(f'{r} {x:.3f}' for r, x in list(v.items())[:8])] for k, v in sorted(summary[name].items())]))
    T.append('')
T += ['## Judgment (activations / B0, exact base)', '']
cols = [c for c in ('B0_none', 'B1_always', 'B2_random', 'B3_fixed', 'B4_cost', 'B5_learned', 'B6_hybrid', 'B4A_cost_acq', 'B5A_learned_acq', 'B6A_hybrid_acq', 'B7_oracle')
        if any(c in v for v in jt.values())]
T.append(md(['n / family'] + cols, [[k] + [fmt(v.get(c)) for c in cols] for k, v in sorted(jt.items())]))
T += ['', '## Developmental history (mean activations, G)', '']
hcols = ['genuine', 'fresh', 'shuffled', 'frequency_matched', 'association_free', 'best_fixed', 'always']
T.append(md(['n / family'] + hcols, [[k] + [v.get(c, '—') for c in hcols] for k, v in sorted(summary['history'].items())]))
T += ['', '## Acquisition variants (mean activations, G)', '']
T.append(md(['n / config', 'phase A', 'phase B', 'seeds', 'rules', 'learn results (seed 0)', 'neg-cache hits', 'reclaimed'],
            [[k, v['A'], v['B'], v['seeds'], v['rules'], v['learn'], v['negc_hits'], v['reclaimed']] for k, v in sorted(summary['acquire'].items())]))
T += ['', '## Admission (trust boundary)', '']
T.append(md(['case', 'admit activations', 'enabled', 'enabled & valid', 'pair errors', 'unsound pairs', 'verdicts'],
            [[k, v['admit_activations'], v['enabled'], v['enabled_valid'], v['pair_errors'], v['unsound_pairs'], v['verdicts']]
             for k, v in sorted(adm.items()) if isinstance(v, dict) and 'enabled' in v]))
T.append('')
T.append(md(['case', 'admit activations', 'counters / verdicts'],
            [[k, v['admit_activations'], {kk: vv for kk, vv in v['counters'].items() if vv}] for k, v in sorted(adm.items()) if isinstance(v, dict) and 'enabled' not in v]))
if 'knowledge' in summary:
    T += ['', '## Knowledge geometry (offline analysis of exported memories)', '']
    T.append(md(['memory', 'rules', 'distinct (renaming, commutativity)', 'subsumed', 'zero-use', 'top-10% use share'],
                [[k, v['rules'], v['distinct_up_to_renaming_and_commutativity'], v['subsumed_rules'], v['zero_use_rules'], v['use_share_top10pct']]
                 for k, v in sorted(summary['knowledge'].items()) if isinstance(v, dict)]))
T += ['', '## Qualification criteria (directive §14, each separately)', '']
T.append(md(['criterion', 'met', 'evidence'], [[k, {True: 'MET', False: 'NOT MET', None: 'n/a'}[v['met']], str(v['evidence']).replace('|', '/')] for k, v in crit.items()]))
(RES / 'TABLES.md').write_text('\n'.join(T) + '\n')

summary['criteria'] = crit
summary['integrity'] = dict(checks=len(integrity), failed=[m for ok, m in integrity if not ok])
(RES / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))

lines = []
for p in sorted(HERE.rglob('*')):
    if p.is_file() and p.suffix not in ('.log', '.npz') and p.name not in ('SHA256SUMS', 'report08.txt') and '__pycache__' not in p.parts:
        lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}')
(HERE / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')

print(f'integrity: {len(integrity) - len(summary["integrity"]["failed"])}/{len(integrity)}')
for m in summary['integrity']['failed']:
    print('  FAIL', m)
for k, v in crit.items():
    print(f'{k}: {"MET" if v["met"] else ("NOT MET" if v["met"] is False else "n/a")}')
sys.exit(1 if summary['integrity']['failed'] else 0)
