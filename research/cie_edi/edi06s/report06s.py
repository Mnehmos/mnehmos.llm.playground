"""Aggregate EDI06S results into results/summary.json and write SHA256SUMS.
Usage: python3 -I report06s.py   (after every `run.py` experiment has finished).

Every check below reads the recorded JSON; the audits inside those JSON files were computed
by an independent reference (reference06s.py truth tables), not by the machine."""
import hashlib, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE / 'results'
j = lambda n: json.loads((R / f'{n}.json').read_text())
NS = (4, 6, 8, 10)
SOUND = ('S0_full', 'S1_proof', 'S2_selective', 'S2_retain', 'S2_p32', 'S2_norules')
COMPLETE = ('S0_full', 'S2_selective', 'S2_retain', 'S2_p32', 'S2_norules')

rg, mn, ct, ps = j('regress'), j('main06'), j('controls'), j('persist')
geo = {n: {r['config']: r for r in j(f'geometry_n{n}')['rows']} for n in NS}


def aud_ok(a, retain=False):
    c = a['check_audit']
    return (a['member_function_equals_class'] == a['nodes'] and not a['structural_violations']
            and a['rep_signatures_correct'] == a['representatives'] and a['tree_register_correct'] == a['nodes']
            and a['support_register_correct'] == a['nodes'] and a['best_member_minimal_cone'] == a['classes']
            and a['active_points_distinct'] and a['output_class_function_correct'] == a['circuits']
            and c['verdict_correct'] == c['checks'] and c['support_correct'] == c['checks'])


def phases(r):
    return [r['phaseA']['audit'], r['replay']['audit']]


checks = {
    'edi06_regress_identical_decisions': all(v['identical_decisions'] for v in rg['rows'].values()),
    'edi06_main_identical_and_fields_bitwise_equal': mn['identical_decisions'] and mn['all_edi06_fields_equal'],
    'no_capacity_errors': all('error' not in r for n in NS for r in geo[n].values()),
    'sound_configs_zero_unsound_pairs': all(a['unsound_pairs'] == 0 for n in NS for k in SOUND for a in phases(geo[n][k])),
    'complete_configs_zero_pair_errors': all(a['pair_errors'] == 0 for n in NS for k in COMPLETE for a in phases(geo[n][k])),
    'complete_configs_audits_pass': all(aud_ok(a) for n in NS for k in COMPLETE for a in phases(geo[n][k])),
    'complete_configs_no_duplicate_representatives': all(a['duplicate_function_representatives'] == 0
                                                         for n in NS for k in COMPLETE for a in phases(geo[n][k])),
    'proof_only_sound_but_incomplete': all(geo[n]['S1_proof']['phaseA']['audit']['pair_errors'] > 0
                                           and geo[n]['S1_proof']['phaseA']['audit']['unsound_pairs'] == 0 for n in NS),
    'sig_trust_negative_control_detected': all(geo[n]['X_sig_trust']['phaseA']['audit']['unsound_pairs'] > 0 for n in NS),
    'persistence_identical': all(r['persistence']['identical'] for n in NS for r in geo[n].values()),
    'active_points_distinct_everywhere': all(a['active_points_distinct'] for n in NS for r in geo[n].values() for a in phases(r)),
    'observation_noninterference': ct['observation_noninterference']['identical_traces'],
    'environment_causal': ct['environment_is_causal']['traces_differ'],
    'checkpoint_restore_trace_identical': ct['checkpoint_restore']['continued_trace_identical'],
    'sig_trust_near_collisions_unsound_selective_sound': ct['sig_trust_near_collisions']['sig_trust_unsound'] > 0
        and ct['sig_trust_near_collisions']['selective_unsound'] == 0,
    'support_cut_control_corrupts_verdict': ct['support_cut']['cut']['verdict_equal'] == 1 and ct['support_cut']['cut']['truth_equal'] == 0
        and ct['support_cut']['intact']['verdict_equal'] == 0,
    'persisted_states_reproduce_geometry_audit': all(v['audit_equals_geometry_phaseA'] for v in ps.values()),
}
# counterexample separation: every refuted check's counterexample separates (equal checks have none)
sep = []
for n in NS:
    for k in COMPLETE:
        for r, ph in ((geo[n][k], 'phaseA'), (geo[n][k], 'replay')):
            c = r[ph]['counters']
            sep.append(r[ph]['audit']['check_audit']['cex_separates'] == c.get('check_refuted', 0))
checks['refuted_checks_counterexamples_separate'] = all(sep)


def row(r):
    a, c = r['phaseA']['audit'], r['phaseA']['counters']
    lanes = sum(c.get(k, 0) for k in ('eval_lanes_sig', 'eval_lanes_refine', 'eval_lanes_check'))
    return dict(activations=r['phaseA']['activations'], pair_errors=a['pair_errors'], unsound_pairs=a['unsound_pairs'],
                checks=c.get('checks', 0), check_equal=c.get('check_equal', 0), check_refuted=c.get('check_refuted', 0),
                points_added=c.get('points_added', 0), complete_obs_merges=c.get('merge_complete_obs', 0),
                active_points=a['active_points'], lane_evaluations=lanes, compare_lanes=c.get('compare_lanes', 0),
                nodes=a['nodes'], classes_assigned=a['classes_assigned'], true_classes=a['true_classes'],
                classes_with_alternatives=a['classes_with_alternatives'],
                tree_optimal_differs_from_circuit_optimal=a['tree_optimal_differs_from_circuit_optimal'],
                stable_id_member_not_circuit_optimal=a['stable_id_member_not_circuit_optimal'],
                node_bits=r['storage']['node_bits'], point_bits=r['storage']['point_bits'],
                seeded_points=r.get('seeded_points'),
                replay=dict(activations=r['replay']['activations'], checks=r['replay']['counters'].get('checks', 0),
                            pair_errors=r['replay']['audit']['pair_errors'], unsound_pairs=r['replay']['audit']['unsound_pairs']),
                regions=r['phaseA']['regions'], seconds=r['seconds'])


summary = dict(checks=checks, all_checks_pass=all(checks.values()),
               geometry={n: {k: row(r) for k, r in geo[n].items()} for n in NS},
               controls=dict(sig_trust_near_collisions={k: ct['sig_trust_near_collisions'][k] for k in ('sig_trust_unsound', 'selective_unsound')},
                             support_cut=ct['support_cut']))
(R / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
files = sorted(p for p in HERE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts
               and p.suffix not in {'.log'})
(HERE / 'SHA256SUMS').write_text(''.join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}\n" for p in files))
print(json.dumps(checks, indent=1)); print('ALL PASS' if summary['all_checks_pass'] else 'SOME CHECKS FAIL')
