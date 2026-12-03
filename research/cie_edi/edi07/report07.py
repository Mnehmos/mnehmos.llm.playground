"""Aggregate EDI07 results into results/summary.json and write SHA256SUMS.
Usage: python3 -I report07.py   (after `run.py regress`, `learn 6|8|10`, `transfer`, `controls`).

Every check reads recorded JSON.  The audits inside it were computed by the independent
reference (edi06s/reference06s.py truth tables) and the rule checks by `run.rule_tt`
(independent truth-table evaluation of the exported rule), not by the machine."""
import hashlib, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE / 'results'
j = lambda n: json.loads((R / f'{n}.json').read_text())
NS = (6, 8, 10)
SOUND = ('S2', 'L', 'L_noindex', 'L_sgate')
LEARN = ('L', 'L_noindex', 'L_sgate')

rg, tr, ct = j('regress'), j('transfer'), j('controls')
lr = {n: {r['config']: r for r in j(f'learn_n{n}')['rows']} for n in NS}


def aud_ok(a):
    c = a['check_audit']
    return (a['pair_errors'] == 0 and a['unsound_pairs'] == 0 and a['member_function_equals_class'] == a['nodes']
            and not a['structural_violations'] and a['rep_signatures_correct'] == a['representatives']
            and a['support_register_correct'] == a['nodes'] and a['active_points_distinct']
            and a['output_class_function_correct'] == a['circuits']
            and c['verdict_correct'] == c['checks'] and c['support_correct'] == c['checks']
            and a['duplicate_function_representatives'] == 0)


ph = lambda r: (r['phaseA']['audit'], r['phaseB']['audit'])
checks = {
    'edi06_regress_and_controls_identical_decisions': all(v['identical_decisions'] for v in rg['edi06_through_edi07'].values()),
    'lemma_memory_off_reproduces_edi06s': all(v['identical_outcome_trace'] and v['edi06s_fields_bitwise_equal']
                                              for v in rg['edi06s_reproduced'].values()),
    'sound_configs_audits_pass': all(aud_ok(a) for n in NS for k in SOUND for a in ph(lr[n][k])),
    'learned_rules_all_formally_valid': all(lr[n][k]['rules_formally_valid'] == lr[n][k]['rules'] for n in NS for k in LEARN),
    'persistence_and_settings_restored': all(r['persistence_identical'] and all(r['settings_restored'].values())
                                             for n in NS for r in lr[n].values()),
    'index_changes_cost_not_decisions': all(lr[n]['L']['phaseB']['counters'].get('checks') == lr[n]['L_noindex']['phaseB']['counters'].get('checks')
                                            and lr[n]['L']['phaseB']['activations'] < lr[n]['L_noindex']['phaseB']['activations'] for n in NS),
    'gen_cut_negative_control_detected': all(any(a['unsound_pairs'] > 0 for a in ph(lr[n]['X_gen_cut']))
                                             and lr[n]['X_gen_cut']['rules_formally_valid'] < lr[n]['X_gen_cut']['rules'] for n in NS),
    'transfer_sound': all(r['phase']['audit']['pair_errors'] == 0 and r['phase']['audit']['unsound_pairs'] == 0 for r in tr['rows']),
    'migrated_rules_used': all(r['migrated_rules_used'] > 0 for r in tr['rows'] if r['migrated']),
    'corrupted_lemma_intact_baseline_sound': ct['intact']['audit']['pair_errors'] == 0 and ct['intact']['rules_formally_valid'] == ct['intact']['rules'],
    'corrupted_lemma_detected_by_rule_check': ct['corrupted']['rules_formally_valid'] < ct['corrupted']['rules'],
}
# Recorded, not pass/fail: does the corrupted rule produce unsound merges on the fresh workload?
corrupt_unsound = ct['corrupted']['audit']['unsound_pairs']


def row(r):
    out = {}
    for p in ('phaseA', 'phaseB'):
        x = r[p]; c = x['counters']; rgn = x['regions']
        out[p] = dict(activations=x['activations'], checks=c.get('checks', 0), pair_errors=x['audit']['pair_errors'],
                      unsound_pairs=x['audit']['unsound_pairs'], lane_evaluations=x['lane_evaluations'],
                      rule_attempts=c.get('rule_attempts', 0), rule_merges=c.get('rule_learned_hits', 0),
                      refine=rgn.get('refine', 0), check=sum(v for k, v in rgn.items() if k.startswith('check')),
                      lemma_overhead=sum(v for k, v in rgn.items() if k.startswith(('rule_', 'learn'))))
    return dict(out, rules=r['rules'], rules_formally_valid=r['rules_formally_valid'], learn_results=r['learn_results'],
                lemma_bits=r['lemma_bits'], seconds=r['seconds'])


learn = {n: {k: row(r) for k, r in lr[n].items()} for n in NS}
effect = {n: {p: dict(check_reduction=round(1 - learn[n]['L'][p]['checks'] / learn[n]['S2'][p]['checks'], 3),
                      activation_change=round(learn[n]['L'][p]['activations'] / learn[n]['S2'][p]['activations'] - 1, 3),
                      refine_share_S2=round(learn[n]['S2'][p]['refine'] / learn[n]['S2'][p]['activations'], 3),
                      check_share_S2=round(learn[n]['S2'][p]['check'] / learn[n]['S2'][p]['activations'], 3))
              for p in ('phaseA', 'phaseB')} for n in NS}
summary = dict(checks=checks, all_checks_pass=all(checks.values()), corrupted_rule_unsound_pairs=corrupt_unsound,
               learn=learn, lemma_effect_L_vs_S2=effect,
               transfer=[dict(config=r['config'], n=r['n'], activations=r['phase']['activations'],
                              checks=r['phase']['counters'].get('checks', 0), pair_errors=r['phase']['audit']['pair_errors'],
                              migrated_rules_used=r['migrated_rules_used']) for r in tr['rows']],
               controls={k: dict(audit={x: ct[k]['audit'][x] for x in ('pair_errors', 'unsound_pairs')},
                                 rules=ct[k]['rules'], rules_formally_valid=ct[k]['rules_formally_valid'],
                                 corrupted_rule=ct[k]['corrupted_rule']) for k in ('intact', 'corrupted')})
(R / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
files = sorted(p for p in HERE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts
               and p.suffix not in {'.log', '.npz'})
(HERE / 'SHA256SUMS').write_text(''.join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}\n" for p in files))
print(json.dumps(dict(checks=checks, lemma_effect_L_vs_S2=effect, corrupted_rule_unsound_pairs=corrupt_unsound), indent=1))
print('ALL PASS' if summary['all_checks_pass'] else 'SOME CHECKS FAIL')
