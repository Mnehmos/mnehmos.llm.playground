"""Aggregate EDI05 results into results/summary.json and write SHA256SUMS.
Usage: python3 -I report.py   (after all `run.py` experiments have finished)."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
j = lambda n: json.loads((R / f'{n}.json').read_text())
g, e2, e3, mn, ov, cp, ct = (j(x) for x in ['gates', 'edi02', 'edi03', 'main', 'overflow', 'capacity', 'controls'])
orig = json.loads((R / 'original_replay.json').read_text())
c = mn['construction']; fam = mn['modules']['by_family']
checks = {
    'original_checkpoints_replay_byte_identical': orig['all_ok'],
    'gate_library_identical_to_original': g['all_equal'],
    'edi02_stream_zero_mismatches': e2['mismatches'] == 0 and all(r['matches_recorded'] for r in e2['rows']),
    'edi03_tables_reproduced': all(r['equals_edi03_recorded_table'] and not r['violations'] for r in e3['rows']),
    'edi01_n2_layers_reproduced': e3['rows'][1]['edi01_n2_reproduced'],
    'n3_store_equals_independent_closure': c['equals_independent_closure'] and not c['violations'],
    'edi01_edi02_n3_layers_reproduced': c['edi01_edi02_reproduced'],
    'all_modules_match_reference_policy': all(f.get('matches_reference', 0) == f['modules'] - f['faults'] for f in fam.values()),
    'all_functions_preserved': all(f.get('function_preserved', 0) == f['modules'] - f['faults'] for f in fam.values()),
    'faults_exactly_invalid_and_untouched': all(f['fault_correct'] == f['modules'] and f.get('faults_untouched', 0) == f['faults'] for f in fam.values()),
    'store_lookup_correct': all(f.get('opt_correct', 0) == f['modules'] - f['faults'] for f in fam.values()),
    'never_costlier_than_edi04_policy': all(f.get('edi05_costlier_than_edi04_policy', 0) == 0 for f in fam.values()),
    'persistence_identical_and_continues': mn['persistence']['identical'] and mn['persistence']['post_restore_correct'] == mn['persistence']['post_restore_modules']
        and mn['persistence']['store_unchanged'] and mn['persistence']['earlier_modules_unchanged'],
    'overflow_blocked_runs_exact_truncated': all(r['equals_truncated_optimum'] and r['invariant_violations'] == 0 for r in ov['rows'] if not r['wrap_overflow_control']),
    'overflow_wrap_controls_corrupt': all(r['wrong_costs'] > 0 for r in ov['rows'] if r['wrap_overflow_control']),
    'observation_noninterference': ct['observation_noninterference']['identical_traces'],
    'environment_causal': ct['environment_is_causal']['traces_differ'],
    'host_decision_detected_in_positive_control': ct['host_decision_positive_control']['traces_differ'],
    'checkpoint_restore_trace_identical': ct['checkpoint_restore']['continued_trace_identical'],
}
summary = dict(checks=checks, all_checks_pass=all(checks.values()),
               main_resources=mn['resources'], construction=dict((k, c[k]) for k in ['functions', 'rounds', 'ticks', 'max_cost', 'cost_histogram']),
               module_families=fam, capacity=cp['rows'],
               overflow=[{k: r[k] for k in ['n', 'cost_bits', 'wrap_overflow_control', 'functions', 'wrong_costs', 'invariant_violations']} for r in ov['rows']])
(R / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
files = sorted(p for p in HERE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts
               and p.suffix not in {'.log'})
(HERE / 'SHA256SUMS').write_text(''.join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}\n" for p in files))
print(json.dumps(checks, indent=1)); print('ALL PASS' if summary['all_checks_pass'] else 'SOME CHECKS FAIL')
