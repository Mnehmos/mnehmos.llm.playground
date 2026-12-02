"""Aggregate EDI06 results into results/summary.json and write SHA256SUMS.
Usage: python3 -I report.py   (after all `run.py` experiments have finished)."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
j = lambda n: json.loads((R / f'{n}.json').read_text())
rg, mn, sp, sk, ct, ps = (j(x) for x in ['regress', 'main', 'sparse', 'sketch', 'controls', 'persist'])
c = mn['construction']; fam = mn['modules']['by_family']; valid = lambda f: f['modules'] - f['faults']
lay = [r for r in sp['rows'] if r['layered']]; fc = [r for r in sp['rows'] if not r['layered']]
checks = {
    'edi02_stream_zero_mismatches': rg['edi02_mismatches'] == 0 and all(r['matches_recorded'] for r in rg['edi02_rows']),
    'edi03_tables_reproduced': all(r['equals_edi03_recorded_table'] and not r['audit']['violations'] for r in rg['edi03_rows']),
    'edi01_n2_layers_reproduced': rg['edi03_rows'][1]['edi01_n2_reproduced'],
    'migration_programs_equal_edi05_sources': mn['migration']['programs_equal_to_sources'],
    'n3_store_equals_closure_and_edi05_store': c['equals_independent_closure'] and c['equals_edi05_persisted_store'] and not c['audit']['violations'],
    'dag_registers_correct_and_bounded': c['audit']['dag_register_correct'] == c['audit']['stored'] == c['audit']['dag_le_tree_cost'],
    'all_functions_preserved': all(f.get('function_preserved', 0) == valid(f) for f in fam.values()),
    'all_modules_valid': all(f.get('valid', 0) == valid(f) for f in fam.values()),
    'all_modules_match_reference': all(f.get('matches_reference', 0) == valid(f) for f in fam.values()),
    'reorg_decisions_match_reference': all(f.get('reorg_commit', 0) == f.get('ref_reorg_commit', 0) for f in fam.values()),
    'cur_registers_correct': all(f.get('cur_register_correct', 0) == valid(f) for f in fam.values()),
    'faults_exactly_invalid_and_untouched': all(f['fault_correct'] == f['modules'] and f.get('faults_untouched', 0) == f['faults'] for f in fam.values()),
    'original_programs_recorded': all(f.get('prog0_recorded', 0) == valid(f) for f in fam.values()),
    'persistence_identical_and_continues': mn['persistence']['identical'] and mn['persistence']['store_unchanged']
        and mn['persistence']['earlier_modules_unchanged']
        and all(f.get('function_preserved', 0) == f.get('matches_reference', 0) == valid(f) for f in mn['persistence']['post_restore'].values()),
    'layered_sparse_stores_exact_and_downward_closed': all(r['audit']['inexact'] == 0 and r['audit']['downward_closed'] and not r['audit']['violations'] for r in lay),
    'first_come_control_inexact': all(r['inexact_vs_true_optimum'] > 0 for r in fc),
    'sketch_decisions_identical_to_full_match': all(r['identical_store_and_trace_ticks'] for r in sk['rows']),
    'observation_noninterference': ct['observation_noninterference']['identical_traces'],
    'environment_causal': ct['environment_is_causal']['traces_differ'],
    'checkpoint_restore_trace_identical': ct['checkpoint_restore']['continued_trace_identical'],
    'certificate_blocks_corrupted_witness': ct['corrupted_witness']['certificate_active']['reorg_committed'] == 0
        and ct['corrupted_witness']['certificate_active']['function_preserved'],
    'certificate_cut_control_corrupts': ct['corrupted_witness']['certificate_cut']['reorg_committed'] == 1
        and not ct['corrupted_witness']['certificate_cut']['function_preserved'],
    'persisted_sparse_stores_restore_identical': all(r['restore_identical'] and r['audit']['inexact'] == 0 for r in ps['rows']),
}
summary = dict(checks=checks, all_checks_pass=all(checks.values()), main_resources=mn['resources'],
               construction={k: c[k] for k in ['ticks', 'functions', 'seconds']}, module_families=fam,
               sparse=[{k: r[k] for k in r if k != 'resources'} for r in sp['rows']], sketch=sk['rows'])
(R / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
files = sorted(p for p in HERE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts
               and p.suffix not in {'.log'})
(HERE / 'SHA256SUMS').write_text(''.join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}\n" for p in files))
print(json.dumps(checks, indent=1)); print('ALL PASS' if summary['all_checks_pass'] else 'SOME CHECKS FAIL')
