"""Regression for the constant-RHS admission fix: a rule NAND(...) = 1 (RHS root CREF1) learned with
const_pat must be admitted by a const_pat receiver (full mode) and structurally quarantined by a receiver
that cannot represent constants.  Run from edi08/: python3 -I diagnostics/const_admission_probe.py"""
import sys, runpy; sys.dont_write_bytecode = True
sys.argv = ['run.py', 'none']
R = runpy.run_path('/home/user/wt-edi08/research/cie_edi/edi08/run.py', run_name='x')
make, wl, phase = R['make'], R['wl'], R['phase']
src = make(6, 120, learn=True, use_rules=True, lazy='exact', const_pat=True)
phase(src, wl(6, 6006)[:120])
const_root = int(sum(int(''.join(map(str, src.s['r_rroot'][r])), 2) in (src.CREF0, src.CREF1) for r in range(src.RC) if src.s['r_v'][r]))
print('source rules', int(src.s['r_v'].sum()), 'with constant RHS root', const_root)
for cp in (True, False):
    m = make(6, 8, learn=False, use_rules=True, lazy='exact', const_pat=cp)
    m.admit_rules(src, mode='full')
    print('receiver const_pat', cp, {k: m.counters[k] for k in m.counters if k.startswith('admit')})
