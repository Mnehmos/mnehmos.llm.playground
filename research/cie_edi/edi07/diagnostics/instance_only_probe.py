"""DIAGNOSTIC (post hoc): why does `_learn` record `instance_only` at n = 6?

Runs config L, phase A (workload seed 6006) with a copy of edi07.py that additionally
records the abstraction frontier (one added line, no behavioural change):
  S=<scratch dir>; mkdir -p $S
  sed 's/            rec.update(k=k, lhs_nodes/            rec["front"] = list(front); rec.update(k=k, lhs_nodes/' edi07.py > $S/edi07.py
  python3 -I diagnostics/instance_only_probe.py $S <path to research/cie_edi>
Output: diagnostics/instance_only_probe.out.  Finding: every instance_only frontier contains
a constant node (id n+1 = const1), which the abstraction turns into a formal variable.
"""
import sys; sys.dont_write_bytecode = True
S, E = sys.argv[1], sys.argv[2]
sys.path.insert(0, S); sys.path.insert(1, E + '/edi07')
import importlib.util, json
sys.path.insert(2, E + '/edi06s'); sys.path.insert(3, E + '/edi06'); sys.path.insert(4, E + '/edi05')
import edi07 as M
spec = importlib.util.spec_from_file_location('r07', E + '/edi07/run.py'); R = importlib.util.module_from_spec(spec)
sys.argv = ['run.py', 'none']; spec.loader.exec_module(R)
import edi07 as M; assert M.__file__.startswith(S), M.__file__
n = 6; A = R.Q.workload(n, 6006, R.KC)
m = M.EDI07(n=n, cap=8, modules=1, nodes=R.NODES, kc=R.KC, circuits=len(A), pmax=256, policy='selective', learn=True, use_rules=True)
R.phase(m, A)
for r in m.learn_log:
    if r['result'] == 'instance_only':
        print({k: r[k] for k in ('a', 'b', 'c', 'k', 'front', 'depth')}, 'leaves<n', n, 'const ids', n, n + 1)
