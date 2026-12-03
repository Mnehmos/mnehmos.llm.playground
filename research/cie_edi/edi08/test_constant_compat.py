"""Focused regression for constant-aware patterns (no full-machine allocation).

Run: python research/cie_edi/edi08/test_constant_compat.py
Uses actual EDI08 methods and the original Gates substrate.
"""
import itertools
import json
import numpy as np
from edi08 import EDI08, EDI07, U8, bits
from gates import Gates

def fixture(mode):
    m = EDI08.__new__(EDI08)
    m.KV, m.EP, m.PRB, m.KB = 6, 12, 5, 3
    m.CREF0, m.CREF1, m.const_pat = 18, 19, mode
    m.g = Gates()
    m.prkeys2 = np.array([bits(i, 5) for i in range(32)], U8)
    m.counters = {'host_ops': 0, 'learn_lanes': 0}
    return m

def encode(m, k, lhs, lr, rhs, rr):
    K, L, Lv, lr, R, Rv, rr = m._encode(k, lhs, lr, rhs, rr)
    return dict(r_k=K, r_lhs=L, r_lv=Lv, r_lroot=lr,
                r_rhs=R, r_rv=Rv, r_rroot=rr)

def independent(m, k, lhs, lr, rhs, rr):
    constants = {18, 19} if m.const_pat else set()
    def valid(nodes, root, left):
        avail = set(range(k)) | constants
        for i, (x, y) in enumerate(nodes):
            if x not in avail or y not in avail:
                return False
            avail.add(m.KV + i)
        return root in (set(range(m.KV, m.KV+len(nodes))) if left else avail)
    return valid(lhs, lr, True) and valid(rhs, rr, False)

def semantic(k, lhs, lr, rhs, rr):
    for assignment in itertools.product([0, 1], repeat=k):
        def ev(nodes, root):
            v = dict(enumerate(assignment)) | {18: 0, 19: 1}
            for i, (a,b) in enumerate(nodes):
                v[6+i] = 1-(v[a]&v[b])
            return v[root]
        if ev(lhs,lr) != ev(rhs,rr):
            return False
    return True

def main():
    cases = [
        ('var',1,[(0,0),(6,6)],7,[]),
        ('const0',1,[(0,18)],6,[]),
        ('const1',0,[(19,19)],6,[]),
        ('forward',1,[(7,0)],6,[]),
        ('bad_lroot',1,[(0,0)],18,[]),
        ('node',1,[(0,0)],6,[(0,0)])]
    rows = []
    for mode in (False, True):
        m = fixture(mode)
        for name,k,lhs,lr,rhs in cases:
            for rr in (0,6,18,19,31):
                expected = independent(m,k,lhs,lr,rhs,rr)
                actual = m._struct_ok(encode(m,k,lhs,lr,rhs,rr))
                assert actual == expected, (mode,name,rr,actual,expected)
                rows.append(dict(mode=mode,name=name,root=rr,expected=expected,actual=actual))
    m = fixture(True)
    witnesses = []
    for name,k,lhs,lr,rr in [
        ('nand_x_zero',1,[(0,18)],6,19),
        ('nand_one_one',0,[(19,19)],6,18),
        ('false_identity',1,[(0,18)],6,18)]:
        rec = encode(m,k,lhs,lr,[],rr)
        assert m._struct_ok(rec) == 1
        verdict = m._formal_equal(k,lhs,lr,[],rr)
        assert verdict == semantic(k,lhs,lr,[],rr)
        assert m._desc_of(lhs,lhs[0][1]) == 0
        try:
            EDI07._desc_of(m,lhs,lhs[0][1])
        except IndexError:
            pass
        else:
            raise AssertionError('expected inherited descriptor failure')
        witnesses.append(dict(name=name,certificate=verdict))
    # Ordinary descriptor policy unchanged.
    assert m._desc_of([(0,0)],0) == 0
    assert m._desc_of([(0,0)],6) == 2
    assert m._desc_of([(0,1)],6) == 1
    print(json.dumps(dict(cases=len(rows),mismatches=0,witnesses=witnesses,rows=rows),indent=2))

if __name__ == '__main__':
    main()
