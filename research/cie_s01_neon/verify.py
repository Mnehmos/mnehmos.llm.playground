import itertools as it, json, math
import numpy as np
from scipy.stats import nct, t

# Every nontrivial affine halfspace on evenly spaced circle points selects a cyclic interval.
n=400
labels=np.array([1 if (i//(n//4))%2==0 else -1 for i in range(n)])
prefix=np.r_[0,np.cumsum(np.tile(labels,2))]
best=max(int(prefix[i+l]-prefix[i]) for i in range(n) for l in range(n+1))
assert (n//2-best)/n == .25

checks=0
for a,b,c in it.product(range(11), repeat=3):
    for e1,e2 in it.product(range(11), repeat=2):
        if b<=a+e1 and c<=b+e2:
            assert c<=min(10,a+e1+e2); checks+=1
for a,e1,e2 in it.product(range(11),repeat=3):
    b=min(10,a+e1); c=min(10,b+e2)
    assert c==min(10,a+e1+e2)

resource_checks=0
pairs=list(it.product(range(5),repeat=2))
for a,b,B in it.product(pairs,repeat=3):
    if all(x<=y for x,y in zip(b,B)):
        comp=lambda x,y:(x[0]+y[0],max(x[1],y[1]))
        assert all(x<=y for x,y in zip(comp(a,b),comp(a,B)));resource_checks+=1

fiber_checks=0
for vals in it.product(range(-3,4),repeat=4):
    center=(min(vals)+max(vals))/2
    assert max(abs(v-center) for v in vals)==(max(vals)-min(vals))/2
    fiber_checks+=1

rng=np.random.default_rng(401); rank_checks=0
for _ in range(100):
    Y=rng.normal(size=(12,5)); Y-=Y.mean(axis=0)
    _,s,Vt=np.linalg.svd(Y,full_matrices=False)
    for r in range(6):
        approx=Y@Vt[:r].T@Vt[:r]
        assert np.isclose(np.linalg.norm(Y-approx)**2,np.sum(s[r:]**2));rank_checks+=1

fork=[[sum((x^enc^op)==x for x in (0,1))/2 for enc in (0,1)] for op in (0,1)]
assert fork==[[1.,0.],[0.,1.]]

def power(n,d,alpha=.01):
    return float(nct.sf(t.ppf(1-alpha,n-1),n-1,d*math.sqrt(n)))
minimum={str(d):next(n for n in range(2,1000) if power(n,d)>=.8) for d in (.3,.5,.8,1.)}
result={'circle_intervals':n*(n+1),'circle_min_error':.25,'anchored_preservation_checks':checks,'tight_witnesses':11**3,'resource_composition_checks':resource_checks,'fiber_checks':fiber_checks,'affine_rank_checks':rank_checks,'fork_matrix':fork,'paired_t_power_n10':{str(d):power(10,d) for d in (.3,.5,.8,1.)},'minimum_n_80pct':minimum,'scope':'finite checks and model-based power calculation; no neural training or RSI qualification'}
print(json.dumps(result,indent=2))
