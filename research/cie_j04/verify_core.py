from fractions import Fraction as F
from itertools import product
from functools import lru_cache

def stage(n,c,p,g,b):
    @lru_cache(None)
    def v(t,k):
        if t==0 or k==0:return F(0)
        return p*(g+v(t-1,k-1))+(1-p)*(-b+v(t-1,k))
    return v(n,c)

def trajectories(n,c,p,g,b):
    value=F(0)
    for bits in product((0,1),repeat=n):
        w=p**sum(bits)*(1-p)**(n-sum(bits)); k=c; u=0
        for x in bits:
            if not k:break
            u+=g if x else -b; k-=x
        value+=w*u
    return value

def two_stage(n1,n2,c,k,p1,p2,g1,g2,b1,b2):
    @lru_cache(None)
    def v(t,left):
        if t==0 or left<=k:return stage(n2,left,p2,g2,b2)
        return p1*(g1+v(t-1,left-1))+(1-p1)*(-b1+v(t-1,left))
    return v(n1,c)

def brute_two(n1,n2,c,k,p1,p2,g1,g2,b1,b2):
    total=F(0)
    for bits in product((0,1),repeat=n1+n2):
        a,b=bits[:n1],bits[n1:]; w=p1**sum(a)*(1-p1)**(n1-sum(a))*p2**sum(b)*(1-p2)**(n2-sum(b)); left=c; u=0
        for seq,pay,loss,floor in ((a,g1,b1,k),(b,g2,b2,0)):
            for x in seq:
                if left<=floor:break
                u+=pay if x else -loss;left-=x
        total+=w*u
    return total

def optimal(n1,n2,c,p1,p2,g1,g2,b1,b2):
    @lru_cache(None)
    def v(t,k):
        if t==n1+n2 or not k:return F(0)
        p,g,b=(p1,g1,b1) if t<n1 else (p2,g2,b2)
        skip=v(t+1,k); take=p*(g+v(t+1,k-1))+(1-p)*(-b+skip)
        return max(skip,take)
    return v(0,c)

checks={'stage_vs_enumeration':0,'reservation_vs_enumeration':0,'deterministic_identity':0,'optimal_dominance':0,'posterior_diagnostic_value':0,'regret_bound':0}
ps=[F(0),F(1,4),F(1,2),F(3,4),F(1)]
for n,c,p,g,b in product(range(5),range(4),ps,[1,3], [0,2]):
    assert stage(n,c,p,g,b)==trajectories(n,c,p,g,b); checks['stage_vs_enumeration']+=1
for n1,n2,c,p1,p2 in product(range(1,4),range(1,4),range(1,4),ps,ps):
    opt=optimal(n1,n2,c,p1,p2,2,12,1,3)
    for k in range(c+1):
        a=two_stage(n1,n2,c,k,p1,p2,2,12,1,3)
        assert a==brute_two(n1,n2,c,k,p1,p2,2,12,1,3);checks['reservation_vs_enumeration']+=1
        assert opt>=a;checks['optimal_dominance']+=1
for c in range(1,9):
    for k,g1,g2,cost in product(range(c+1),range(-2,3),range(3,7),[F(0),F(1,2),F(2)]):
        a=two_stage(c,c,c,k,F(1),F(1),g1,g2,0,0)-cost
        b=two_stage(c,c,c,0,F(1),F(1),g1,g2,0,0)
        assert a-b==k*(g2-g1)-cost;checks['deterministic_identity']+=1
for vals in product(range(-1,3),repeat=4):
    for p in ps:
        q0,q1,q2,q3=vals
        base=max(p*q0+(1-p)*q2,p*q1+(1-p)*q3)
        info=p*max(q0,q1)+(1-p)*max(q2,q3)
        assert info>=base;checks['posterior_diagnostic_value']+=1
for x,y,xh,yh in product(range(-3,4),repeat=4):
    e=max(abs(x-xh),abs(y-yh));chosen=x if xh>=yh else y
    assert max(x,y)-chosen<=2*e;checks['regret_bound']+=1
print(checks, sum(checks.values()))
