"""Standalone C35 semantic replay. Python standard library only."""
from itertools import product, combinations
from collections import Counter, defaultdict
from functools import lru_cache
import random

@lru_cache(None)
def trees(n):
    if not n: return (0,1,2)
    return tuple((g,a,b) for g in range(3) for i in range(n) for a in trees(i) for b in trees(n-1-i))

def env(q,kind):
    r=random.Random(3500+q*10+kind)
    ops=[tuple((a+b)%q for a in range(q) for b in range(q)),tuple(a*b%q for a in range(q) for b in range(q)),tuple(r.randrange(q) for _ in range(q*q))]
    if kind==1:r.shuffle(ops)
    if kind==2:ops=[tuple(r.randrange(q) for _ in range(q*q)) for _ in range(3)]
    return ops

def evaluate(t,x,ops,q):
    if isinstance(t,int):return x[t]
    return ops[t[0]][evaluate(t[1],x,ops,q)*q+evaluate(t[2],x,ops,q)]

@lru_cache(None)
def key(t):
    if isinstance(t,int):return (0,(t,))
    a,b=key(t[1]),key(t[2])
    return (1+a[0]+b[0],(10+t[0],)+a[1]+b[1])

def counts(t):
    return Counter([t]) if isinstance(t,int) else counts(t[1])+counts(t[2])

def canon(a,b):
    m={}
    def f(t):return m.setdefault(t,len(m)) if isinstance(t,int) else (t[0],f(t[1]),f(t[2]))
    return f(a),f(b)

def match(p,t,m):
    if isinstance(p,int):return m.setdefault(p,t)==t
    return not isinstance(t,int) and p[0]==t[0] and match(p[1],t[1],m) and match(p[2],t[2],m)

def subst(t,m):return m[t] if isinstance(t,int) else (t[0],subst(t[1],m),subst(t[2],m))

def discover(q,ops):
    xs=list(product(range(q),repeat=3));groups=defaultdict(list)
    for n in range(3):
        for t in trees(n):groups[tuple(evaluate(t,x,ops,q) for x in xs)].append(t)
    strict=set();equal=set()
    for group in groups.values():
        for a,b in combinations(group,2):
            if key(a)[0]>key(b)[0] and not counts(b)-counts(a):strict.add(canon(a,b))
            elif key(b)[0]>key(a)[0] and not counts(a)-counts(b):strict.add(canon(b,a))
            elif key(a)[0]==key(b)[0] and counts(a)==counts(b):equal.add(min(canon(a,b),canon(b,a),key=repr))
    strict=sorted(strict,key=repr);equal=sorted(equal,key=lambda z:(key(z[0])[0],repr(z)))[:64]
    for a,b in strict+equal:assert all(evaluate(a,x,ops,q)==evaluate(b,x,ops,q) for x in xs)
    ps=list(dict.fromkeys(a for a,b in strict))
    return [p for p in ps if not any(z!=p and match(z,p,{}) for z in ps)],equal

def solve(q,ops,nv,strict=(),equal=(),dp=False,unsafe=False):
    xs=list(product(range(q),repeat=nv));vals={i:tuple(x[i] for x in xs) for i in range(nv)}
    levels=[list(vals)];costs={v:0 for v in vals.values()};checks=0;si=defaultdict(list);ei=defaultdict(list)
    for p in strict:si[p[0]].append(p)
    for a,b in equal:ei[a[0]].append((a,b));ei[b[0]].append((b,a))
    for n in range(1,4):
        level=[]
        for g,op in enumerate(ops):
            for i in range(n):
                for a in levels[i]:
                    for b in levels[n-1-i]:
                        t=(g,a,b)
                        if any(match(p,t,{}) for p in si[g]):continue
                        hit=False
                        for p,rhs in ei[g]:
                            m={}
                            if match(p,t,m) and (unsafe or key(subst(rhs,m))<key(t)):hit=True;break
                        if hit:continue
                        checks+=1;v=tuple(op[u*q+w] for u,w in zip(vals[a],vals[b]))
                        if dp and v in costs:continue
                        vals[t]=v;level.append(t);costs.setdefault(v,n)
        levels.append(level)
    return costs,checks

if __name__=='__main__':
    totals=Counter()
    for q in (2,3,4,7):
        for kind in range(3):
            ops=env(q,kind);strict,equal=discover(q,ops)
            for nv in ([3,4] if q in (2,3) else [3]):
                base,b=solve(q,ops,nv);s,sc=solve(q,ops,nv,strict);c,cc=solve(q,ops,nv,strict,equal);d,dc=solve(q,ops,nv,dp=True)
                assert base==s==c==d
                totals.update(dict(base=b,strict=sc,combined=cc,dp=dc,semantics=len(base),exams=1))
                if nv==3:
                    bad,_=solve(q,ops,nv,strict,equal,unsafe=True)
                    totals.update(dict(lost=len(base.keys()-bad.keys()),increased=sum(bad[v]>base[v] for v in base.keys()&bad.keys())))
    print(dict(totals))
    assert dict(totals)==dict(base=351936,strict=245838,combined=116161,dp=138246,semantics=92193,exams=18,lost=17449,increased=64)
