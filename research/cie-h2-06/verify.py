from fractions import Fraction as F
from itertools import product
from functools import lru_cache
import json

# Rational arithmetic, independently chosen finite grids. No neural measurements.
n_exec=n_exp=n_four=n_partial=n_meta=0
for U,L,A,c,B in product(range(1,6),range(1,6),range(4),range(1,5),range(1,5)):
 if A>L: continue
 for a,b in product(range(5),repeat=2):
  if a+b>4: continue
  p,z=F(a,4),F(b,4)
  for q in (F(0),F(1,2),F(1)):
   ex=p*U-c-(1-p)*L; ab=-A; ep=z*q*U-B-(1-z*q)*A
   assert (ex>ab)==(p*(U+L)>c+L-A); n_exec+=1
   assert (ep>ab)==(z*q*(U+A)>B); n_exp+=1
   # Perfect revelation of the candidate's correctness, expansion available in absence state only.
   post=p*max(U-c,ab)+(1-p-z)*ab+z*max(ab,q*U-B-(1-q)*A)
   # This posterior model has three mutually exclusive states, other states no executable candidate.
   assert post>=max(ex,ab,ep)
   for obs in (F(1,2),F(2),F(5)):
    base=max(ex,ab,ep)
    assert (post-obs>base)==(post-base>obs); n_four+=1
# Non-myopic XOR; each individual clue is uninformative about the answer.
worlds=tuple(product((0,1),repeat=2))
def terminal(ws):
 p=F(max(sum((a^b)==v for a,b in ws) for v in (0,1)),len(ws))
 return max(F(-1),30*p-21)
@lru_cache(None)
def opt(ws,qs):
 vals=[terminal(ws)]
 for k in qs:
  groups=[tuple(w for w in ws if w[k]==v) for v in (0,1)]
  vals.append(-1+sum(F(len(g),len(ws))*opt(g,tuple(j for j in qs if j!=k)) for g in groups if g))
 return max(vals)
myopic=max(terminal(worlds),*( -1+sum(F(1,2)*terminal(tuple(w for w in worlds if w[k]==v)) for v in (0,1)) for k in (0,1)))
assert myopic==-1 and opt(worlds,(0,1))==7
# H29 upper bound fails when information permits switching to a lower cost candidate.
p=F(9,10); U=L=100; A=1; ca=80; cb=1
base=max(p*(U+L)-ca-L,(1-p)*(U+L)-cb-L,-A)
perfect=p*(U-ca)+(1-p)*(U-cb)
old_bound=(1-p)*(U+L)
assert base==0 and perfect==F(279,10) and perfect-25>base and 25>old_bound
# Uniformly feasible argmax must precede choice; no 'best unaffordable => abstain'.
assert max([(-1,'abstain'),(3,'expand')])[1]=='expand'
# Capacity counterexample, including earlier H06 witness.
ov=lambda Q,q1,q2,V,B: min(V,B) if Q-q1<q2<=Q else 0
assert [ov(Q,2,10,100,50) for Q in (12,11,10,9)]==[0,50,50,0]
# Nonuniform continuous density can still be monotone: g(q)=exp(-q), Q>=q1.
# Integral = exp(-Q)*(exp(q1)-1); derivative is strictly negative analytically.
# Retention and meta budget accounting identities.
for q,d,H,r,o in product((F(0),F(1,2),F(1)),range(1,6),range(1,6),range(4),range(4)):
 assert (q*d-H*r-o>0)==(q*d>H*r+o); n_partial+=1
for N,g,B,D in product(range(1,11),range(-3,6),range(1,6),range(-5,11)):
 assert (N*g-B>D-B)==(N*g>D); n_meta+=1
# Original expensive exactness example, with expansion unavailable/unprofitable.
assert F(1,2)*10-1-F(1,2)*20==-6 and 10-1-12==-3
print(json.dumps(dict(exec_checks=n_exec,exp_checks=n_exp,four_way_checks=n_four,partial_checks=n_partial,meta_checks=n_meta,grid_total=n_exec+n_exp+n_four+n_partial+n_meta,xor_myopic=str(myopic),xor_optimal=str(opt(worlds,(0,1))),precision_old_bound=str(old_bound),precision_actual_VOI=str(perfect-base),precision_net_gain=str(perfect-25-base),capacity_witness=[0,50,50,0]),indent=2))
