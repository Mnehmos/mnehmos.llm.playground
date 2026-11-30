import itertools as it, json
# Exact integer arithmetic; exhaustive finite model checks, not neural measurements.
count=0; boundaries=0
for Q in range(1,11):
 for q1 in range(Q+1):
  for q2,V,B in it.product(range(0,13),range(0,11),range(0,11)):
   wait=V if q2<=Q else 0
   take=V if q2<=Q-q1 else (max(0,V-B) if q2<=Q else 0)
   ov=min(V,B) if Q-q1<q2<=Q else 0
   assert wait-take==ov
   count+=1; boundaries+=int(q2 in (Q-q1,Q))
q1,q2,V,B=2,5,10,4
ov=lambda Q: min(V,B) if Q-q1<q2<=Q else 0
assert [ov(Q) for Q in (7,6,5,4,3,2)]==[0,4,4,0,0,0]
Q,q1,q2,V=4,2,5,10
wait=max(0,V-2*max(0,q2-Q)); take=max(0,V-2*max(0,q2-(Q-q1)))
assert wait-take==4
native=0; better_despite_errors=0
for es,en,ell,cs,cn,bs,bn,H in it.product(range(0,11,2),range(0,11,2),range(1,4),range(4),range(4),range(3),range(3),range(1,5)):
 stat=10*bs+H*(10*cs+es*ell); nat=10*bn+H*(10*cn+en*ell)
 rhs=H*((es-en)*ell-10*(cn-cs))>10*(bn-bs)
 assert (nat<stat)==rhs
 native+=1; better_despite_errors+=int(en>es and nat<stat)
shared=0
for b,s,d,H in it.product(range(-5,6),range(6),range(6),range(1,11)):
 assert (b+H*s-H*d>0)==(b+H*s>H*d); shared+=1
results={'capacity_cases':count,'capacity_boundary_cases':boundaries,'capacity_nonmonotone':[ov(Q) for Q in (7,6,5,4,3,2)],'expansion_outside_original_domain_option_cost':wait-take,'native_cases':native,'native_better_despite_higher_error_cases':better_despite_errors,'shared_cases':shared,'counterexamples':{'sharing_H10':'0.10','sharing_H11':'-0.39','ADS_net':-30,'capacity_net':-13}}
print(json.dumps(results,indent=2))
