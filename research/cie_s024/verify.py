"""CIE-S02.4 exact finite audits and a fresh AdamW witness (not historical replay)."""
from itertools import product
from fractions import Fraction as F
import json, math, time
from pathlib import Path
import torch

def main():
    t0=time.perf_counter(); n=0; false_necessary=0; false_sufficient=0; equal_cost=0
    for v0,c0,v1,c1 in product(range(1,13),repeat=4):
        n+=1; net=v1-c1>v0-c0; ratio=v1*c0>v0*c1
        false_necessary+=net and not ratio; false_sufficient+=ratio and not net
        if c0==c1:
            assert net==ratio; equal_cost+=1
        assert net==(v1-v0>c1-c0)
    assert (F(1)+F(9))/(F(1)+F(3)) != (F(1,1)+F(9,3))/2
    ns=0; robust=0
    for x in product(range(-3,4),repeat=4):
        for a in product((0,1),repeat=4):
            for h in range(3):
                baseline=sum(x); value=sum(ai*xi for ai,xi in zip(a,x))-h
                avoided=sum(max(-xi,0) for ai,xi in zip(a,x) if not ai)
                missed=sum(max(xi,0) for ai,xi in zip(a,x) if not ai)
                assert value-baseline==avoided-missed-h; ns+=1
        for err in product((-1,0,1),repeat=4):
            m=[xi+ei for xi,ei in zip(x,err)]
            val=sum(xi for xi,mi in zip(x,m) if mi>0)
            oracle=sum(max(xi,0) for xi in x)
            assert oracle-val<=sum(abs(ei) for ei in err);robust+=1
    geom=[]
    for k in [4,8,16,32,64,128,256]:
        length=2*k*math.tan(math.pi/(2*k))
        assert length>=math.pi and length>2
        geom.append({'segments_parameter':k,'length':length})
    risk_checks=0
    for ds in product([F(i,10) for i in range(5)],repeat=4):
        survival=math.prod(1-d for d in ds)
        assert 1-survival<=sum(ds);risk_checks+=1
    torch.set_num_threads(1); torch.manual_seed(23)
    p=torch.nn.Parameter(torch.tensor([1.,-2.],dtype=torch.float64)); opt=torch.optim.AdamW([p],lr=.01,weight_decay=.1)
    p.grad=torch.tensor([1.,1.],dtype=p.dtype);opt.step(); baseline=p.detach().clone()
    p.grad=torch.zeros_like(p);opt.step();delta_zero=float((p.detach()-baseline).abs().max())
    baseline=p.detach().clone();p.grad=None;opt.step();delta_none=float((p.detach()-baseline).abs().max())
    assert delta_zero>0 and delta_none==0
    q=torch.nn.Parameter(torch.tensor([3.],dtype=torch.float64)); opt2=torch.optim.AdamW([q],lr=.01,weight_decay=.1); baseline=p.detach().clone();q.grad=torch.ones_like(q);opt2.step();delta_excluded=float((p.detach()-baseline).abs().max());assert delta_excluded==0
    return {'economic_grid_cases':n,'ratio_not_necessary':false_necessary,'ratio_not_sufficient':false_sufficient,'equal_cost_cases':equal_cost,'selector_identity_cases':ns,'selector_regret_cases':robust,'stochastic_bound_cases':risk_checks,'detour_upper_bounds':geom,'adamw':{'version':torch.__version__,'zero_grad_max_delta':delta_zero,'none_grad_max_delta':delta_none,'excluded_max_delta':delta_excluded},'elapsed_seconds':time.perf_counter()-t0,'scope':'finite mathematical checks and synthetic optimizer witness; no historical model replay or RSI'}
if __name__=='__main__':
    result=main();print(json.dumps(result,indent=2));Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
