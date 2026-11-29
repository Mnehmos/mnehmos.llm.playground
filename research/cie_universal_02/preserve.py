from pilot import *
import hashlib

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def errors(a,b):
 d=(a-b).detach();return float(d.square().mean().sqrt()),float(d.abs().max())
def consumer(h,u):return torch.stack([h@u,torch.sin(h@u)+h[:,0]*h[:,1]],1)
def feedback(old,new,transform,seed,steps):
 x=torch.rand(16,2,generator=rng(seed))*2-1;y=x.clone();maxerr=0.;ok=torch.ones(16,dtype=torch.bool)
 with torch.no_grad():
  for t in range(steps):
   j=t%3;a=old(x)[:,j];b=transform(new,y)[:,j];err=(a-b).abs();maxerr=max(maxerr,float(err.max()));ok&=err<=.02;x=torch.stack([x[:,1],torch.tanh(a)],1);y=torch.stack([y[:,1],torch.tanh(b)],1)
 return int(ok.sum()),maxerr

def main():
 rows=[];locks={}
 for a,typ,seed in parents():
  old,_,data,_=world(seed,a,typ);p=STATE/f'{a}_{typ}_{seed}_fixed_2.pt';locks[p.name]=sha(p);old.load_state_dict(torch.load(p,weights_only=False)['model']);tr,cal,held,_=data;g=rng(seed+4044);u=torch.randn(N,generator=g);wide=torch.rand(128,2,generator=g)*4-2
  with torch.no_grad():
   for change in ['permutation','noise01','noise1','noise5','collapse']:
    n=old.clone();perm=torch.randperm(N,generator=g);sgn=(torch.randint(0,2,(N,),generator=g)*2-1).to(torch.float64)
    if change=='permutation':n.w.copy_(old.w[perm]*sgn[:,None]);n.b.copy_(old.b[perm]*sgn)
    elif change=='collapse':n.w[N//2:]=n.w[:N//2];n.b[N//2:]=n.b[:N//2]
    else:
     s={'noise01':.01,'noise1':.1,'noise5':.5}[change];n.w.add_(torch.randn(n.w.shape,generator=g)*s);n.b.add_(torch.randn(n.b.shape,generator=g)*s)
    t=time.process_time();h=n.design(tr[0]);Y=old(tr[0]);H=old.hidden(tr[0]);C=torch.linalg.lstsq(h,Y,driver='gelsd').solution;B=torch.linalg.lstsq(h,H,driver='gelsd').solution;fitcpu=time.process_time()-t
    rank=int(torch.linalg.matrix_rank(h));cond=float(torch.linalg.cond(h));dis=float(torch.linalg.vector_norm(flat(n)-flat(old)))
    for method in ['unchanged','output_refit','state_transport','analytic_symmetry']:
     if method=='analytic_symmetry' and change!='permutation':continue
     q=n.clone()
     if method=='output_refit':q.c.copy_(C.T)
     if method=='analytic_symmetry':q.c[:,:-1].copy_(old.c[:,:-1][:,perm]*sgn)
     def out(m,x):return (torch.cat([m.design(x)@B,torch.ones(len(x),1)],1)@old.c.T if method=='state_transport' else m(x))
     def recover(m,x):
      if method=='state_transport':return m.design(x)@B
      if method=='analytic_symmetry':return (m.hidden(x)*sgn)[:,torch.argsort(perm)]
      return m.hidden(x)
     rec32=feedback(old,q,out,seed+3,32);rec128=feedback(old,q,out,seed+3,128)
     torch.save(dict(model=q.state_dict(),B=B if method=='state_transport' else None,permutation=perm,sign=sgn,source=p.name,source_sha=locks[p.name],change=change,method=method),STATE/f'preserve_{a}_{typ}_{seed}_{change}_{method}.pt')
     for panel,x in [('held',held[0]),('wide',wide)]:
      h0=old.hidden(x);h1=recover(q,x);y0=old(x);y1=out(q,x);yr,ym=errors(y0,y1);hr,hm=errors(h0,h1);cr,cm=errors(consumer(h0,u),consumer(h1,u));rows.append(dict(arch=a,type=typ,seed=seed,change=change,method=method,panel=panel,rank=rank,condition=cond,parameter_displacement=dis,fit_cpu=fitcpu,y_rms=yr,y_max=ym,h_rms=hr,h_max=hm,consumer_rms=cr,consumer_max=cm,exact=int(ym<=1e-8),approx=int(yr<=.02),hidden_exact=int(hm<=1e-8),consumer_exact=int(cm<=1e-8),traces32=rec32[0],max32=rec32[1],traces128=rec128[0],max128=rec128[1]))
 assert all(sha(STATE/k)==v for k,v in locks.items());write_csv(OUT/'preservation.csv',rows);json.dump(locks,open(OUT/'preservation_parent_hashes.json','w'),indent=1)
 # Two indistinguishable incumbent functions, different future-consumer and transition behavior.
 # Old state (x,y) and compressed state x share incumbent output x. Future consumer y distinguishes.
 # F(x,y)=(x+y,y); compression of F cannot be a deterministic function of x alone.
 x=torch.tensor([[.25,0.],[.25,.5]]);json.dump({'old_states':x.tolist(),'compressed':x[:,0].tolist(),'incumbent':x[:,0].tolist(),'future_consumer':x[:,1].tolist(),'next_compressed':x.sum(1).tolist()},open(OUT/'collision_witness.json','w'))
if __name__=='__main__':main()
