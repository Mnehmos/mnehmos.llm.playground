import run as r, torch, torch.nn as nn, torch.nn.functional as F, time, json, sys, random, hashlib, math
P=r.P; arms=['pointer','dense','plain']
class Aug(nn.Module):
 def __init__(self,base,arm):
  super().__init__();self.base=base;self.arm=arm
  if arm!='plain':
   self.a=nn.Linear(72,32,bias=False);self.b=nn.Linear(72,32,bias=False) if arm=='pointer' else nn.Linear(32,72,bias=False);self.g=nn.Parameter(torch.zeros(()));nn.init.normal_(self.a.weight,std=.02);nn.init.normal_(self.b.weight,std=.02)
 def forward(self,x):
  log,h,atts=self.base(x)
  if self.arm=='plain':return log,h,atts
  if self.arm=='dense':return log+self.g*(self.b(F.gelu(self.a(h)))@self.base.emb.weight.T),h,atts
  q,k=self.a(h),self.b(h);s=(q@k.transpose(-1,-2))/math.sqrt(32);t=x.shape[1];s=s.masked_fill(torch.ones(t,t,dtype=torch.bool).triu(1),float('-inf'));p=s.softmax(-1);pv=torch.zeros(*x.shape,len(r.vocab));pv.scatter_add_(2,x[:,None,:].expand(-1,t,-1),p);return log+self.g*torch.log1p(len(r.vocab)*pv),h,atts+[p[:,None]]
def initial(arm):
 base,o,rng=r.load('margin',75);m=Aug(base,arm)
 if arm!='plain':o.add_param_group({'params':[p for n,p in m.named_parameters() if not n.startswith('base.')]})
 return m,o,rng
def load(arm,step):
 ck=torch.load(P/f'{arm}-{step:03}.pt',weights_only=False);m,o,rng=initial(arm);m.load_state_dict(ck['model']);o.load_state_dict(ck['optim']);rng.setstate(ck['rng']);torch.set_rng_state(ck['torch_rng']);assert r.digest(m,o,rng,step)==ck['digest'];return m,o,rng
def update(m,o,rng):
 rows=r.train_rows(rng);z,y,pos,foil=r.batch(rows);log,_,_=m(z);ce=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=0);ix=torch.arange(r.B);mask=foil>=0;first=log[ix,pos];loss=ce+.5*F.cross_entropy(first[mask],y[ix,pos][mask]);o.zero_grad();loss.backward();grads={n:float(p.grad.norm()) for n,p in m.named_parameters()};o.step();return int((y!=0).sum()),float(ce.detach()),grads,repr(rows)
def main():
 mode=sys.argv[1];st=time.perf_counter()
 if mode=='init':
  out={};z,_,_,_=r.batch(r.panels()['joint'][:8]);ref=r.load('margin',75)[0](z)[0].detach();
  for arm in arms:
   m,o,rng=initial(arm);l=m(z)[0].detach();assert torch.equal(l,ref);alter=z.clone();alter[:,-2:]=7;diff=float((m(alter)[0][:,:-2]-l[:,:-2]).abs().max().detach());assert diff==0;d=r.save(m,o,rng,75,arm);t1,o1,rng1=load(arm,75);t2,o2,rng2=load(arm,75);u1=update(t1,o1,rng1);u2=update(t2,o2,rng2);a=r.digest(t1,o1,rng1,76);b=r.digest(t2,o2,rng2,76);assert a==b;out[arm]={'params':sum(p.numel() for p in m.parameters()),'exact_initial_logits':True,'causal_future_diff':diff,'first_update_replay':a==b,'first_update_gradients':u1[2],'digest':d}
  out['seconds']=time.perf_counter()-st;(P/'pointer-init.json').write_text(json.dumps(out,indent=2));print(json.dumps(out));return
 old=int(mode);new=old+25;res={}
 for arm in arms:
  m,o,rng=load(arm,old);before=torch.cat([p.detach().flatten() for p in m.parameters()]);ts=time.perf_counter();tokens=0;losses=[];hash0=hashlib.sha256()
  for i in range(25):
   t,l,grads,rows=update(m,o,rng);tokens+=t;losses.append(l);hash0.update(rows.encode())
  train_s=time.perf_counter()-ts;d=r.save(m,o,rng,new,arm);m2,o2,rng2=load(arm,new);assert r.digest(m2,o2,rng2,new)==d;after=torch.cat([p.detach().flatten() for p in m.parameters()]);a=time.perf_counter();ev=r.evaluate(m);audit_s=time.perf_counter()-a
  res[arm]={'tokens':tokens,'batch_sha':hash0.hexdigest(),'train_seconds':train_s,'audit_seconds':audit_s,'base_loss_first':losses[0],'base_loss_last':losses[-1],'displacement':float((after-before).norm()),'gradient_norms':grads,'moment_norm':float(torch.cat([x['exp_avg'].flatten() for x in o.state.values()]).norm()),'second_moment_norm':float(torch.cat([x['exp_avg_sq'].flatten() for x in o.state.values()]).norm()),'gate':float(m.g.detach()) if arm!='plain' else None,'checkpoint_digest':d,'checkpoint_bytes':(P/f'{arm}-{new:03}.pt').stat().st_size,'panels':ev}
 (P/f'pointer-audit-{new:03}.json').write_text(json.dumps(res,indent=2));print(json.dumps(res))
if __name__=='__main__':main()
