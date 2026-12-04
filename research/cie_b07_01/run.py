import torch, random, json, time, hashlib, sys, os, math
from pathlib import Path
from torch import nn
import torch.nn.functional as F
P=Path(__file__).parent; torch.set_num_threads(1)
SEED=20261204; V=80; D=64; B=48; ID0=16
# 0 BOS,1 EOS,2 A,3 B,4 has,5 ask,6 then,7 answer,8 says,9 and
class Block(nn.Module):
 def __init__(self):
  super().__init__(); self.n=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.o=nn.Linear(D,D);self.n2=nn.LayerNorm(D);self.ff=nn.Sequential(nn.Linear(D,192),nn.GELU(),nn.Linear(192,D))
 def forward(self,x):
  b,t,d=x.shape;q,k,v=self.qkv(self.n(x)).reshape(b,t,3,4,16).permute(2,0,3,1,4);a=(q@k.transpose(-2,-1))/4;a=a.masked_fill(torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1),float('-inf')).softmax(-1);x=x+self.o((a@v).transpose(1,2).reshape(b,t,d));return x+self.ff(self.n2(x)),a
class LM(nn.Module):
 def __init__(self):
  super().__init__();self.e=nn.Embedding(V,D);self.p=nn.Embedding(20,D);self.blocks=nn.ModuleList([Block(),Block()]);self.n=nn.LayerNorm(D);self.out=nn.Linear(D,V);self.g=nn.Linear(D,1)
 def forward(self,t,pointer=True,ablate=False):
  x=self.e(t)+self.p(torch.arange(t.size(1)));ats=[]
  for block in self.blocks:x,a=block(x);ats.append(a)
  h=self.n(x);p=self.out(h).softmax(-1);g=self.g(h).sigmoid();a=ats[-1].mean(1)
  if pointer and not ablate:
   c=torch.zeros_like(p).scatter_add(2,t[:,None,:].expand(-1,t.size(1),-1),a);p=p*(1-g)+c*g
  return p.clamp_min(1e-9).log(),h,ats,g

def sample(r,ids,mode='train'):
 a,b=r.sample(ids,2); roles=[2,3]; q=r.choice(roles);s=r.choice(roles); vals={2:a,3:b}; order=roles.copy();
 if mode=='reverse' or (mode=='train' and r.random()<.5):order.reverse()
 if mode=='syntax': prefix=[0,order[0],vals[order[0]],4,order[1],vals[order[1]],4,5,q,6,s,7]
 else:prefix=[0,order[0],4,vals[order[0]],order[1],4,vals[order[1]],5,q,6,s,7]
 return prefix+[vals[q],vals[s],1]
def panel(mode,n=128):
 r=random.Random(SEED+{'seen':1,'unseen':2,'reverse':3,'syntax':4}[mode]);ids=list(range(64,80)) if mode=='unseen' else list(range(16,64)); return torch.tensor([sample(r,ids,mode) for _ in range(n)])
HOLDOUT={tuple(row) for mode in ['seen','reverse'] for row in panel(mode).tolist()}
def trainbatch(r):
 rows=[]
 while len(rows)<B:
  row=sample(r,list(range(16,64)))
  if tuple(row) not in HOLDOUT:rows.append(row)
 return torch.tensor(rows)
def objective(m,x,pointer):
 log,*_=m(x[:,:-1],pointer); return F.nll_loss(log[:,11:].reshape(-1,V),x[:,12:].reshape(-1))
@torch.no_grad()
def eval_model(m,pointer,step):
 start=time.perf_counter();ans={};m.eval()
 for mode in ['seen','unseen','reverse','syntax']:
  x=panel(mode);t=x[:,:12].clone(); gates=[];routes=[]
  for i in range(3):
   lp,h,ats,g=m(t,pointer);gates.append(float(g[:,-1].mean()));pred=lp[:,-1].argmax(-1); target=x[:,12+i];routes.append(float((ats[-1].mean(1)[:,-1]*(t==target[:,None])).sum(-1).mean()));t=torch.cat([t,pred[:,None]],1)
  correct=t[:,12:]==x[:,12:];ans[mode]={'exact':float(correct.all(1).float().mean()),'token':correct.float().mean(0).tolist(),'gate':gates,'attention_target_mass':routes,'examples':[{'prompt':x[j,:12].tolist(),'expected':x[j,12:].tolist(),'generated':t[j,12:].tolist()} for j in range(3)]}
  if mode=='unseen':
   z=x[:,:12];lp,h,ats,g=m(z,pointer);sv=torch.linalg.svdvals(h[:,-1]-h[:,-1].mean(0));w=sv.square()/sv.square().sum();ans['geometry']={'effective_rank':float(torch.exp(-(w*w.clamp_min(1e-12).log()).sum())),'top_singular':sv[:5].tolist(),'head_target_mass':(ats[-1][:,:,-1]*(z==x[:,12,None])[:,None,:]).sum(-1).mean(0).tolist()}
   if pointer:
    y=z.clone();
    for _ in range(3): y=torch.cat([y,m(y,True,True)[0][:,-1].argmax(-1)[:,None]],1)
    ans['unseen_ablation_exact']=float((y[:,12:]==x[:,12:]).all(1).float().mean())
    # Swap the two source identities, keep roles and queries unchanged.
    sw=z.clone();sw[:,3]=z[:,6];sw[:,6]=z[:,3];y=sw
    for _ in range(3):y=torch.cat([y,m(y,True)[0][:,-1].argmax(-1)[:,None]],1)
    target=x[:,12:].clone();target[:,:2]=torch.where(target[:,:2]==z[:,3,None],z[:,6,None],z[:,3,None]);ans['unseen_swap_exact']=float((y[:,12:]==target).all(1).float().mean())
 ans['eval_seconds']=time.perf_counter()-start;return ans

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 old=int(sys.argv[1]);new=int(sys.argv[2]);assert 0<=new-old<=25
 torch.manual_seed(SEED);random.seed(SEED);results={}
 for arm in ['pointer','control']:
  pointer=arm=='pointer'; torch.manual_seed(SEED);m=LM();opt=torch.optim.AdamW(m.parameters(),lr=.002);r=random.Random(SEED);path=P/f'{arm}_{old:04}.pt'
  if old: state=torch.load(path,weights_only=False);m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);r.setstate(state['data_rng']);torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng'])
  start=time.perf_counter();last={}
  for step in range(old,new):
   m.train();x=trainbatch(r);before=[p.detach().clone() for p in m.parameters()];opt.zero_grad();loss=objective(m,x,pointer);loss.backward();grad={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None};opt.step();delta={n:float((p-b).detach().norm()) for (n,p),b in zip(m.named_parameters(),before)};last={'loss':float(loss.detach()),'gradient_norms':grad,'displacement_norms':delta,'adam_first_norm':sum(float(s['exp_avg'].norm()) for s in opt.state.values()),'adam_second_norm':sum(float(s['exp_avg_sq'].norm()) for s in opt.state.values())}
  seconds=time.perf_counter()-start;path=P/f'{arm}_{new:04}.pt';torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'data_rng':r.getstate(),'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'step':new,'seed':SEED,'arm':arm},path);results[arm]={'params':sum(p.numel() for p in m.parameters()),'updates':new,'batch_train_input_tokens':(new-old)*B*14,'target_tokens':(new-old)*B*3,'train_seconds':seconds,'last_update':last,'checkpoint_sha256':digest(path),'checkpoint_bytes':path.stat().st_size,'eval':eval_model(m,pointer,new)}
 (P/f'boundary_{new:04}.json').write_text(json.dumps(results,indent=2));print(json.dumps({a:{'params':v['params'],'train_s':v['train_seconds'],'eval_s':v['eval']['eval_seconds'],'exact':{k:round(v['eval'][k]['exact'],4) for k in ['seen','unseen','reverse','syntax']},'tokens':v['eval']['unseen']['token'],'gates':v['eval']['unseen']['gate'],'route':v['eval']['unseen']['attention_target_mass'],'geom':v['eval']['geometry'],'samples':v['eval']['unseen']['examples'],'ablation':v['eval'].get('unseen_ablation_exact'),'swap':v['eval'].get('unseen_swap_exact'),'loss':v['last_update'].get('loss'),'grad':{k:val for k,val in v['last_update'].get('gradient_norms',{}).items() if k in ['g.weight','blocks.1.qkv.weight','out.weight']},'disp':{k:val for k,val in v['last_update'].get('displacement_norms',{}).items() if k in ['g.weight','blocks.1.qkv.weight','out.weight']},'moments':[v['last_update'].get('adam_first_norm'),v['last_update'].get('adam_second_norm')]} for a,v in results.items()},indent=2))
if __name__=='__main__':main()
