"""Phase IX-inspired proxy, not original TinyTyped registered experiment."""
import os,itertools,time,json,copy
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from pilot import ROOT,OUT,STATE,write_csv
torch.set_default_dtype(torch.float32);torch.set_num_threads(1)
P=13
G=torch.Generator().manual_seed(990001);coeff=torch.randint(1,13,(4,),generator=G).tolist()
M,A,S,U,V=torch.cartesian_prod(torch.arange(13),torch.arange(13),torch.arange(3),torch.arange(3),torch.arange(3)).T
perm=torch.stack([torch.randperm(13,generator=torch.Generator().manual_seed(1717+i)) for i in range(3)])
rawM=13*U+perm[U,M];rawA=13*V+perm[V,A];X=torch.stack([rawM,rawA,S],1);y1=M*A*S%13;y2=(M*A+S)%13;yu=(coeff[0]*M+coeff[1]*A+coeff[2]*S+coeff[3])%13
unseen=((U==2)&(M>=9))|((V==2)&(A>=9));pairs=torch.randperm(169,generator=torch.Generator().manual_seed(59))[:34];withheld=torch.isin(M*13+A,pairs)
train0=torch.where(~unseen)[0];train1=torch.where(~unseen&~withheld)[0];calmask=torch.randperm(len(train1),generator=torch.Generator().manual_seed(773))[:256];cal=train1[calmask];train1=train1[~torch.isin(train1,cal)]
products=F.one_hot((torch.arange(13)[:,None]*torch.arange(13)[None,:])%13,13).float();sums=F.one_hot((torch.arange(13)[:,None]+torch.arange(13)[None,:])%13,13).float();mulS=F.one_hot((torch.arange(13)[:,None]*torch.arange(3)[None,:])%13,13).float();dec=torch.argsort(perm).reshape(-1)
class Model(nn.Module):
 def __init__(self,cv,read,reg,prot,blocked=False,ordered=False):
  super().__init__();self.cv=cv;self.read=read;self.reg=reg;self.prot=prot;self.blocked=blocked;self.ordered=ordered
  self.e=nn.Parameter(torch.randn(2,39,13)*.1);self.mlp=nn.Sequential(nn.Linear(135,96),nn.ReLU(),nn.Linear(96,26))
  if cv:
   with torch.no_grad():self.e.copy_((F.one_hot(dec,13).float()[None,:,:]*40-20).expand(2,-1,-1))
   self.e.requires_grad_(False)
 def encode(self,x):
  a=torch.softmax(self.e[0,x[:,0]],-1);b=torch.softmax(self.e[1,x[:,1]],-1);s=F.one_hot(x[:,2],3).float();j=a[:,:,None]*b[:,None,:];p=torch.einsum('nij,ijk->nk',j,products);q=torch.einsum('nij,ijk->nk',j,sums);return a,b,s,p,q
 def forward(self,x,override=None,ablate=False):
  a,b,s,p,q=self.encode(x);r=torch.cat([p,q],1)
  if override is not None:r=torch.cat([override,q],1)
  if ablate:r=r.mean(0,keepdim=True).expand_as(r)
  if not self.reg or self.blocked:r=r*0
  raw=torch.cat([F.one_hot(x[:,0],39),F.one_hot(x[:,1],39)],1).float()*(1 if self.read else 0)
  ordered=torch.stack([a@torch.arange(13,dtype=a.dtype)/12,b@torch.arange(13,dtype=b.dtype)/12],1)*(1 if self.ordered else 0)
  logits=self.mlp(torch.cat([a,b,s,r,raw,ordered],1)).reshape(-1,2,13)
  l1=(torch.einsum('ni,nj,ijk->nk',p,s,mulS).clamp_min(1e-12).log() if self.prot else logits[:,0]);return l1,logits[:,1]

def evalacc(m,ids,target,head=1):
 with torch.no_grad():return float((m(X[ids])[head].argmax(-1)==target[ids]).float().mean())
def one(cv,read,reg,prot,seed,frac,blocked=False,unf=False,ordered=False):
 torch.manual_seed(seed);m=Model(cv,read,reg,prot,blocked,ordered);g=torch.Generator().manual_seed(seed+8000);target=yu if unf else y2
 i0=train0[torch.randperm(len(train0),generator=g)[:int(frac*len(train0))]];i1=train1[torch.randperm(len(train1),generator=g)[:int(frac*len(train1))]];opt=torch.optim.Adam(m.parameters(),lr=.004);t=time.process_time();traincurves=[]
 for step in range(400):
  j0=i0[torch.randint(len(i0),(128,),generator=g)];j1=i1[torch.randint(len(i1),(128,),generator=g)];l0=m(X[j0])[0];l1=m(X[j1])[1];loss=F.cross_entropy(l0,y1[j0])+F.cross_entropy(l1,target[j1]);opt.zero_grad();loss.backward();opt.step()
  if (step+1)%100==0:traincurves.append([step+1,float(loss),evalacc(m,cal,target)])
 cpu=time.process_time()-t;fam=torch.where(~unseen&~withheld)[0];un=torch.where(unseen&~withheld)[0];wh=torch.where(~unseen&withheld)[0];both=torch.where(unseen&withheld)[0];start=time.process_time();famacc=evalacc(m,fam,target);unacc=evalacc(m,un,target);whacc=evalacc(m,wh,target);bothacc=evalacc(m,both,target);op1=evalacc(m,torch.arange(len(X)),y1,0)
 with torch.no_grad():
  ids=wh;_,_,_,p,_=m.encode(X[ids]);src=torch.roll(ids,137);_,_,_,ps,_=m.encode(X[src]);base=m(X[ids])[1].argmax(-1);ii=m(X[ids],override=ps)[1].argmax(-1);desired=(M[src]*A[src]+S[ids])%13;reuse=float((ii==desired).float().mean());sensitivity=float((m(X[ids],ablate=True)[1].argmax(-1)!=base).float().mean());canon=torch.stack([m.encode(X)[0].argmax(-1)==M,m.encode(X)[1].argmax(-1)==A],1).float().mean().item()
  # same canonical triple, change both rendering units; compare paired output decisions.
  alt=torch.stack([13*((U+1)%3)+perm[(U+1)%3,M],13*((V+1)%3)+perm[(V+1)%3,A],S],1);inv=float((m(X)[1].argmax(-1)==m(alt)[1].argmax(-1)).float().mean())
 ver=time.process_time()-start;key=f'access_{cv}{read}{reg}{prot}_{seed}_{frac}_{int(blocked)}_{int(unf)}_{int(ordered)}';torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),train0=i0,train1=i1,curves=traincurves,coeff=coeff,cv=cv,read=read,reg=reg,prot=prot,blocked=blocked,ordered=ordered,unf=unf),STATE/(key+'.pt'))
 return dict(cv=cv,read=read,reg=reg,prot=prot,blocked=int(blocked),unfamiliar=int(unf),ordered=int(ordered),seed=seed,fraction=frac,params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),steps=400,train_rows0=len(i0),train_rows1=len(i1),cpu=cpu,verification_cpu=ver,familiar=famacc,unseen=unacc,withheld=whacc,both=bothacc,op1=op1,canonical=canon,reuse=reuse,ablation=sensitivity,invariance=inv,competent=int(famacc>=.99 and unacc>=.95),compositional=int(famacc>=.99 and unacc>=.95 and whacc>=.95))
if __name__=='__main__':
 rows=[]
 for cv,read,reg,prot in itertools.product([0,1],repeat=4):
  for frac in [.25,.55,1.]:
   for seed in [6201,6202,6203]:
    rows.append(one(cv,read,reg,prot,seed,frac));write_csv(OUT/'access.csv',rows)
 for read in [0,1]:
  for prot in [0,1]:
   for seed in [6201,6202,6203]:
    rows.append(one(1,read,1,prot,seed,1.,blocked=True));write_csv(OUT/'access.csv',rows)
 for cv,read,reg,prot,ordered in [(1,0,1,1,False),(1,1,0,0,False),(0,1,0,0,False),(1,0,1,1,True)]:
  for seed in [6201,6202,6203]:
   rows.append(one(cv,read,reg,prot,seed,1.,unf=True,ordered=ordered));write_csv(OUT/'access.csv',rows)
