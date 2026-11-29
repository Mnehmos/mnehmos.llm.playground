import argparse, collections, hashlib, json, math, os, pathlib, random, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
P=pathlib.Path('phase0'); torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Block(nn.Module):
 def __init__(self,d):
  super().__init__();self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d);self.n2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
 def forward(self,h):
  b,l,d=h.shape;dh=d//4;q,k,v=self.qkv(self.norm(h)).reshape(b,l,3,4,dh).permute(2,0,3,1,4);ang=torch.arange(l)[:,None]*10000**(-torch.arange(0,dh,2)/dh);c,s=ang.cos(),ang.sin()
  def rot(z):
   a,b=z[...,::2],z[...,1::2];return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)
  h=h+self.proj(F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True).transpose(1,2).reshape(b,l,d));return h+self.ff(self.n2(h))
class Model(nn.Module):
 def __init__(self,d=80,depth=1,shared=False):
  super().__init__();self.emb=nn.Embedding(131,d);self.blocks=nn.ModuleList([Block(d) for _ in range(1 if shared else depth)]);self.depth=depth;self.shared=shared;self.out=nn.LayerNorm(d);nn.init.normal_(self.emb.weight,std=.02)
 def forward(self,x):
  h=self.emb(x)
  for i in range(self.depth):h=self.blocks[0 if self.shared else i](h)
  return self.out(h)@self.emb.weight.T

def batch(rows):
 z=[[128]+list(q.encode())+[129]+list(a.encode())+[130] for _,q,a in rows];n=max(map(len,z));x=torch.zeros(len(z),n-1,dtype=torch.long);y=torch.full_like(x,-100)
 for j,((_,q,a),v) in enumerate(zip(rows,z)):
  x[j,:len(v)-1]=torch.tensor(v[:-1]);y[j,len(q)+1:len(v)-1]=torch.tensor(v[len(q)+2:])
 return x,y

def freeze():
 paths=sorted((P/'pool').glob('*.json'));assert len(paths)==168
 train=[r for p in paths for r in json.loads(p.read_text())];dev=json.loads((P/'dev.json').read_text());assert len(train)==67200 and len(dev)==11200
 q=[r[1] for r in train+dev];assert len(q)==len(set(q));assert all(len(q)<=160 and len(a)<=30 and q.isascii() and a.isascii() for _,q,a in train+dev)
 random.Random(42109).shuffle(train);path=P/'train_frozen.json';path.write_text(json.dumps(train,separators=(',',':')));manifest=dict(train_rows=len(train),dev_rows=len(dev),train_sha256=sha(path),dev_sha256=sha(P/'dev.json'),shards={str(p):sha(p) for p in paths},shuffle_seed=42109);(P/'data_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k!='shards'}))

def setup(seed,d,depth,shared,steps):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=Model(d,depth,shared);o=torch.optim.AdamW(m.parameters(),lr=.001);s=torch.optim.lr_scheduler.LambdaLR(o,lambda i:min((i+1)/20,1)*(.1+.9*(.5+.5*math.cos(math.pi*min(i,steps)/steps))));return m,o,s

def update(m,o,s,rows):
 x,y=batch(rows);o.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);o.step();s.step();return loss.item()

def save(path,m,o,s,step,cfg):
 tmp=path.with_suffix('.tmp');torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),scheduler=s.state_dict(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),step=step,cursor=step*128,config=cfg),tmp);os.replace(tmp,path)

def load(path,m,o,s,cfg):
 c=torch.load(path,weights_only=False);assert c['config']==cfg;m.load_state_dict(c['model']);o.load_state_dict(c['optimizer']);s.load_state_dict(c['scheduler']);torch.set_rng_state(c['torch_rng']);random.setstate(c['python_rng']);np.random.set_state(c['numpy_rng']);return c['step']

def test(rows):
 x,y=batch(rows[:128]);l=torch.randn(*y.shape,131,requires_grad=True);F.cross_entropy(l.flatten(0,1),y.flatten()).backward();assert (l.grad[y==-100]==0).all()
 for j,(_,q,a) in enumerate(rows[:128]):assert bytes(y[j][y[j]!=-100][:-1].tolist()).decode()==a and y[j][y[j]!=-100][-1]==130
 cfg={};m,o,s=setup(500,80,1,False,8)
 for i in range(8):update(m,o,s,rows[i*128:(i+1)*128])
 m2,o2,s2=setup(500,80,1,False,8)
 for i in range(4):update(m2,o2,s2,rows[i*128:(i+1)*128])
 path=P/'resume_test.pt';save(path,m2,o2,s2,4,cfg);m2,o2,s2=setup(9,80,1,False,8);assert load(path,m2,o2,s2,cfg)==4
 for i in range(4,8):update(m2,o2,s2,rows[i*128:(i+1)*128])
 def eq(a,b):
  if torch.is_tensor(a):return torch.equal(a,b)
  if isinstance(a,dict):return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
  if isinstance(a,(tuple,list)):return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
  return a==b
 assert eq(m.state_dict(),m2.state_dict()) and eq(o.state_dict(),o2.state_dict()) and eq(s.state_dict(),s2.state_dict());print('PASS mask, tokenizer, EOS, exact 8 vs 4+4 model optimizer scheduler resume',flush=True)

@torch.inference_mode()
def evaluate(m,rows):
 m.eval();counts=collections.defaultdict(lambda:[0,0]);total_loss=0;nt=0
 # Greedy exact match iff every ground-truth-prefix next-token argmax matches, including EOS.
 for i in range(0,len(rows),128):
  r=rows[i:i+128];x,y=batch(r);z=m(x);mask=y!=-100;correct=((z.argmax(-1)==y)|~mask).all(1);total_loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item();nt+=mask.sum().item()
  for row,ok in zip(r,correct.tolist()):counts[row[0]][0]+=int(ok);counts[row[0]][1]+=1
 n=sum(v[1] for v in counts.values());k=sum(v[0] for v in counts.values());return dict(correct=k,n=n,exact=k/n,loss=total_loss/nt,modules=dict(counts))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['freeze','test','train','eval']);a.add_argument('--name',default='diagnostic');a.add_argument('--seed',type=int,default=500);a.add_argument('--width',type=int,default=80);a.add_argument('--depth',type=int,default=1);a.add_argument('--shared',action='store_true');a.add_argument('--steps',type=int,default=525);a.add_argument('--chunk',type=int,default=100);a=a.parse_args()
 if a.mode=='freeze':freeze();raise SystemExit
 rows=json.loads((P/'train_frozen.json').read_text());dev=json.loads((P/'dev.json').read_text())
 if a.mode=='test':test(rows);raise SystemExit
 cfg=dict(seed=a.seed,width=a.width,depth=a.depth,shared=a.shared,steps=a.steps,data_sha=sha(P/'train_frozen.json'));assert a.steps*128<=len(rows);m,o,s=setup(a.seed,a.width,a.depth,a.shared,a.steps);path=P/(a.name+'.pt');step=load(path,m,o,s,cfg) if path.exists() else 0
 if a.mode=='eval':assert path.exists();r=evaluate(m,dev);r.update(step=step,parameters=sum(p.numel() for p in m.parameters()),config=cfg);(P/(a.name+'.dev.json')).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True);raise SystemExit
 t=time.monotonic();start=step;print('start',step,'params',sum(p.numel() for p in m.parameters()),flush=True)
 for i in range(step,min(step+a.chunk,a.steps)):
  loss=update(m,o,s,rows[i*128:(i+1)*128]);record=dict(step=i+1,examples=(i+1)*128,loss=loss,seconds=time.monotonic()-t);open(P/(a.name+'.jsonl'),'a').write(json.dumps(record)+'\n')
  if i==start or (i+1)%25==0:print(record,flush=True)
  if (i+1)%25==0 or i+1==min(step+a.chunk,a.steps):save(path,m,o,s,i+1,cfg)
 print('chunk completed',min(step+a.chunk,a.steps)-start,'updates',time.monotonic()-t,'seconds',flush=True)
