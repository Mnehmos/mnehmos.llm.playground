import numpy as np, json, itertools, hashlib, time
from pathlib import Path
P=Path(__file__).parent
# One shared threshold-neuron cell: NAND, NOT, AND, OR, XOR (four NANDs).
# All execution and equality use this cell, including developmental comparisons.
class NeuralComputer:
 def __init__(self,n):
  self.n=n; self.lanes=2**n; self.ticks=0
  self.inputs=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int8).T
 def nand(self,a,b):
  self.ticks+=np.size(a); return (2-a-b>0).astype(np.int8)
 def equal(self,a,b):
  t=self.nand(a,b); u=self.nand(a,t); v=self.nand(b,t); x=self.nand(u,v)
  # reduction by neural OR, then NOT
  while x.shape[-1]>1:
   x=self.nand(self.nand(x[...,::2],x[...,::2]),self.nand(x[...,1::2],x[...,1::2]))
  return self.nand(x,x)[...,0]
 def execute(self,e):
  if isinstance(e,int): return self.inputs[e] if e<self.n else np.full(self.lanes,e-self.n,dtype=np.int8)
  return self.nand(self.execute(e[0]),self.execute(e[1]))

def size(e):return 0 if isinstance(e,int) else 1+size(e[0])+size(e[1])
def key(a):return bytes(a)
def ref(e,bits,n):return (bits[e] if e<n else e-n) if isinstance(e,int) else 1-(ref(e[0],bits,n)&ref(e[1],bits,n))
def run(n,depth,quotient):
 c=NeuralComputer(n); layers=[[(i,c.execute(i)) for i in range(n+2)]]; seen={key(v):e for e,v in layers[0]}; collisions=0; checks=0; candidates=0; witnesses=[]
 for d in range(1,depth+1):
  layer=[]
  for i in range(d):
   for a,av in layers[i]:
    for b,bv in layers[d-1-i]:
     e=(a,b); v=c.nand(av,bv); candidates+=1; k=key(v)
     if k in seen:
      collisions+=1
      if quotient:
       assert c.equal(v,c.execute(seen[k]))==1; checks+=1
       if len(witnesses)<30:witnesses.append([e,seen[k]])
       continue
     else:seen[k]=e
     layer.append((e,v))
  layers.append(layer)
 return c,seen,dict(candidates=candidates,collisions=collisions,neural_ticks=c.ticks,verification_checks=checks,unique=len(seen),layer_sizes=list(map(len,layers)),witnesses=witnesses)

def main():
 rows=[]
 for n,d in [(2,4),(3,4),(4,3)]:
  a,sa,ra=run(n,d,False); b,sb,rb=run(n,d,True)
  assert sa.keys()==sb.keys(); assert all(size(sa[k])==size(sb[k]) for k in sa)
  # independent scalar reference checks all discovered semantics and optimal costs against raw enumeration
  for k,e in sb.items():assert bytes(ref(e,x,n) for x in itertools.product([0,1],repeat=n))==k
  # arbitrary targets drawn from the exact bounded grammar; no target-specific synthesis rule
  rows.append(dict(n=n,depth=d,raw=ra,quotient=rb,exact=len(sb)))
 # Independent gate and equality controls
 c=NeuralComputer(3); rng=np.random.default_rng(391); x=rng.integers(0,2,(1000,8),dtype=np.int8); y=rng.integers(0,2,(1000,8),dtype=np.int8)
 assert np.array_equal(c.nand(x,y),1-(x&y)); assert np.array_equal(c.equal(x,y),np.all(x==y,axis=1)); assert np.all(c.equal(x,x)==1)
 out=dict(rows=rows,gate_controls=8000,equality_controls=2000,weights=[-1,-1],bias=2,threshold='strict positive',limitations='Host enumerates, indexes exact semantic vectors, stores programs, schedules and installs. Quotient rule supplied, not invented. Finite Boolean domain; no training or native RSI. Counts omit host cost.')
 (P/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps([{k:v for k,v in r.items() if k not in ('raw','quotient')}|{m:{k:v for k,v in r[m].items() if k!='witnesses'} for m in ('raw','quotient')} for r in rows],indent=2))
if __name__=='__main__':main()
