import numpy as np,json,itertools,hashlib
from pathlib import Path
P=Path(__file__).parent
class Gates:
 def __init__(self):self.ticks=0
 def N(self,a,b):
  a,b=np.broadcast_arrays(a,b);self.ticks+=a.size;return (2-a-b>0).astype(np.uint8)
 def NOT(self,a):return self.N(a,a)
 def AND(self,a,b):return self.NOT(self.N(a,b))
 def OR(self,a,b):return self.N(self.NOT(a),self.NOT(b))
 def XOR(self,a,b):
  t=self.N(a,b);return self.N(self.N(a,t),self.N(b,t))
 def any(self,a):
  while a.shape[-1]>1:
   if a.shape[-1]%2:a=np.concatenate((a,np.zeros(a.shape[:-1]+(1,),dtype=np.uint8)),axis=-1)
   a=self.OR(a[...,::2],a[...,1::2])
  return a[...,0]
 def eq(self,a,b):return self.NOT(self.any(self.XOR(a,b)))
 def mux(self,s,a,b):return self.OR(self.AND(s,a),self.AND(self.NOT(s),b))
 def less(self,a,b):
  lt=np.zeros(np.broadcast_shapes(a.shape[:-1],b.shape[:-1]),dtype=np.uint8);eq=np.ones_like(lt)
  for i in range(a.shape[-1]):
   lt=self.OR(lt,self.AND(eq,self.AND(self.NOT(a[...,i]),b[...,i])))
   eq=self.AND(eq,self.NOT(self.XOR(a[...,i],b[...,i])))
  return lt
 def first(self,a):
  # parallel prefix OR, then one-hot first available slot
  p=a.copy();d=1
  while d<len(a):
   p=self.OR(p,np.concatenate((np.zeros(d,dtype=np.uint8),p[:-d])));d*=2
  return self.AND(a,self.NOT(np.concatenate((np.zeros(1,dtype=np.uint8),p[:-1]))))
def bits(x,w):return np.array([(x>>i)&1 for i in reversed(range(w))],dtype=np.uint8)
def num(x):return int(''.join(map(str,x.tolist())),2)
class Bank:
 def __init__(self,n,cap):
  self.g=Gates();self.v=np.zeros(cap,dtype=np.uint8);self.s=np.zeros((cap,2**n),dtype=np.uint8);self.c=np.zeros((cap,8),dtype=np.uint8);self.p=np.zeros((cap,16),dtype=np.uint8)
 def step(self,s,c,p):
  g=self.g;match=g.AND(self.v,g.eq(self.s,s));better=g.AND(match,g.less(c,self.c));new=g.NOT(g.any(match));free=g.first(g.NOT(self.v));write=g.OR(better,g.AND(new,free));self.s=g.mux(write[:,None],s,self.s);self.c=g.mux(write[:,None],c,self.c);self.p=g.mux(write[:,None],p,self.p);self.v=g.OR(self.v,write);return int(g.any(write)),int(g.any(match)),int(g.AND(new,g.NOT(g.any(free))))
def main():
 rng=np.random.default_rng(4202);controls=0;rows=[]
 for n,cap in [(2,16),(3,64),(4,128)]:
  b=Bank(n,cap);ref={};accept=replace=full=0
  for i in range(600):
   # repeated semantic keys, arbitrary costs and program identifiers
   s=rng.integers(0,2,2**n,dtype=np.uint8) if not ref or rng.random()<.55 else np.array(list(list(ref)[int(rng.integers(len(ref)))]),dtype=np.uint8)
   k=tuple(s);c=int(rng.integers(256));old=ref.get(k);expected=(int((old is None and len(ref)<cap) or (old is not None and c<old[0])),int(old is not None),int(old is None and len(ref)==cap))
   actual=b.step(s,bits(c,8),bits(i,16));assert actual==expected
   if actual[0]:ref[k]=(c,i);accept+=1;replace+=actual[1]
   full+=actual[2];assert {tuple(s):(num(c),num(p)) for v,s,c,p in zip(b.v,b.s,b.c,b.p) if v}==ref;controls+=1
  rows.append(dict(n=n,capacity=cap,accepted=accept,replacements=replace,full=full,occupied=len(ref),ticks=b.g.ticks))
 # Native NAND execution feeds same recurrent associative bank, no host semantic lookup for decisions.
 b=Bank(3,256);g=b.g;inputs=np.array(list(itertools.product([0,1],repeat=3)),dtype=np.uint8).T;layers=[[]];ref={};candidates=0
 for i,s in enumerate([*inputs,np.zeros(8,dtype=np.uint8),np.ones(8,dtype=np.uint8)]):
  b.step(s,bits(0,8),bits(i,16));layers[0].append((i,s));ref[tuple(s)]=0
 for d in range(1,5):
  layer=[]
  for j in range(d):
   for _,a in layers[j]:
    for _,z in layers[d-1-j]:
     s=g.N(a,z);candidates+=1;ok,match,full=b.step(s,bits(d,8),bits(candidates+5,16));assert not full
     k=tuple(s);assert ok==int(k not in ref)
     if ok:ref[k]=d;layer.append((candidates+5,s))
  layers.append(layer)
 # independent exhaustive formula semantics using integer bitwise operations
 raw=[set(sum(int(v)<<i for i,v in enumerate(s)) for _,s in layers[0])];mins={v:0 for v in raw[0]}
 for d in range(1,5):
  raw.append({255^(a&z) for j in range(d) for a in raw[j] for z in raw[d-1-j]})
  for v in raw[d]:mins.setdefault(v,d)
 assert {sum(int(v)<<i for i,v in enumerate(k)):d for k,d in ref.items()}==mins
 out=dict(controls=controls,bank=rows,discovery=dict(candidates=candidates,functions=len(ref),ticks=g.ticks,layer_sizes=list(map(len,layers))),parent_sha256=hashlib.sha256((P/'parent.zip').read_bytes()).hexdigest())
 (P/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
