import numpy as np, json, hashlib, itertools, zipfile, io, types
from pathlib import Path
P=Path(__file__).parent
z=zipfile.ZipFile(P/'parent.zip'); name=next(n for n in z.namelist() if n.endswith('/run.py') or n=='run.py'); m=types.ModuleType('parent');m.__file__=str(P/'parent_run.py');exec(z.read(name),m.__dict__)
Gates,bits,num=m.Gates,m.bits,m.num
class Computer:
 def __init__(self,n):
  self.n=n;self.w=2**n;self.cap=2**self.w;self.g=Gates();self.keys=np.array([bits(i,self.w) for i in range(self.cap)]);self.v=np.zeros(self.cap,dtype=np.uint8);self.c=np.ones((self.cap,8),dtype=np.uint8);self.a=np.zeros_like(self.keys);self.b=self.a.copy();self.leaf=np.zeros_like(self.v);self.pc=np.zeros(self.w,dtype=np.uint8);self.changed=np.array(0,dtype=np.uint8);self.halt=self.changed.copy();self.rounds=0
  for s in [*np.array(list(itertools.product([0,1],repeat=n)),dtype=np.uint8).T,np.zeros(self.w,dtype=np.uint8),np.ones(self.w,dtype=np.uint8)]:
   i=num(s);self.v[i]=self.leaf[i]=1;self.c[i]=0
 def add(self,a,b):
  g=self.g;carry=np.zeros(np.broadcast_shapes(a.shape[:-1],b.shape[:-1]),dtype=np.uint8);out=[]
  for i in reversed(range(a.shape[-1])):
   t=g.XOR(a[...,i],b[...,i]);out.append(g.XOR(t,carry));carry=g.OR(g.AND(a[...,i],b[...,i]),g.AND(t,carry))
  return np.stack(out[::-1],axis=-1),carry
 def step(self):
  g=self.g;sel=g.eq(self.keys,self.pc);av=g.any(g.AND(sel,self.v));ac=g.any(g.AND(sel[:,None],self.c).T);s=g.N(self.pc,self.keys);cost,ov=self.add(ac,self.c);cost,ov2=self.add(cost,bits(1,8));valid=g.AND(g.AND(av,self.v),g.NOT(g.OR(ov,ov2)))
  # NAND(a,b) may collide for different b. Tournament per semantic output, all gate decisions.
  match=g.AND(g.eq(self.keys[:,None,:],s[None,:,:]),valid[None,:]); cc=np.broadcast_to(cost,(self.cap,self.cap,8)); ids=np.broadcast_to(self.keys,(self.cap,self.cap,self.w))
  while match.shape[1]>1:
   l,r=match[:,::2],match[:,1::2];lc,rc=cc[:,::2],cc[:,1::2];take=g.AND(r,g.OR(g.NOT(l),g.less(rc,lc)));cc=g.mux(take[...,None],rc,lc);ids=g.mux(take[...,None],ids[:,1::2],ids[:,::2]);match=g.OR(l,r)
  cc=cc[:,0];ids=ids[:,0];write=g.AND(g.NOT(self.halt),g.AND(match[:,0],g.OR(g.NOT(self.v),g.less(cc,self.c))));self.v=g.OR(self.v,write);self.c=g.mux(write[:,None],cc,self.c);self.a=g.mux(write[:,None],self.pc,self.a);self.b=g.mux(write[:,None],ids,self.b);changed=g.OR(self.changed,g.any(write));pc,wrap=self.add(self.pc,bits(1,self.w));self.halt=g.OR(self.halt,g.AND(wrap,g.NOT(changed)));self.changed=g.AND(changed,g.NOT(wrap));self.pc=pc;self.rounds+=int(wrap)
 def snapshot(self):return {k:getattr(self,k).tolist() for k in ['v','c','a','b','leaf','pc','changed','halt']}
def reference(n):
 w=2**n;mask=(1<<w)-1;d={num(s):0 for s in [*np.array(list(itertools.product([0,1],repeat=n)),dtype=np.uint8).T,np.zeros(w,dtype=np.uint8),np.ones(w,dtype=np.uint8)]};change=True
 while change:
  change=False
  for a,ca in list(d.items()):
   for b,cb in list(d.items()):
    k=mask^(a&b);c=ca+cb+1
    if c<d.get(k,256):d[k]=c;change=True
 return d
def main():
 rows=[]
 for n in [1,2]:
  c=Computer(n);steps=0
  while not c.halt and steps<1000:c.step();steps+=1
  ref=reference(n);actual={i:num(c.c[i]) for i in range(c.cap) if c.v[i]};assert actual==ref and c.halt
  def evalp(i):
   if c.leaf[i]:return i,0
   a,ca=evalp(num(c.a[i]));b,cb=evalp(num(c.b[i]));return (c.cap-1)^(a&b),ca+cb+1
  for i,v in actual.items():assert evalp(i)==(i,v)
  rows.append(dict(n=n,functions=len(actual),steps=steps,rounds=c.rounds,activations=c.g.ticks,max_cost=max(actual.values()),state=c.snapshot()))
 out=dict(rows=rows,parent_sha256=hashlib.sha256((P/'parent.zip').read_bytes()).hexdigest());(P/'results.json').write_text(json.dumps(out,indent=2));print([{k:v for k,v in r.items() if k!='state'} for r in rows])
if __name__=='__main__':main()
