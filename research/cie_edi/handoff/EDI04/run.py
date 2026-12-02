import numpy as np,json,hashlib
from pathlib import Path
from gates import Gates,bits,num
P=Path(__file__).parent
# Editable controller: two independently callable predicate modules, each represented
# as a fixed-width straight-line NAND program. Inputs 0,1; constants 2,3.
# A candidate replaces the output with any earlier wire. Exact local equivalence
# is a compositional certificate for arbitrary callers of the predicate.
class Machine:
 def __init__(self,programs):
  self.g=Gates(); self.programs=np.array([[ [bits(a,4),bits(b,4)] for a,b in p] for p in programs]);self.k=len(programs[0]);self.keys=np.array([bits(i,4) for i in range(4+self.k)]);self.out=np.array([bits(3+self.k,4)]*2);self.done=np.zeros(2,dtype=np.uint8);self.turn=np.uint8(0);self.commits=np.zeros(2,dtype=np.uint8)
 def read(self,values,addr):
  g=self.g;sel=g.eq(self.keys[:len(values)],addr);return g.any(g.AND(sel[:,None],np.array(values)).T)
 def eval(self,p):
  v=list(np.array([[0,0,1,1],[0,1,0,1],[0,0,0,0],[1,1,1,1]],dtype=np.uint8))
  for a,b in p:v.append(self.g.N(self.read(v,a),self.read(v,b)))
  return np.array(v)
 def step(self):
  g=self.g; # scheduler prefers the unfinished module with larger current output index
  choose=g.AND(g.NOT(self.done[1]),g.OR(self.done[0],g.less(self.out[0],self.out[1])))
  p=g.mux(choose,self.programs[1],self.programs[0]);old=g.mux(choose,self.out[1],self.out[0]);v=self.eval(p);target=self.read(v,old)
  valid=g.AND(g.eq(v,target),g.less(self.keys,old)); # first matching wire, native proof and selection
  pick=g.first(valid);found=g.any(pick);new=g.any(g.AND(pick[:,None],self.keys).T);new=g.mux(found,new,old)
  sel=np.array([g.NOT(choose),choose]);self.out=g.mux(sel[:,None],new,self.out);self.commits=g.OR(self.commits,g.AND(sel,found));self.done=g.OR(self.done,g.AND(sel,g.NOT(found)));return int(choose),int(found),num(old),num(new)
 def halted(self):return int(self.g.AND(*self.done))
# independent scalar evaluator, only used after neural decisions
 def snapshot(self):return self.out.copy()
def ref(p,a,b):
 v=[a,b,0,1]
 for x,y in p:v.append(1-(v[x]&v[y]))
 return v

def main():
 rng=np.random.default_rng(4404);rows=[];checks=0;commits=0;rejects=0
 for trial in range(120):
  ps=[]
  for j in range(2):
   # random four-gate prefix followed by two pairs of redundant negations
   p=[tuple(map(int,rng.integers(4+i,size=2))) for i in range(4)]
   for i in range(4,8):p.append((3+i,3+i))
   ps.append(p)
  m=Machine(ps);trace=[]
  while not m.halted() and len(trace)<8:trace.append(m.step())
  assert m.halted()
  for j,p in enumerate(ps):
   o=num(m.out[j]);vs=[ref(p,a,b) for a in range(2) for b in range(2)];assert all(v[o]==v[-1] for v in vs);assert o==min(i for i in range(12) if all(v[i]==v[-1] for v in vs));checks+=4
  # each local proof transfers to arbitrary caller contexts, with 8 external bits
  for _ in range(32):
   x=rng.integers(2,size=8);a=int(x[0]^x[3]);b=int(x[1]&x[5]);v=ref(ps[0],a,b);w=ref(ps[1],v[-1],int(x[7]));v2=v[num(m.out[0])];w2=ref(ps[1],v2,int(x[7]));assert (w[-1]^x[2])==(w2[num(m.out[1])]^x[2]);checks+=1
  commits+=sum(t[1] for t in trace);rejects+=sum(not t[1] for t in trace);rows.append(dict(trace=trace,outputs=[num(x) for x in m.out],ticks=m.g.ticks,programs=ps))
 result=dict(trials=len(rows),commits=commits,no_improvement=rejects,checks=checks,ticks=sum(r['ticks'] for r in rows),parent_sha256=hashlib.sha256((P/'parent.zip').read_bytes()).hexdigest(),rows=rows);(P/'results.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':main()
