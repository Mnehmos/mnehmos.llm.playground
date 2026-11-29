"""CIE-CPU01 scalar SUBLEQ core. Standard-library-only exact evaluator."""
import random, struct, hashlib
from collections import Counter
class Graph:
    def __init__(self,n):self.n=n;self.g=[];self.cache={}
    def node(self,op,terms,bias=0):
        c=Counter()
        for i,w in terms:c[i]+=w
        terms=tuple(sorted((i,w) for i,w in c.items() if w));key=(op,terms,bias)
        if key not in self.cache:self.cache[key]=self.n+len(self.g);self.g.append(key)
        return self.cache[key]
    def A(self,t,b=0):return self.node(0,t,b)
    def R(self,t,b=0):return self.node(1,t,b)
    def H(self,t,b=0):return self.node(2,t,b)
    def eqs(self,x,N):
        h=[self.H([(x,1)],-i) for i in range(N+1)]
        return [self.A([(h[i],1),(h[i+1],-1)]) for i in range(N)]
    def mod(self,x,N,M):
        h=[self.H([(x,1)],-i) for i in range(N,M+1,N)]
        return self.A([(x,1)]+[(i,-N) for i in h])
    def mask(self,s,x,M):return self.R([(x,1),(s,M)],-M)
    def read(self,s,m,M):return self.A([(self.mask(a,b,M),1) for a,b in zip(s,m)])
    def sub(self,b,a,mod):
        negative=self.H([(a,1),(b,-1)],-1)
        return self.A([(b,1),(a,-1),(negative,mod)])
    def encode(self,out):
        b=bytearray(struct.pack('<III',self.n,len(self.g),len(out)))
        for op,t,bias in self.g:
            b.extend(struct.pack('<BHi',op,len(t),bias))
            for i,w in t:b.extend(struct.pack('<Hh',i,w))
        b.extend(struct.pack('<'+'H'*len(out),*out));return bytes(b)
    def run(self,x,out):
        v=list(x)
        for op,t,b in self.g:
            z=b+sum(v[i]*w for i,w in t)
            v.append(max(z,0) if op==1 else int(z>=0) if op==2 else z)
        return [v[i] for i in out]
def build(N=32,W=8):
    g=Graph(N+1);m=list(range(N));pc=N;M=2**W-1
    p=g.eqs(pc,N);a,b,c=[g.mod(g.read([p[(i-offset)%N] for i in range(N)],m,M),N,M) for offset in range(3)]
    sa,sb=g.eqs(a,N),g.eqs(b,N);va,vb=g.read(sa,m,M),g.read(sb,m,M);r=g.sub(vb,va,M+1)
    le=g.A([(g.H([(r,-1)]),1),(g.H([(r,1)],-(M+1)//2),1)])
    halt=p[-1];newm=[]
    for i in range(N):
        w=g.H([(sb[i],1),(halt,-1)],-1)
        old=g.R([(m[i],1),(w,-M)])
        newm.append(g.A([(old,1),(g.mask(w,r,M),1)]))
    pc3=g.A([(pc,1),(g.H([(pc,1)],-(N-3)),-N)],3)
    go=g.A([(g.mask(le,c,N-1),1),(g.R([(pc3,1),(le,-(N-1))]),1)])
    newpc=g.A([(g.mask(halt,pc,N-1),1),(g.R([(go,1),(halt,-(N-1))]),1)])
    return g,newm+[newpc]
def reference(x,N=32,W=8):
    m=x[:-1].copy();p=x[-1]
    if p==N-1:return x.copy()
    a,b,c=[m[(p+i)%N]%N for i in range(3)];r=(m[b]-m[a])%(1<<W);m[b]=r
    return m+[c if r==0 or r>=1<<(W-1) else (p+3)%N]
if __name__=='__main__':
    rng=random.Random(261129);g,out=build()
    for _ in range(512):
        x=[rng.randrange(256) for _ in range(32)]+[rng.randrange(32)]
        assert g.run(x,out)==reference(x)
    blob=g.encode(out);print(len(g.g),len(blob),hashlib.sha256(blob).hexdigest())
