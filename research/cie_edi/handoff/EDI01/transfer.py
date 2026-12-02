from run import *
# Extract strictly reducing universal identities from discovered collisions, using two formal variables.
c,lib,r=run(2,4,True)
def tup(e):return tuple(map(tup,e)) if isinstance(e,(list,tuple)) else e
rules=[]
for a,b in r['witnesses']:
 a,b=tup(a),tup(b)
 if size(a)>size(b) and (a,b) not in rules:rules.append((a,b))
# Apply identities with arbitrary substituted expressions, constants remapped.
def match(p,e,n,m):
 if isinstance(p,int):
  if p>=2:return e==n+p-2
  if p in m:return m[p]==e
  m[p]=e;return True
 return isinstance(e,tuple) and match(p[0],e[0],n,m) and match(p[1],e[1],n,m)
def subst(p,n,m):return (m[p] if p<2 else n+p-2) if isinstance(p,int) else tuple(subst(x,n,m) for x in p)
def rewrite(e,n):
 if isinstance(e,int):return e
 e=tuple(rewrite(x,n) for x in e)
 for a,b in rules:
  m={}
  if match(a,e,n,m) and all(i in m for i in vars_(b)):
   z=subst(b,n,m)
   if size(z)<size(e):return rewrite(z,n)
 return e
def vars_(e):return ({e} if e<2 else set()) if isinstance(e,int) else vars_(e[0])|vars_(e[1])
rng=np.random.default_rng(392)
def gen(n,d):
 if d==0:return int(rng.integers(n+2))
 k=int(rng.integers(d));return (gen(n,k),gen(n,d-1-k))
rows=[]
for n in (3,4,5,6):
 c=NeuralComputer(n); before=after=changed=0
 for i in range(250):
  e=gen(n,12);z=rewrite(e,n);before+=size(e);after+=size(z);changed+=e!=z
  assert c.equal(c.execute(e),c.execute(z))==1
  assert all(ref(e,x,n)==ref(z,x,n) for x in itertools.product([0,1],repeat=n))
 rows.append(dict(n=n,tests=250,before=before,after=after,changed=changed,verification_ticks=c.ticks))
(P/'transfer.json').write_text(json.dumps(dict(rules=rules,rows=rows),indent=2));print(len(rules),rows)
