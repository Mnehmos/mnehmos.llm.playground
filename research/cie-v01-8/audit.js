function run(prior){
const methods=["all","dp","product","root","recursive"];
function solve(V,k,base,cost,method){
const powers=Array.from({length:k},(_,i)=>base**i),digit=(x,i)=>Math.floor(x/powers[i])%base;
let s={splitTests:0,projectionTests:0,states:0,factors:0,products:0,failedFactorTests:0,queries:0,total:0,wrong:0},memo=new Map();
function plan(v,root){
 if(v.length===1)return {h:v[0],T:0};
 let key=(root?"r:":"s:")+v.join(",");if(memo.has(key))return memo.get(key);
 s.states++;
 if(method==="recursive"||root&&(method==="product"||method==="root")){
 let sets=Array.from({length:k},()=>new Set());
 for(let x of v)for(let i=0;i<k;i++){sets[i].add(digit(x,i));s.projectionTests++;}
 let active=sets.map((a,i)=>a.size>1?i:-1).filter(i=>i>=0);
 if(sets.reduce((p,a)=>p*a.size,1)===v.length){
  s.products++;let T=v.length*active.reduce((p,i)=>p+cost[i],0),fixed=v[0];for(let i of active)fixed-=digit(fixed,i)*powers[i];
  let node={product:active,fixed,T};memo.set(key,node);return node;
 }
 if(method!=="product")for(let i of active){
  let rest=new Set();for(let x of v){rest.add(x-digit(x,i)*powers[i]);s.projectionTests++;}
  if(rest.size*sets[i].size===v.length){s.factors++;let sub=plan([...rest].sort((a,b)=>a-b),root),node={factor:i,sub,T:v.length*cost[i]+sets[i].size*sub.T};memo.set(key,node);return node;}
  s.failedFactorTests++;
 }
 }
 let best=null;
 for(let i=0;i<k;i++){let groups=Array.from({length:base},()=>[]);for(let x of v){groups[digit(x,i)].push(x);s.splitTests++;}if(groups.filter(g=>g.length).length<2)continue;
 let sub=groups.map(g=>g.length?plan(g,false):null),T=v.length*cost[i]+sub.reduce((sum,n)=>sum+(n?.T??0),0);
 if(!best||T<best.T)best={i,sub,T};}
 if(!best)throw Error("no split");memo.set(key,best);return best;
}
let tree=method==="all"?null:plan(V,true);
function evalTree(n,t){if(n.h!==undefined)return n.h;if(n.product){let h=n.fixed;for(let i of n.product){h+=digit(t,i)*powers[i];s.queries++;s.total+=cost[i];}return h;}
 if(n.factor!==undefined){let i=n.factor,y=digit(t,i);s.queries++;s.total+=cost[i];return y*powers[i]+evalTree(n.sub,t-y*powers[i]);}
 s.queries++;s.total+=cost[n.i];return evalTree(n.sub[digit(t,n.i)],t);}
for(let t of V){let h;if(!tree){h=0;for(let i=0;i<k;i++){h+=digit(t,i)*powers[i];s.queries++;s.total+=cost[i];}}else h=evalTree(tree,t);if(h!==t)s.wrong++;}
if(s.wrong||tree&&s.total!==tree.T)throw Error("invalid tree");
return s;
}
let datasets=[];
const spaces=[["cold","cold"],["expanded","warm3"]];
for(let [split,missing] of [["stress",[1,2,4,7,11,14]],["heldout",[2,3,8,12,15]]])for(let [name,key] of spaces){
 let mask=65535;for(let i of missing)mask^=1<<i;let G=new Map();
 for(let h=0;h<65536;h++)if(prior.tables[key][h]!=="."){let obs=h&mask,z=missing.reduce((s,i,j)=>s|((h>>i&1)<<j),0);if(!G.has(obs))G.set(obs,[]);G.get(obs).push(z);}
 datasets.push({name:split+"_"+name,k:missing.length,base:2,cost:missing.map(i=>1+i%5),groups:[...G].map(([id,v])=>({id,v:v.sort((a,b)=>a-b)}))});
}
let full=Array.from({length:81},(_,i)=>i),ds=x=>Array.from({length:4},(_,i)=>Math.floor(x/3**i)%3),groups=[];
for(let j=0;j<6;j++){
 groups.push({id:"product"+j,v:full.filter(x=>{let a=ds(x);return j===0||a[j%4]!==j%3;})});
 groups.push({id:"parity"+j,v:full.filter(x=>ds(x).reduce((s,a)=>s+a,0)%3===j%3)});
 groups.push({id:"pairs"+j,v:full.filter(x=>{let [a,b,c,d]=ds(x);return (a+b)%3!==j%3&&(c+d)%3!==((j+1)%3);})});
 groups.push({id:"sparse"+j,v:full.filter(x=>!Array.from({length:j+1},(_,i)=>(i*17+j*13)%81).includes(x))});
 groups.push({id:"random"+j,v:full.filter(x=>{let h=Math.imul(x+1,0x9e3779b1)^Math.imul(j+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);return (h>>>0)%100<25+j*10;})});
}
datasets.push({name:"ternary_transfer",k:4,base:3,cost:[2,3,5,7],groups});
let result=[];
for(let D of datasets){let rows=[],totals=Object.fromEntries(methods.map(m=>[m,{splitTests:0,projectionTests:0,states:0,factors:0,products:0,failedFactorTests:0,queries:0,total:0,wrong:0}]));
for(let {id,v} of D.groups){let row={id,n:v.length,methods:{}};for(let method of methods){let s=solve(v,D.k,D.base,D.cost,method);row.methods[method]=s;for(let key of Object.keys(s))totals[method][key]+=s[key];}
if(["product","root","recursive"].some(m=>row.methods[m].total!==row.methods.dp.total))throw Error("factor optimality");
rows.push(row);}
let economics=[];for(let lambda of [.001,.01,.1,1])for(let reps of [1,10,100]){
let costs={};for(let m of methods)costs[m]=rows.reduce((a,row)=>{let s=row.methods[m];return a+lambda*(s.splitTests+s.projectionTests)+reps*s.total/row.n;},0);
economics.push({lambda,reps,costs,best:methods.reduce((a,m)=>costs[m]<costs[a]?m:a)});
}
result.push({name:D.name,k:D.k,base:D.base,cost:D.cost,groups:rows.length,targets:rows.reduce((s,r)=>s+r.n,0),totals,economics,rows});
}
return result;}

console.log(JSON.stringify(run(require('../cie-v01-6/results.json'))));