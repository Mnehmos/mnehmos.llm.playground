function study(prior,ds,mixed,prev,scope){
function groups(D){
 if(D.base===2){let missing=D.name.startsWith("stress")?[1,2,4,7,11,14]:[2,3,8,12,15],mask=65535;for(let i of missing)mask^=1<<i;let G=new Map(),table=prior.tables[D.name.endsWith("_cold")?"cold":"warm3"];for(let h=0;h<65536;h++)if(table[h]!=="."){let obs=h&mask,z=missing.reduce((s,i,j)=>s|((h>>i&1)<<j),0);if(!G.has(obs))G.set(obs,[]);G.get(obs).push(z);}return G;}
 let full=Array.from({length:81},(_,i)=>i),ds=x=>Array.from({length:4},(_,i)=>Math.floor(x/3**i)%3),G=new Map();
 for(let j=0;j<6;j++){
 G.set("product"+j,full.filter(x=>{let a=ds(x);return j===0||a[j%4]!==j%3;}));
 G.set("parity"+j,full.filter(x=>ds(x).reduce((s,a)=>s+a,0)%3===j%3));
 G.set("pairs"+j,full.filter(x=>{let [a,b,c,d]=ds(x);return (a+b)%3!==j%3&&(c+d)%3!==((j+1)%3);}));
 G.set("sparse"+j,full.filter(x=>!Array.from({length:j+1},(_,i)=>(i*17+j*13)%81).includes(x)));
 G.set("random"+j,full.filter(x=>{let h=Math.imul(x+1,0x9e3779b1)^Math.imul(j+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);return (h>>>0)%100<25+j*10;}));}return G;
}
const datasets=ds.map(D=>({...D,q:Array(D.k).fill(D.base),G:groups(D),w:x=>1}));
const q=[2,3,4,5],p=[1,2,6,24],all=Array.from({length:120},(_,i)=>i),digit=(x,i)=>Math.floor(x/p[i])%q[i],digits=x=>q.map((_,i)=>digit(x,i)),G=new Map();
for(let j=0;j<6;j++){
 G.set("product"+j,all.filter(x=>j===0||digit(x,j%4)!==j%q[j%4]));
 G.set("modular"+j,all.filter(x=>digits(x).reduce((a,b)=>a+b,0)%3===j%3));
 G.set("pairs"+j,all.filter(x=>{let [a,b,d,e]=digits(x);return (a+b)%3!==j%3&&(d+e)%4!==(j+1)%4;}));
 G.set("sparse"+j,all.filter(x=>!Array.from({length:j+1},(_,i)=>(i*17+j*13)%120).includes(x)));
 G.set("random"+j,all.filter(x=>{let h=Math.imul(x+1,0x9e3779b1)^Math.imul(j+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);return (h>>>0)%100<25+j*10;}));}
for(let priorName of ["uniform","skew"]){let m=mixed.find(x=>x.prior===priorName);datasets.push({name:"mixed_"+priorName,k:4,q,cost:[2,3,5,7],G,w:priorName==="uniform"?x=>1:x=>1+((x*13+7)%19)**2,rows:m.rows.map(x=>[x.id,x.n,x.dp.T,x.dp.tests])});}

function hash(x){x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return (x^(x>>>16))>>>0;}
if(scope==="new"||scope==="all")for(let k=5;k<=8;k++)for(let rep=0;rep<3;rep++)for(let family of ["pairs","nearfull","modular","latent"]){
 let q=Array.from({length:k},(_,i)=>2+(i+k+rep)%2),p=q.map((_,i)=>q.slice(0,i).reduce((a,b)=>a*b,1)),N=q.reduce((a,b)=>a*b,1),cost=q.map((_,i)=>1+(i*3+rep*2+k)%7);
 let id=family+"_"+k+"_"+rep,seed=k*1000+rep*100+["pairs","nearfull","modular","latent"].indexOf(family)*11,V=[];
 for(let x=0;x<N;x++){let a=q.map((v,i)=>Math.floor(x/p[i])%v),h=hash(x+seed);
 let ok=family==="pairs"?a.every((v,i)=>i%2===0||((a[i-1]+v+rep)%3!==0)):family==="nearfull"?h%100>=2+rep*3:family==="modular"?a.reduce((s,v,i)=>s+(i+1)*v,0)%3===rep%3:((a[k-1]===((a[0]*a[1]+a[2]+rep)%q[k-1]))&&h%100<65);
 if(ok)V.push(x);}
 if(!V.length)throw Error("empty");
 datasets.push({name:id,k,q,cost,G:new Map([[id,V]]),w:rep%2?x=>1+hash(x+seed*7)%100:x=>1,rows:[[id,V.length]],novel:true});}
const filtered=datasets.filter(D=>scope==="all"||scope==="new"&&D.novel||scope==="stress"&&D.name.startsWith("stress")||scope==="heldout"&&D.name.startsWith("heldout")||scope==="mixed"&&/^(mixed|ternary)/.test(D.name));
let output=[];
for(let D of filtered){
 let k=D.k,N=1<<k,full=N-1,rank=Array.from({length:k},(_,i)=>i).sort((a,b)=>D.cost[a]-D.cost[b]||a-b),c=rank.map(i=>D.cost[i]),rad=rank.map(i=>D.q[i]),powers=D.q.map((_,i)=>D.q.slice(0,i).reduce((a,b)=>a*b,1)),pos=rank.map(i=>powers[i]),universe=D.q.reduce((a,b)=>a*b,1),rows=[];
 for(let row of D.rows){
 let [id,n]=row,V=D.G.get(id);if(V.length!==n)throw Error("group mismatch");
 let w=V.map(D.w),W=w.reduce((a,b)=>a+b,0),maxW=Math.max(...w),dig=V.map(x=>rank.map(i=>Math.floor(x/powers[i])%D.q[i])),setup=n*k+n+2;
 let root=[{js:Array.from({length:n},(_,i)=>i),w:W}];
 function split(P,i){let cells=[],T=0,work=0;for(let g of P){let M=new Map();for(let j of g.js){let v=dig[j][i],h=M.get(v);if(!h){h={js:[],w:0};M.set(v,h);}h.js.push(j);h.w+=w[j];work++;}if(M.size>1)T+=g.w*c[i];for(let h of M.values()){cells.push(h);work++;}}return {cells,T,work};}
 function buildSeed(){let order=Array.from({length:k},(_,i)=>i),P=[root],E=[],T=0,work=0;for(let i of order){let s=split(P.at(-1),i);P.push(s.cells);E.push(s.T);T+=s.T;work+=s.work+1;}return {order,P,E,T,work:work+setup};}
 let seed=buildSeed(),A=W*c.reduce((a,b)=>a+b,0),edgeCount=k*2**(k-1),fullUpper=(2*n+2)*edgeCount+k*N;
 function exact(){let P=Array(N),E=Array.from({length:N},()=>Array(k).fill(0)),work=0;P[0]=root;
 for(let S=0;S<full;S++){if(!P[S])throw Error("missing partition");for(let i=0;i<k;i++)if(!(S>>i&1)){let z=split(P[S],i);work+=z.work+1;E[S][i]=z.T;if(!P[S|1<<i])P[S|1<<i]=z.cells;}}
 let v=Array(N).fill(Infinity),ch=new Int8Array(N);v[full]=0;
 for(let S=full-1;S>=0;S--)for(let i=0;i<k;i++)if(!(S>>i&1)){work++;let t=E[S][i]+v[S|1<<i];if(t<v[S]){v[S]=t;ch[S]=i;}}
 let order=[],S=0;while(S!==full){let i=ch[S];order.push(i);S|=1<<i;work++;}
 if(work>fullUpper)throw Error("upper");return {T:v[0],order,work};}
 let opt=exact();
 function cheap(){let B=0;for(let i=0;i<k;i++){let m=Math.min(n,Math.floor((universe-n)/(rad[i]-1)));B+=c[i]*(W-Math.min(W,m*maxW));}return Math.max(B,n>1?Math.min(...c)*W:0);}
 function forced(){let T=0,work=0;for(let i=0;i<k;i++){let M=new Map();for(let j=0;j<n;j++){let z=V[j]-dig[j][i]*pos[i];M.set(z,(M.get(z)||0)+1);work++;}for(let j=0;j<n;j++){if(M.get(V[j]-dig[j][i]*pos[i])>1)T+=w[j]*c[i];work++;}work++;}return {T,work};}
 let low=cheap(),B=forced();if(low>opt.T||B.T>opt.T)throw Error("invalid lower");
 function local(sweeps,L,R,alloc){
 let order=[...seed.order],P=[...seed.P],E=[...seed.E],T=seed.T,work=0,attempts=0,accepted=0,rounds=0,bound=alloc?low:0,cap=Infinity,forceUsed=0,escalate=0,stop="sweeps",meta=alloc?2*k+2:0;
 let trialUpper=4*n+4;
 if(alloc){cap=Math.floor(1000*R*(T-bound)/(2*W*L));if(B.work<=cap/4){work+=B.work;bound=Math.max(bound,B.T);forceUsed=1;cap=Math.min(cap,Math.max(work,Math.floor(1000*R*(T-bound)/(2*W*L))));}}
 function can(u){return !alloc||(work+u<=cap&&1000*R*(T-bound)>L*W*u);}
 outer:for(let sweep=0;sweep<sweeps;sweep++){
 if(!can(1)){stop="budget";break;}work++;rounds++;let changed=false;
 for(let j=0;j<k-1;j++){if(!can(trialUpper)){stop="budget";break outer;}let i=order[j],h=order[j+1],a=split(P[j],h),b=split(a.cells,i),delta=a.T+b.T-E[j]-E[j+1];work+=a.work+b.work+2;attempts++;
 if(delta<0){T+=delta;order[j]=h;order[j+1]=i;P[j+1]=a.cells;E[j]=a.T;E[j+1]=b.T;accepted++;changed=true;work+=2;}
 }if(!changed){stop="local";break;}}
 if(alloc&&can(fullUpper)){let f=exact();work+=f.work;T=f.T;order=f.order;escalate=1;stop="exact";}
 if(alloc&&work>cap)throw Error("budget");
 if(T<opt.T||T>seed.T||bound>opt.T)throw Error("policy invalid");
 return {T,order,work:seed.work+work+meta,extra:work,attempts,accepted,rounds,forceUsed,escalate,cap:alloc?cap:null,bound,stop};
 }
 let one=local(1,1,10,false),three=local(3,1,10,false);
 function audit(a){let weighted=0,visits=0;for(let j=0;j<n;j++){let v=Array.from({length:n},(_,i)=>i);for(let i of a.order){if(v.length===1)break;let varying=v.some(z=>dig[z][i]!==dig[j][i]);if(varying){weighted+=w[j]*c[i];visits++;v=v.filter(z=>dig[z][i]===dig[j][i]);}}if(v.length!==1||v[0]!==j)throw Error("bad path");}if(weighted!==a.T)throw Error("bad weighted cost");return visits;}
 // Independent path audit shares results for identical permutations.
 let verified=new Map();function verify(a){let key=a.order.join(",");if(!verified.has(key))verified.set(key,audit(a));return verified.get(key);}
 let base={all:{T:A,work:0},seed:{T:seed.T,work:seed.work,order:seed.order},one,three,exact:{T:opt.T,work:setup+opt.work,order:opt.order}};
 for(let a of Object.values(base))if(a.order)a.verify=verify(a);
 let cases=[];
 for(let L of [1,10])for(let R of [10,100]){let a=local(3,L,R,true);a.verify=verify(a);let cost={};for(let [m,z] of Object.entries({...base,alloc:a}))cost[m]=L*z.work/1000+R*z.T/W;
 cases.push({L,R,alloc:a,cost});}
 rows.push({id,n,W,cheap:low,forced:B.T,base,cases,uniqueAudits:verified.size,auditVisits:[...verified.values()].reduce((a,b)=>a+b,0)});
 }
 let sums=[];for(let L of [1,10])for(let R of [10,100]){let cost={},work={},exact=0,forceUsed=0,escalate=0,attempts=0,accepted=0,beatsSeed=0,loss=0;for(let row of rows){let z=row.cases.find(x=>x.L===L&&x.R===R);for(let [m,v] of Object.entries(z.cost)){cost[m]=(cost[m]||0)+v;work[m]=(work[m]||0)+(m==="alloc"?z.alloc.work:row.base[m].work);}exact+=z.alloc.T===row.base.exact.T?1:0;forceUsed+=z.alloc.forceUsed;escalate+=z.alloc.escalate;attempts+=z.alloc.attempts;accepted+=z.alloc.accepted;beatsSeed+=z.cost.alloc<z.cost.seed?1:0;loss+=z.cost.alloc>z.cost.seed?1:0;}sums.push({L,R,cost,work,exact,forceUsed,escalate,attempts,accepted,beatsSeed,loss});}
 output.push({name:D.name,k:D.k,novel:!!D.novel,groups:rows.length,targets:rows.reduce((s,z)=>s+z.n,0),auditVisits:rows.reduce((s,z)=>s+z.auditVisits,0),uniqueAuditPaths:rows.reduce((s,z)=>s+z.n*z.uniqueAudits,0),sums,rows});
}return output;}

const fs=require('fs');const scope=process.argv[2]||"all";const ds=require('../cie-v01-8/summary.json').filter(s=>scope==="all"||scope==="stress"&&s.name.startsWith("stress")||scope==="heldout"&&s.name.startsWith("heldout")||scope==="mixed"&&s.name==="ternary_transfer").map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/../cie-v01-8/'+s.name+'.json','utf8'))}));console.log(JSON.stringify(study(require('../cie-v01-6/results.json'),ds,require('../cie-v01-9/mixed_results.json'),require('../cie-v01-9/summary.json'),scope)));