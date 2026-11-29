function study(prior,ds,mixed,prev){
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
const cache=new Map(),gcd=(a,b)=>b?gcd(b,a%b):Math.abs(a);
let results=[];
for(let D of datasets){
 let k=D.k,N=1<<k,full=N-1,rank=Array.from({length:k},(_,i)=>i).sort((a,b)=>D.cost[a]-D.cost[b]||a-b),c=rank.map(i=>D.cost[i]),powers=D.q.map((_,i)=>D.q.slice(0,i).reduce((a,b)=>a*b,1));
 let totals={groups:0,targets:0,profileWork:0,dpWork:0,keyWork:0,cacheDpWork:0,hits:0,trainingHits:0,newHits:0,boundWork:0,boundMatches:0,boundHybridWork:0,exhaustiveOrders:0,exhaustiveEdges:0,verification:0,adaptiveGapGroups:0,adaptiveGap:0,weight:0,fixedT:0,adaptiveT:0,seedT:0,allT:0,wrong:0,nearTransferChecks:0,nearTransferMaxGap:0,nearTransferMaxBound:0};
 let rows=[],economics=[];const training=D.name.startsWith("stress"),before=new Set(cache.keys());
 for(let row of D.rows){
 let [id,n]=row,V=D.G.get(id);if(V.length!==n)throw Error("group count");let w=V.map(D.w),W=w.reduce((a,b)=>a+b,0),dig=V.map(x=>rank.map(i=>Math.floor(x/powers[i])%D.q[i])),pos=rank.map(i=>powers[i]);
 let E=Array.from({length:N},()=>Array(k).fill(0)),profileWork=n*k,keys=Array.from({length:n},()=>new Int32Array(N));
 // Projection keys are raw-coordinate encoded digits, hence collision-free on any subset.
 for(let j=0;j<n;j++)for(let S=1;S<N;S++){let bit=S&-S,i=31-Math.clz32(bit);keys[j][S]=keys[j][S^bit]+dig[j][i]*pos[i];profileWork++;}
 for(let S=0;S<full;S++){
 let groups=new Map();for(let j=0;j<n;j++){let key=keys[j][S],g=groups.get(key);if(!g){g={j,w:0,var:0};groups.set(key,g);}g.w+=w[j];profileWork++;
 for(let i=0;i<k;i++)if(!(S>>i&1)){profileWork++;if(dig[j][i]!==dig[g.j][i])g.var|=1<<i;}}
 for(let g of groups.values())for(let i=0;i<k;i++)if(!(S>>i&1)){profileWork++;if(g.var>>i&1)E[S][i]+=g.w*c[i];}
 }
 function dp(){let v=new Array(N).fill(Infinity),choice=new Int8Array(N),work=0;v[full]=0;
 for(let S=full-1;S>=0;S--)for(let i=0;i<k;i++)if(!(S>>i&1)){work++;let x=E[S][i]+v[S|1<<i];if(x<v[S]){v[S]=x;choice[S]=i;}}
 let order=[],S=0;while(S!==full){let i=choice[S];order.push(i);S|=1<<i;}return {T:v[0],order,work};}
 let opt=dp(),edges=[];for(let S=0;S<full;S++)for(let i=0;i<k;i++)if(!(S>>i&1))edges.push(E[S][i]);
 let divisor=edges.reduce(gcd,W),key=k+"|"+W/divisor+"|"+edges.map(x=>x/divisor).join(","),keyWork=2*edges.length+2;
 let hit=cache.has(key),cacheEntry=hit?cache.get(key):{order:opt.order,normalizedT:opt.T/divisor,origin:D.name};
 if(hit){if(cacheEntry.normalizedT*divisor!==opt.T)throw Error("cache value mismatch");totals.hits++;if(before.has(key))totals.trainingHits++;else totals.newHits++;}else cache.set(key,cacheEntry);
 function evalOrder(order){let T=0,S=0;for(let i of order){T+=E[S][i];S|=1<<i;}return T;}
 if(evalOrder(cacheEntry.order)!==opt.T)throw Error("cache order mismatch");
 if(k<=4){let min=Infinity;function perm(order,left){if(!left.length){min=Math.min(min,evalOrder(order));totals.exhaustiveOrders++;totals.exhaustiveEdges+=k;return;}for(let i of left)perm([...order,i],left.filter(j=>j!==i));}perm([],Array.from({length:k},(_,i)=>i));if(min!==opt.T)throw Error("exhaustive order mismatch");}
 // Independent path replay using partitions in rank order, weighted cost and terminal identities.
 let verify=0,actual=0;function replay(js,t){if(js.length===1)return;let i=cacheEntry.order[t],M=new Map();for(let j of js){let x=dig[j][i];if(!M.has(x))M.set(x,[]);M.get(x).push(j);}
 if(M.size>1){for(let j of js){actual+=w[j]*c[i];verify++;}}
 for(let g of M.values())replay(g,t+1);}
 replay(Array.from({length:n},(_,i)=>i),0);if(actual!==opt.T)throw Error("replay cost mismatch");
 // Cheaper independent forced-line lower bound + seed replay, charged per projection or candidate inspection.
 let B=0,boundWork=n*k;for(let i=0;i<k;i++){let M=new Map();for(let j=0;j<n;j++){let x=V[j]-dig[j][i]*pos[i];M.set(x,(M.get(x)||0)+1);boundWork++;}
 for(let j=0;j<n;j++){let x=V[j]-dig[j][i]*pos[i];boundWork++;if(M.get(x)>1)B+=w[j]*c[i];}}
 let seedWork=0,seedT=0;function seedRec(js,i){if(js.length===1)return;let M=new Map();for(let j of js){let x=dig[j][i];if(!M.has(x))M.set(x,[]);M.get(x).push(j);seedWork++;}if(M.size>1)for(let j of js)seedT+=w[j]*c[i];for(let g of M.values())seedRec(g,i+1);}
 seedRec(Array.from({length:n},(_,i)=>i),0);if(B>opt.T||seedT!==evalOrder(Array.from({length:k},(_,i)=>i)))throw Error("bad bound or seed");
 let boundMatch=B===seedT;if(boundMatch){if(seedT!==opt.T)throw Error("bound optimality");totals.boundMatches++;}
 let adaptive=D.name.startsWith("mixed")?row[2]:row[18],adaptiveWork=D.name.startsWith("mixed")?row[3]:row[11];if(opt.T<adaptive)throw Error("beats adaptive");
 if(opt.T>adaptive)totals.adaptiveGapGroups++;
 let allT=W*c.reduce((a,b)=>a+b,0),hybridWork=boundWork+seedWork+2+(boundMatch?0:profileWork+opt.work);
 totals.groups++;totals.targets+=n;totals.profileWork+=profileWork;totals.dpWork+=opt.work;totals.keyWork+=keyWork;totals.cacheDpWork+=hit?0:opt.work;totals.boundWork+=boundWork+seedWork;totals.boundHybridWork+=hybridWork;totals.verification+=verify;totals.adaptiveGap+=opt.T-adaptive;totals.weight+=W;totals.fixedT+=opt.T;totals.adaptiveT+=adaptive;totals.seedT+=seedT;totals.allT+=allT;
 // Approximate transport diagnostic: compare against preceding profile of same dimension, no nearest-neighbor search.
 let prevEntry=last[k];if(prevEntry){let gap=0,S=0;for(let i of prevEntry.order){gap+=E[S][i];S|=1<<i;}gap-=opt.T;
 let M=Array(k).fill(0);for(let S=0;S<full;S++){let l=S.toString(2).replace(/0/g,"").length;for(let i=0;i<k;i++)if(!(S>>i&1))M[l]=Math.max(M[l],Math.abs(E[S][i]/W-prevEntry.E[S][i]/prevEntry.W));}
 let bound=2*M.reduce((a,b)=>a+b,0);if(gap/W>bound+1e-9)throw Error("transport deviation bound");totals.nearTransferChecks++;totals.nearTransferMaxGap=Math.max(totals.nearTransferMaxGap,gap/W);totals.nearTransferMaxBound=Math.max(totals.nearTransferMaxBound,bound);}
 last[k]={E,W,order:opt.order};
 rows.push([id,n,W,opt.T,adaptive,seedT,B,allT,profileWork,opt.work,keyWork,hit?1:0,cacheEntry.origin,boundWork,seedWork,boundMatch?1:0,hybridWork,verify,opt.order.join(""),adaptiveWork]);
 }
 for(let lambda of [.001,.01])for(let R of [10,100]){
 let cost={all:0,adaptive:0,fixed:0,cached:0,boundHybrid:0,seed:0};for(let z of rows){let [id,n,W,T,A,seed,B,all,prof,dp,key,hit,origin,bw,sw,bm,hw,verify,order,aw]=z;cost.all+=R*all/W;cost.adaptive+=lambda*aw+R*A/W;cost.fixed+=lambda*(prof+dp)+R*T/W;cost.cached+=lambda*(prof+key+(hit?0:dp))+R*T/W;cost.boundHybrid+=lambda*hw+R*T/W;cost.seed+=lambda*sw+R*seed/W;}
 let prevEntry=prev.find(x=>x.lambda===lambda&&x.R===R)?.summaries.find(x=>x.name===D.name);if(prevEntry)cost.budgetedReset=prevEntry.totals.reset.cost;
 economics.push({lambda,R,cost});}
 results.push({name:D.name,k,training,totals,economics,rows});
}
return {results,cacheSize:cache.size};
}
const last={};

const fs=require('fs');const ds=require('../cie-v01-8/summary.json').map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/../cie-v01-8/'+s.name+'.json','utf8'))}));console.log(JSON.stringify(study(require('../cie-v01-6/results.json'),ds,require('../cie-v01-9/mixed_results.json'),require('../cie-v01-9/summary.json'))));