function lower(prior,ds,mixed,prev,primary){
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
let out=[];
for(let D of datasets){
 let k=D.k,powers=D.q.map((_,i)=>D.q.slice(0,i).reduce((a,b)=>a*b,1)),subsets=Array.from({length:1<<k},(_,m)=>{let coords=Array.from({length:k},(_,i)=>i).filter(i=>m>>i&1);return {m,coords,c:coords.reduce((s,i)=>s+D.cost[i],0)};}).sort((a,b)=>a.c-b.c||a.m-b.m);
 let P=primary.results.find(x=>x.name===D.name),lookup=new Map(P.rows.map(x=>[x[0],x])),rows=[],stats={groups:0,targets:0,weight:0,lower:0,forced:0,adaptive:0,fixed:0,tightAdaptive:0,tightFixed:0,improvesForced:0,seedCertified:0,projectionWork:0,subsetChecks:0,groupChecks:0,auditComparisons:0,actualTrainingHits:0,onlineHits:0,origins:{},maxGap:0};
 for(let row of D.rows){
 let [id,n]=row,V=D.G.get(id),p=lookup.get(id),w=V.map(D.w),W=w.reduce((a,b)=>a+b,0),dig=V.map(x=>powers.map((b,i)=>Math.floor(x/b)%D.q[i]));
 let projectionWork=n*k,subsetChecks=0,groupChecks=0,cert=Array(n).fill(null),remain=n;
 for(let s of subsets){subsetChecks++;let M=new Map();for(let j=0;j<n;j++){let z=0;for(let i of s.coords){z+=dig[j][i]*powers[i];projectionWork++;}let g=M.get(z);if(g)g.count++;else M.set(z,{j,count:1});}
 for(let g of M.values()){groupChecks++;if(g.count===1&&cert[g.j]===null){cert[g.j]=s;remain--;}}if(remain===0)break;}
 if(remain)throw Error("missing certificate");
 let B=0,audit=0;for(let j=0;j<n;j++){let s=cert[j];B+=w[j]*s.c;for(let z=0;z<n;z++)if(z!==j){let separates=false;for(let i of s.coords){audit++;if(dig[j][i]!==dig[z][i]){separates=true;break;}}if(!separates)throw Error("bad certificate");}}
 let fixed=p[3],adaptive=p[4],seed=p[5],forced=p[6];if(B<forced||B>adaptive||adaptive>fixed)throw Error("bound ordering");
 stats.groups++;stats.targets+=n;stats.weight+=W;stats.lower+=B;stats.forced+=forced;stats.adaptive+=adaptive;stats.fixed+=fixed;stats.tightAdaptive+=B===adaptive?1:0;stats.tightFixed+=B===fixed?1:0;stats.improvesForced+=B>forced?1:0;stats.seedCertified+=B===seed?1:0;stats.projectionWork+=projectionWork;stats.subsetChecks+=subsetChecks;stats.groupChecks+=groupChecks;stats.auditComparisons+=audit;stats.maxGap=Math.max(stats.maxGap,(adaptive-B)/W);
 if(p[11]){stats.origins[p[12]]=(stats.origins[p[12]]||0)+1;if(!D.name.startsWith("stress")&&p[12].startsWith("stress"))stats.actualTrainingHits++;else stats.onlineHits++;}
 rows.push([id,n,W,B,forced,adaptive,fixed,seed,projectionWork,subsetChecks,groupChecks,audit,cert.map(s=>s.m)]);
 }
 let scenarios=[];for(let lambda of [.001,.01])for(let R of [10,100]){let c={seed:0,certSeedFallback:0,all:0,adaptive:0};for(let row of rows){let p=lookup.get(row[0]),n=row[1],W=row[2],B=row[3],A=row[5],S=row[7],costCert=row[8]+row[9]+row[10],seedWork=p[14]+n*k+2;
 c.seed+=lambda*seedWork+R*S/W;c.certSeedFallback+=lambda*(seedWork+costCert+(B===S?0:p[8]+p[9]))+R*p[3]/W;c.all+=R*p[7]/W;c.adaptive+=lambda*p[19]+R*A/W;}
 let pr=prev.find(x=>x.lambda===lambda&&x.R===R)?.summaries.find(x=>x.name===D.name);if(pr)c.budgetedReset=pr.totals.reset.cost;scenarios.push({lambda,R,c});}
 out.push({name:D.name,stats,scenarios,rows});
}return out;}

const fs=require('fs');const ds=require('../cie-v01-8/summary.json').map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/../cie-v01-8/'+s.name+'.json','utf8'))}));const primary=require('./summary.json');for(let s of primary.results)s.rows=JSON.parse(fs.readFileSync(__dirname+'/'+s.name+'.json','utf8'));console.log(JSON.stringify(lower(require('../cie-v01-6/results.json'),ds,require('../cie-v01-9/mixed_results.json'),require('../cie-v01-9/summary.json'),primary)));