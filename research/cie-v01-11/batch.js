function study(prior,ds,mixed,prev,primary){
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
const arms=[["batch",true,false,0,0,0],["batchForced",true,true,0,0,0],["batchApprox",true,false,1,0,0],["batchForcedApprox",true,true,1,0,0]];
let results=[];
for(let D of datasets){
 let k=D.k,N=1<<k,full=N-1,powers=D.q.map((_,i)=>D.q.slice(0,i).reduce((a,b)=>a*b,1)),rank=Array.from({length:k},(_,i)=>i).sort((a,b)=>D.cost[a]-D.cost[b]||a-b),c=rank.map(i=>D.cost[i]),pos=rank.map(i=>powers[i]),bits=Array.from({length:N},(_,m)=>Array.from({length:k},(_,i)=>i).filter(i=>m>>i&1)),P=new Map(primary.results.find(x=>x.name===D.name).rows.map(z=>[z[0],z]));
 let sums=Object.fromEntries(arms.map(a=>[a[0],{groups:0,targets:0,edge:0,dp:0,prop:0,forced:0,digit:0,lookup:0,work:0,reveals:0,rounds:0,exact:0,certExact:0,withinQuarter:0,economicStop:0,upper:0,lower:0,actualGap:0,certGap:0,verify:0,cost1:0,cost10:0,adopt1:0,adopt10:0,maxGap:0}]));
 let rows=[],baseline={fullWork:0,seedWork:0,seedCost1:0,seedCost10:0,fullCost1:0,fullCost10:0,all1:0};
 for(let [id,n] of D.rows){
 let V=D.G.get(id),w=V.map(D.w),W=w.reduce((a,b)=>a+b,0),dig=V.map(x=>rank.map(i=>Math.floor(x/powers[i])%D.q[i])),p=P.get(id),truth=p[3],seedTruth=p[5],all=W*c.reduce((a,b)=>a+b,0),row=[id,n,W,truth,seedTruth];
 let seedWork=p[14]+n*k+2;
 baseline.seedWork+=seedWork;baseline.fullWork+=p[8]+p[9];baseline.seedCost1+=.001*seedWork+10*seedTruth/W;baseline.seedCost10+=.01*seedWork+10*seedTruth/W;baseline.fullCost1+=.001*(p[8]+p[9])+10*truth/W;baseline.fullCost10+=.01*(p[8]+p[9])+10*truth/W;baseline.all1+=10*all/W;
 for(let [name,mono,forced,eps,L,R] of arms){
 let lo=Array.from({length:N},()=>Array(k).fill(0)),known=Array.from({length:N},()=>Array(k).fill(false)),s={edge:0,dp:0,prop:0,forced:0,digit:n*k,lookup:2,reveals:0,rounds:0,verify:0};
 let forcedTotal=0;if(forced)for(let i=0;i<k;i++){let map=new Map(),B=0;for(let j=0;j<n;j++){let key=V[j]-dig[j][i]*pos[i];map.set(key,(map.get(key)||0)+1);s.forced++;}for(let j=0;j<n;j++){s.forced++;if(map.get(V[j]-dig[j][i]*pos[i])>1)B+=w[j]*c[i];}for(let S=0;S<full;S++)if(!(S>>i&1)){lo[S][i]=B;s.forced++;}forcedTotal+=B;known[full^(1<<i)][i]=true;s.reveals++;let varying=false;for(let j=0;j<n;j++){s.forced++;if(dig[j][i]!==dig[0][i])varying=true;}lo[0][i]=varying?W*c[i]:0;known[0][i]=true;s.reveals++;}
 function reveal(S,i){if(known[S][i])return lo[S][i];let M=new Map(),cost=0;for(let j=0;j<n;j++){let key=0;for(let b of bits[S]){key+=dig[j][b]*pos[b];s.edge++;}s.edge++;let g=M.get(key);if(!g){g={v:dig[j][i],W:0,var:false};M.set(key,g);}else if(g.v!==dig[j][i])g.var=true;g.W+=w[j];}for(let g of M.values()){s.edge++;if(g.var)cost+=g.W*c[i];}if(cost<lo[S][i])throw Error("false lower");lo[S][i]=cost;known[S][i]=true;s.reveals++;
 if(mono){for(let T=S;;T=(T-1)&S){s.prop++;if(lo[T][i]<cost){if(known[T][i])throw Error("monotonicity");lo[T][i]=cost;}if(!T)break;}}
 return cost;}
 let order=Array.from({length:k},(_,i)=>i),S=0,U=0;for(let i of order){U+=reveal(S,i);S|=1<<i;}if(U!==seedTruth)throw Error("seed disagreement");
 let B=0,reason="";
 while(true){if(forced&&4*(U-forcedTotal)<=eps*W){B=forcedTotal;reason="direct";break;}s.rounds++;let v=Array(N).fill(Infinity),ch=new Int8Array(N);v[full]=0;for(let S=full-1;S>=0;S--)for(let i=0;i<k;i++)if(!(S>>i&1)){s.dp++;let t=lo[S][i]+v[S|1<<i];if(t<v[S]){v[S]=t;ch[S]=i;}}
 B=v[0];if(B>U)throw Error("lower > upper");if(4*(U-B)<=eps*W){reason="gap";break;}
 let path=[],unknown=[],S=0;while(S!==full){let i=ch[S];path.push(i);if(!known[S][i])unknown.push([S,i]);S|=1<<i;s.lookup++;}
 if(unknown.length===0){U=B;order=path;reason="gap";break;}
 for(let [T,i] of unknown)reveal(T,i);
 }
 if(B>truth||U<truth||U>seedTruth||4*(U-B)>eps*W)throw Error("certificate failed");
 // Replay all targets using partition splits, check weighted actual objective.
 let actual=0;function replay(js,t){if(js.length===1)return;if(t>=k)throw Error("bad terminal");let i=order[t],M=new Map();for(let j of js){let x=dig[j][i];if(!M.has(x))M.set(x,[]);M.get(x).push(j);}if(M.size>1)for(let j of js){actual+=w[j]*c[i];s.verify++;}for(let g of M.values())replay(g,t+1);}
 replay(Array.from({length:n},(_,i)=>i),0);if(actual!==U)throw Error("replay cost mismatch");
 let work=s.edge+s.dp+s.prop+s.forced+s.digit+s.lookup,t=sums[name];t.groups++;t.targets+=n;for(let f of Object.keys(s))t[f]+=s[f];t.work+=work;t.exact+=U===truth?1:0;t.certExact+=U===B?1:0;t.withinQuarter+=4*(U-truth)<=W?1:0;t.economicStop+=reason==="economic"?1:0;t.upper+=U;t.lower+=B;t.actualGap+=U-truth;t.certGap+=U-B;t.maxGap=Math.max(t.maxGap,(U-truth)/W);t.cost1+=.001*work+10*U/W;t.cost10+=.01*work+10*U/W;t.adopt1+=.001*work+10*U/W<.001*seedWork+10*seedTruth/W?1:0;t.adopt10+=.01*work+10*U/W<.01*seedWork+10*seedTruth/W?1:0;
 row.push([name,U,B,work,s.edge,s.dp,s.prop,s.forced,s.digit,s.lookup,s.reveals,s.rounds,s.verify,reason,order.join("")]);
 }
 rows.push(row);
 }
 results.push({name:D.name,k,baseline,sums,rows});
}
return results;}

const fs=require('fs');const ds=require('../cie-v01-8/summary.json').map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/../cie-v01-8/'+s.name+'.json','utf8'))}));const primary=require('../cie-v01-10/summary.json');for(let s of primary.results)s.rows=JSON.parse(fs.readFileSync(__dirname+'/../cie-v01-10/'+s.name+'.json','utf8'));console.log(JSON.stringify(study(require('../cie-v01-6/results.json'),ds,require('../cie-v01-9/mixed_results.json'),require('../cie-v01-9/summary.json'),primary)));