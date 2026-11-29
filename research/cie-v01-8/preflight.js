function preflight(datasets,prior){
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
let out=[];
for(let D of datasets){
 let G=groups(D),totalCost=D.cost.reduce((s,x)=>s+x,0),universe=D.base**D.k,subsets=Array.from({length:2**D.k},(_,m)=>{let coords=Array.from({length:D.k},(_,i)=>i).filter(i=>m>>i&1);return {m,coords,c:coords.reduce((s,i)=>s+D.cost[i],0)};}).sort((a,b)=>a.c-b.c||a.m-b.m),stat=[],inspections=0,checks=0,cardRejects=0,skipFull=0;
 for(let row of D.rows){let [id,n]=row,V=G.get(id);if(V.length!==n)throw Error("group mismatch");let chosen=null,I=0,rejected=0;
 for(let {m,coords,c} of subsets){if(D.base**coords.length<n){rejected++;continue;}if(coords.length===D.k){chosen={m,coords,c};skipFull++;break;}let set=new Set();for(let x of V){let key=0;for(let i of coords){key+=Math.floor(x/D.base**i)%D.base*D.base**i;I++;}set.add(key);}if(set.size===n){chosen={m,coords,c};break;}}
 if(!chosen)throw Error("no static plan");
 let decode=new Map();for(let t of V){let z=chosen.coords.reduce((s,i)=>s+Math.floor(t/D.base**i)%D.base*D.base**i,0);if(decode.has(z))throw Error("collision");decode.set(z,t);}for(let t of V){let z=chosen.coords.reduce((s,i)=>s+Math.floor(t/D.base**i)%D.base*D.base**i,0);if(decode.get(z)!==t)throw Error("static decode");checks++;}
 if(chosen.c*n<row[2+9+7])throw Error("static beats optimal DP");inspections+=I;cardRejects+=rejected;stat.push([id,chosen.m,chosen.c,I,rejected]);}
 let scenarios=[];
 for(let L of [1,10,100,1000])for(let R of [1,10,100]){let lambda=L/1000,all=0,dp=0,screen=0,staticCost=0,screened=0,hybrid=0,screenStatic=0,lookup=0;
 for(let j=0;j<D.rows.length;j++){let row=D.rows[j],n=row[1],A=R*totalCost,B=lambda*row[11]+R*row[18]/n;let e=universe-n,u=Math.min(n,Math.floor(e/(D.base-1))),cert=n>1&&L*n*n*D.k>=1000*R*totalCost*u;
 if(cert){screened++;for(let i=1;i<=4;i++){let off=2+i*9,c=lambda*(row[off]+row[off+1])+R*row[off+7]/n;if(c+1e-8<A)throw Error("false economic certificate");}}
 let C=lambda*stat[j][3]+R*stat[j][2];all+=A;dp+=B;staticCost+=C;screen+=cert?A:B;screenStatic+=cert&&u===0?A:C;lookup+=lambda;
 }scenarios.push({lambda,R,screened,all,dp,static:staticCost,screen:screen+lookup,screenStatic:screenStatic+lookup,lookup});}
 out.push({name:D.name,groups:D.rows.length,inspections,checks,cardRejects,skipFull,staticTotal:stat.reduce((s,x,j)=>s+x[2]*D.rows[j][1],0),scenarios,stat});
}
return out;}

const fs=require('fs');const datasets=require('./summary.json').map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/'+s.name+'.json','utf8'))}));console.log(JSON.stringify(preflight(datasets,require('../cie-v01-6/results.json'))));