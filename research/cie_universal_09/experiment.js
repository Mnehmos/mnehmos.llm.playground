function run(){
const grid=a=>a.flatMap(x=>a.map(y=>[x,y])),cal=grid([-2,-1,0,1,2]),exam=grid([-3,3,4]),ops=[(a,b)=>a+b,(a,b)=>a-b,(a,b)=>a*b],term=[(x,y)=>x,(x,y)=>y,()=>1,()=>2], P=[],seen=new Set();
function add(f){let v=cal.map(z=>f(...z)),key=v.join(',');if(!seen.has(key)){seen.add(key);P.push({f,v,e:exam.map(z=>f(...z))});}}
term.forEach(add);for(const a of term)for(const b of term)for(const op of ops)add((x,y)=>op(a(x,y),b(x,y)));
const plus=P.findIndex(p=>p.v.every((v,i)=>v===cal[i][0]+cal[i][1])),minus=P.findIndex(p=>p.v.every((v,i)=>v===cal[i][0]-cal[i][1]));
let rows=[];
for(const mode of ['fresh','cache','oracle'])for(const family of ['shared','unrelated','outside']){
let trials=0,qualified=0,checks=0,examChecks=0,cacheTotal=0,generated=0,byStage=Array(8).fill(0),falsePass=0;
for(let seed=0;seed<32;seed++){let cache=[],s=seed+1;const rand=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s%P.length};let latent=seed%2?plus:minus;
for(let t=0;t<8;t++){let a=family==='shared'?latent:rand(),b=rand(),o=family==='shared'?2:t%3;
let target=family==='outside'?((x,y)=>x**7):((x,y)=>ops[o](P[a].f(x,y),P[b].f(x,y))),v=cal.map(z=>target(...z)),e=exam.map(z=>target(...z));trials++;generated+=mode==='fresh'||t===0?52:0;
let order=Array.from({length:P.length},(_,i)=>i);if(mode==='cache')order=[...cache,...order.filter(i=>!cache.includes(i))];if(mode==='oracle')order=[...new Set([a,b,...order])];
let match=null;
outer:for(const i of order)for(const j of order)for(let k=0;k<3;k++){checks++;byStage[t]++;if(v.every((z,n)=>z===ops[k](P[i].v[n],P[j].v[n]))){match=[i,j,k];break outer;}}
if(match){let [i,j,k]=match;examChecks+=9;if(e.every((z,n)=>z===ops[k](P[i].e[n],P[j].e[n]))){qualified++;if(mode==='cache')cache=[...new Set([i,j,...cache])];}else falsePass++;}
}cacheTotal+=cache.length;
}rows.push({mode,family,trials,qualified,checks,examChecks,cacheTotal,generated,byStage,falsePass,primitives:P.length});}return rows;
}
console.log(JSON.stringify(run(),null,2));