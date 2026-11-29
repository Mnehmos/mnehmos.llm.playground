function run(seed){
let s=seed;const rnd=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;
let triples=[];for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)for(let k=j+1;k<6;k++)triples.push([i,j,k]);
const idx=(x,t)=>t.reduce((v,b,i)=>v|(((x>>b)&1)<<i),0),comp=t=>[0,1,2,3,4,5].filter(x=>!t.includes(x)), key=t=>t.join('');
const parity=x=>((x&1)^((x>>1)&1)^((x>>2)&1)),major=x=>((x&1)+((x>>1)&1)+((x>>2)&1)>=2?1:0);
let train=[],held=[];for(let k=0;k<24;k++){let t=triples[rnd()%20],u=comp(t),p=(rnd()>>>16)&1?parity:major,q=(rnd()>>>16)&1?parity:major,b=u[rnd()%3];train.push(Array.from({length:64},(_,x)=>p(idx(x,t))^((x>>b)&1)));held.push(Array.from({length:64},(_,x)=>p(idx(x,t))^q(idx(x,u))))}
let counts=new Map(),extract=0;
for(let y of train)for(let t of triples){let u=comp(t),v=Array(8).fill(0);for(let x=0;x<64;x++){extract++;v[idx(x,t)]|=y[x]<<idx(x,u)}let distinct=new Set(v);if(distinct.size===2){let mask=v.reduce((m,z,i)=>m|((z!==v[0]?1:0)<<i),0),k=key(t)+':'+mask;counts.set(k,(counts.get(k)||0)+1)}}
let out={seed,extract,all:counts.size,repeated:[...counts.values()].filter(n=>n>=2).length,policies:{}};
for(let name of ['raw','full','repeat','exhaustive']){let tasks=[];for(let y of held){let attempts=0,rows=0,found=null;function masks(t){if(name==='exhaustive')return Array.from({length:127},(_,i)=>2*(i+1));return [...counts].filter(([k,n])=>k.startsWith(key(t)+':')&&(name==='full'||n>=2)).map(([k])=>+k.split(':')[1])}
if(name!=='raw')outer:for(let t of triples){let u=comp(t);if(key(t)>key(u))continue;for(let a of masks(t))for(let b of masks(u)){attempts++;let table=Array(4).fill(-1),ok=true;for(let x=0;x<64;x++){rows++;let z=((a>>idx(x,t))&1)|(((b>>idx(x,u))&1)<<1);if(table[z]>=0&&table[z]!==y[x]){ok=false;break}table[z]=y[x]}if(ok){found={t,u,a,b,table};break outer}}}
let errors=0;for(let x=0;x<64;x++){let v=found?found.table[((found.a>>idx(x,found.t))&1)|(((found.b>>idx(x,found.u))&1)<<1)]:y[x];if(v!==y[x])errors++}tasks.push({attempts,rows,found,errors})}out.policies[name]=tasks}return out}
if(typeof module!=='undefined')module.exports={run};