function audit(origins){
const A=[0xaaaa,0xcccc,0xf0f0,0xff00], [a,b,c,d]=A,p=a^b,q=c&d,r=a|c,u=p^c,v=q&b,w=r^d,F=[p,q,r,u,v,w,u|d,v^a,w&b,(a&d)^(b|c)];
const sentinel=255;
function build(leaves){
 let cost=new Uint8Array(65536).fill(sentinel), L=[...new Set(leaves)].sort((a,b)=>a-b), levels=[L],wit=new Map(),attempts=0;
 for(let m of L){cost[m]=0;wit.set(m,null);}
 for(let n=1;n<=6;n++){let next=[];for(let i=0;i<n;i++){let j=n-1-i;if(i>j)continue;for(let x of levels[i])for(let y of levels[j]){if(i===j&&x>y)continue;let out=[x&y,x|y,x^y];attempts+=3;for(let op=0;op<3;op++){let m=out[op];if(cost[m]===sentinel){cost[m]=n;wit.set(m,[x,y,op]);next.push(m);}}}}levels.push(next.sort((a,b)=>a-b));}
 function ev(m,x){let w=wit.get(m);if(!w)return m>>x&1;let [l,r,op]=w,lv=ev(l,x),rv=ev(r,x);return op===0?lv&rv:op===1?lv|rv:lv^rv;}
 let checks=0;for(let m of wit.keys())for(let x=0;x<16;x++){if(ev(m,x)!==(m>>x&1))throw Error("witness mismatch");checks++;}
 return {cost,levels,attempts,checks,wit,leaves:L};
}
let cold=build(A),targets=cold.levels.flat(), summaries=[],tables={cold:Array.from(cold.cost).map(x=>x===255?".":String(x)).join("")};
let coldSum=targets.reduce((s,m)=>s+cold.cost[m],0);
function groups(leaves){let map=new Map();for(let x=0;x<16;x++){let k=leaves.reduce((v,f,i)=>v|((f>>x&1)<<i),0);if(!map.has(k))map.set(k,[]);map.get(k).push(x);}return [...map.values()];}
function sufficient(m,g){return g.every(xs=>xs.every(x=>(m>>x&1)===(m>>xs[0]&1)));}
function classify(T,O){let map=new Map();for(let m of T.wit.keys()){let sig=m&O.support;let row=map.get(sig);if(!row){map.set(sig,{n:1,best:m});continue;}row.n++;if(T.cost[m]<T.cost[row.best]||T.cost[m]===T.cost[row.best]&&m<row.best)row.best=m;}
 let unique=0,correct=0,wrong=0,ambiguous=0;for(let m of targets){let row=map.get(m&O.support);if(!row)throw Error("cold target absent");if(row.n===1){if(row.best!==m)throw Error("false unique");unique++;}else ambiguous++;if(row.best===m)correct++;else wrong++;}return {origin:O.id,unique,ambiguous,correct,wrong,classes:map.size};}
for(let k of [3,6,8]){
 let prefix=F.slice(0,k),g=groups(prefix),only=build(prefix),warm=build([...A,...prefix]);
 let sufficientCount=0,unreachable=0,available=0,insufficient=0,onlyImproved=0,onlyWorse=0,onlySame=0,improved=0,same=0,saved=0,novelImproved=0,novelSavings=0,maxSave=0,examples=[],onlySum=0,onlyColdSum=0,unreachableExamples=[];
 for(let m of targets){let s=sufficient(m,g),oc=only.cost[m],wc=warm.cost[m],cc=cold.cost[m];
 if(s)sufficientCount++;else insufficient++;
 if(oc===sentinel){if(s){unreachable++;if(unreachableExamples.length<8)unreachableExamples.push(m);}}else{if(!s)throw Error("insufficient computed");available++;onlySum+=oc;onlyColdSum+=cc;if(oc<cc)onlyImproved++;else if(oc>cc)onlyWorse++;else onlySame++;}
 if(wc>cc)throw Error("augmentation regression");let delta=cc-wc;saved+=delta;if(delta){improved++;if(!prefix.includes(m)){novelImproved++;novelSavings+=delta;}if(delta>maxSave){maxSave=delta;examples=[];}if(delta===maxSave&&examples.length<8)examples.push({m,cold:cc,warm:wc});}else same++;
 }
 let extra=warm.attempts-cold.attempts, cacheBuild=prefix.reduce((s,m)=>s+cold.cost[m],0), novelCount=targets.filter(m=>!prefix.includes(m)).length;
 summaries.push({k,classes:g.length,prefix,only:{levels:only.levels.map(x=>x.length),attempts:only.attempts,checks:only.checks,sufficientCount,insufficient,available,unreachable,unreachableExamples,onlyImproved,onlySame,onlyWorse,onlySum,onlyColdSum},warm:{levels:warm.levels.map(x=>x.length),attempts:warm.attempts,checks:warm.checks,improved,same,saved,coldSum,warmSum:coldSum-saved,novelCount,novelImproved,novelSavings,maxSave,examples,extraBuild:extra,cacheBuild,cyclesBreakEvenIfColdNotBuilt:saved?Math.max(0,Math.ceil(extra/saved)):null,cyclesBreakEvenIfColdSunk:saved?Math.ceil(warm.attempts/saved):null,novelCyclesBreakEvenIfColdSunk:novelSavings?Math.ceil(warm.attempts/novelSavings):null,observations:origins.map(o=>classify(warm,o))}});
 tables["only"+k]=Array.from(only.cost).map(x=>x===255?".":String(x)).join("");tables["warm"+k]=Array.from(warm.cost).map(x=>x===255?".":String(x)).join("");
}
return {cold:{levels:cold.levels.map(x=>x.length),attempts:cold.attempts,checks:cold.checks,coldSum,observations:origins.map(o=>classify(cold,o))},summaries,tables};}

console.log(JSON.stringify(audit(require('./inputs.json'))));