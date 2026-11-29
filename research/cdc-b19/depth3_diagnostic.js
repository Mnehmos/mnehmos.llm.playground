"use strict";
function depth3B19(targets){
 const ids=Array.from({length:169},(_,i)=>i),grid=ids.map(i=>[Math.floor(i/13),i%13]),mod=x=>(x%13+13)%13;
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const key=p=>p.g+":"+p.steps.map(s=>[s.o,s.s,s.r].join("")).join(".");
 const c={calls:0,thirdChecks:0,cacheHits:0,generated:0};
 function val(p,k){const [x,y]=grid[k];let z=ops[p.steps[0].o](x,y);c.calls++;for(let i=1;i<p.steps.length;i++){let s=p.steps[i],q=s.s?y:x;z=s.r?ops[s.o](q,z):ops[s.o](z,q);c.calls++}c.calls++;return G[p.g](z,x,y)}
 function edits(p){let a=[];for(let j=0;j<p.steps.length;j++)for(let o=0;o<6;o++)if(o!==p.steps[j].o)a.push({g:p.g,steps:p.steps.map((s,i)=>i===j?{...s,o}:s)});
 for(let g=0;g<6;g++)if(g!==p.g)a.push({g,steps:p.steps});
 for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)a.push({g:p.g,steps:[...p.steps,{o,s,r}]});c.generated+=a.length;return a}
 const rows=[];
 for(const t of targets.filter(x=>x.depth===3)){
 const obs=sh(ids,rng(t.seed)).slice(0,12),ord=sh(ids,rng(t.seed+190019)),cache=new Map(),m=p=>obs.reduce((s,k)=>s+(val(p,k)!==t.y[k]),0),am=m(t.a);
 const first=sh(edits(t.a),rng(t.seed+101)).map((p,i)=>({p,i,m:m(p)})).sort((a,b)=>a.m-b.m||a.i-b.i);
 let viable=[];
 for(let i=0;i<first.length;i++){let f=first[i];const second=sh(edits(f.p),rng(t.seed+303+2*17011+f.i*991)).map((p,j)=>({p,j,m:m(p)})).sort((a,b)=>a.m-b.m||a.j-b.j);
 for(let j=0;j<second.length;j++){let s=second[j],k=key(s.p),v;if(cache.has(k)){v=cache.get(k);c.cacheHits++}else{v=edits(s.p).some(q=>{c.thirdChecks++;return ord.every(k=>val(q,k)===t.y[k])});cache.set(k,v)}
 if(v)viable.push({firstRank:i+1,secondRank:j+1,firstMismatch:f.m,secondMismatch:s.m,first:key(f.p),second:k,strict:f.m<am&&s.m<f.m})}}
 rows.push({curriculum:t.curriculum,task:t.task,anchorMismatch:am,viableFirst:new Set(viable.map(x=>x.first)).size,viablePrefixes:viable.length,strict:viable.some(x=>x.strict),topFiveBoth:viable.some(x=>x.firstRank<=5&&x.secondRank<=5),bestFirstRank:Math.min(...viable.map(x=>x.firstRank)),bestSecondRank:Math.min(...viable.map(x=>x.secondRank)),viable})
 }
 return {cost:c,summary:{n:rows.length,strict:rows.filter(x=>x.strict).length,topFiveBoth:rows.filter(x=>x.topFiveBoth).length,firstTopFive:rows.filter(x=>x.bestFirstRank<=5).length,secondTopFive:rows.filter(x=>x.bestSecondRank<=5).length,meanFirstRank:rows.reduce((s,x)=>s+x.bestFirstRank,0)/rows.length,meanViablePrefixes:rows.reduce((s,x)=>s+x.viablePrefixes,0)/rows.length},rows}
}
console.log(JSON.stringify(depth3B19(require("./targets.json")),null,2));
