"use strict";
function auditB17(targets,rows){
 const N=169,ids=Array.from({length:N},(_,i)=>i),mod=x=>(x%13+13)%13,grid=ids.map(i=>[Math.floor(i/13),i%13]);
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 const H=[],T=[];
 for(let i=0;i<6;i++)H.push({i,j:-1,s:0,r:0});
 for(let i=0;i<6;i++)for(let j=0;j<6;j++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)H.push({i,j,s,r});
 for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)for(let g=0;g<6;g++)T.push({o,s,r,g});
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function decode(ch){const h=H[ch.h],steps=[{o:h.i,s:1,r:1}]; // first step special: use x,y
 if(h.j>=0)steps.push({o:h.j,s:h.s,r:h.r});if(ch.t>=0){const t=T[ch.t];steps.push({o:t.o,s:t.s,r:t.r})}return {steps,g:ch.t>=0?T[ch.t].g:ch.g}}
 function val(prog,k,c){const [x,y]=grid[k];let z=ops[prog.steps[0].o](x,y);if(c)c.calls++;for(let i=1;i<prog.steps.length;i++){const {o,s,r}=prog.steps[i],q=s?y:x;z=r?ops[o](q,z):ops[o](z,q);if(c)c.calls++}if(c)c.calls++;return G[prog.g](z,x,y)}
 function mutate(prog){const a=[];for(let g=0;g<6;g++)if(g!==prog.g)a.push({steps:prog.steps,g});for(let i=0;i<prog.steps.length;i++)for(let o=0;o<6;o++)if(o!==prog.steps[i].o)a.push({g:prog.g,steps:prog.steps.map((s,j)=>j===i?{...s,o}:s)});for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)a.push({g:prog.g,steps:[...prog.steps,{o,s,r}]});return a}
 let out=[],replay=0;
 for(const row of rows.filter(x=>x.mode==="persistent-counts"&&x.accepted)){
  const t=targets[row.curriculum*6+row.task],obs=sh(ids,rng(t.seed)).slice(0,12),remaining=ids.filter(k=>!obs.includes(k)),pool=sh(remaining,rng(t.seed+711113)).slice(0,48),terminal=remaining.filter(k=>!pool.includes(k)),prog=decode(row.chosen),exact=ids.every(k=>val(prog,k)===t.truth[k]);
  if(!obs.every(k=>val(prog,k)===t.truth[k])||exact!==row.exact)throw Error("replay mismatch");replay++;
  for(const mode of ["random","countermodel"]){
   let c={calls:0,generated:0,initialSurvivors:0,scoreComparisons:0,fallback:0},survivors=[],log=[],first=-1,available=pool.slice(),pred=new Map();
   if(mode==="countermodel"){
    const ms=mutate(prog);c.generated=ms.length;
    survivors=ms.filter(m=>obs.every(k=>val(m,k,c)===t.truth[k]));c.initialSurvivors=survivors.length;
    // cache predicted output of each surviving countermodel on audit pool only
    survivors=survivors.map(m=>pool.map(k=>val(m,k,c)));
    for(const k of pool)pred.set(k,val(prog,k,c));
   }
   for(let i=0;i<8;i++){
    let q=available[0];
    if(mode==="countermodel"){let best=0;for(const k of available){let idx=pool.indexOf(k),s=0;for(const a of survivors){c.scoreComparisons++;if(a[idx]!==pred.get(k))s++}if(s>best){best=s;q=k}}if(!best)c.fallback++}
    const expected=mode==="countermodel"?pred.get(q):val(prog,q,c),label=t.truth[q];log.push({q,expected,label});available=available.filter(k=>k!==q);
    if(expected!==label){first=i;break}
    if(mode==="countermodel")survivors=survivors.filter(a=>a[pool.indexOf(q)]===label)
   }
   out.push({curriculum:row.curriculum,task:row.task,kind:row.kind,mode,exact,terminalExact:terminal.every(k=>val(prog,k)===t.truth[k]),first,log,...c})
  }
 }
 let summary=[];
 for(const mode of ["random","countermodel"])for(const cap of [0,1,2,4,8]){
 const rr=out.filter(x=>x.mode===mode),pass=x=>x.first<0||x.first>=cap;
 summary.push({mode,cap,n:rr.length,trueRetained:rr.filter(x=>pass(x)&&x.exact).length,falseRetained:rr.filter(x=>pass(x)&&!x.exact).length,labels:rr.reduce((s,x)=>s+(x.first<0?cap:Math.min(cap,x.first+1)),0),terminalFalseRetained:rr.filter(x=>pass(x)&&!x.terminalExact).length,
 // full-eight work counters, not prefix-specific
 fullEightPrimitiveCalls:cap===8?rr.reduce((s,x)=>s+x.calls,0):null,fullEightScoreComparisons:cap===8?rr.reduce((s,x)=>s+x.scoreComparisons,0):null,generated:cap===8?rr.reduce((s,x)=>s+x.generated,0):null,initialSurvivors:cap===8?rr.reduce((s,x)=>s+x.initialSurvivors,0):null,fallback:cap===8?rr.reduce((s,x)=>s+x.fallback,0):null})
 }
 return {replay,summary,rows:out}
}
console.log(JSON.stringify(auditB17(require("./targets.json"),[0,400,800,1200,1600,2000].flatMap(i=>require("./rows_"+i+".json"))),null,2));
