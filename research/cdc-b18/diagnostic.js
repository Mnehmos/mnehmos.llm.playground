"use strict";
function diagnoseB18(targets,rows){
 const N=169,ids=Array.from({length:N},(_,i)=>i),grid=ids.map(i=>[Math.floor(i/13),i%13]),mod=x=>(x%13+13)%13;
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function val(p,k,c){const [x,y]=grid[k];let z=ops[p.steps[0].o](x,y);c.calls++;for(let i=1;i<p.steps.length;i++){const s=p.steps[i],q=s.s?y:x;z=s.r?ops[s.o](q,z):ops[s.o](z,q);c.calls++}c.calls++;return G[p.g](z,x,y)}
 function edits(p){const out=[];for(let j=0;j<p.steps.length;j++)for(let o=0;o<6;o++)if(o!==p.steps[j].o){const q={g:p.g,steps:p.steps.map(s=>({...s}))};q.steps[j].o=o;out.push(q)}
 for(let g=0;g<6;g++)if(g!==p.g)out.push({steps:p.steps,g});
 for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)out.push({g:p.g,steps:[...p.steps,{o,s,r}]});return out}
 const c={calls:0,childChecks:0},out=[];
 const index=new Map(rows.filter(x=>x.mode==="residual").map(x=>[x.curriculum*6+x.task,x]));
 for(const t of targets){
 const obs=sh(ids,rng(t.seed)).slice(0,12),m=p=>obs.reduce((s,k)=>s+(val(p,k,c)!==t.y[k]),0),a=m(t.a),ps=sh(edits(t.a),rng(t.seed+101)).map((p,i)=>({p,i,m:m(p)})).sort((a,b)=>a.m-b.m||a.i-b.i);
 for(const p of ps){p.viable=edits(p.p).some(q=>{c.childChecks++;return ids.every(k=>val(q,k,c)===t.y[k])})}
 const v=ps.filter(p=>p.viable),r=v.length?ps.findIndex(p=>p.viable)+1:null,vm=v.length?Math.min(...v.map(p=>p.m)):null;
 out.push({curriculum:t.curriculum,task:t.task,kind:t.kind,anchorMismatch:a,viableParents:v.length,bestViableRank:r,bestViableMismatch:vm,bestMismatch:ps[0].m,strictImprovement:vm!==null&&vm<a,minimumViable:vm!==null&&vm===ps[0].m,success:index.get(t.curriculum*6+t.task).exact});
 }
 function summarize(a){let mean=k=>a.filter(x=>x[k]!==null).reduce((s,x)=>s+x[k],0)/a.filter(x=>x[k]!==null).length;return {n:a.length,viable:a.filter(x=>x.viableParents>0).length,success:a.filter(x=>x.success).length,meanBestRank:mean("bestViableRank"),top1:a.filter(x=>x.bestViableRank===1).length,top5:a.filter(x=>x.bestViableRank!==null&&x.bestViableRank<=5).length,strictImprovement:a.filter(x=>x.strictImprovement).length,minimumViable:a.filter(x=>x.minimumViable).length,meanViableParents:mean("viableParents")}}
 return {cost:c,summary:{representable:summarize(out.filter(x=>x.kind!=="deeper")),success:summarize(out.filter(x=>x.kind!=="deeper"&&x.success)),failure:summarize(out.filter(x=>x.kind!=="deeper"&&!x.success)),deeper:summarize(out.filter(x=>x.kind==="deeper"))},rows:out}
}
console.log(JSON.stringify(diagnoseB18(require("./targets.json"),[0,400,800,1200,1600,2000,2400].flatMap(i=>require("./rows_"+i+".json"))),null,2));
