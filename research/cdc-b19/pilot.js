"use strict";
function runB19(){
 const N=169,ids=Array.from({length:N},(_,i)=>i),grid=ids.map(i=>[Math.floor(i/13),i%13]),mod=x=>(x%13+13)%13;
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const pick=(a,r)=>a[Math.floor(r()*a.length)],key=p=>p.g+":"+p.steps.map(s=>[s.o,s.s,s.r].join("")).join(".");
 function val(p,k,c){const [x,y]=grid[k];let z=ops[p.steps[0].o](x,y);if(c)c.calls++;for(let i=1;i<p.steps.length;i++){const s=p.steps[i],q=s.s?y:x;z=s.r?ops[s.o](q,z):ops[s.o](z,q);if(c)c.calls++}if(c)c.calls++;return G[p.g](z,x,y)}
 function edits(p,c){let a=[];for(let j=0;j<p.steps.length;j++)for(let o=0;o<6;o++)if(o!==p.steps[j].o)a.push({cat:0,p:{g:p.g,steps:p.steps.map((s,i)=>i===j?{...s,o}:s)}});
 for(let g=0;g<6;g++)if(g!==p.g)a.push({cat:1,p:{g,steps:p.steps}});
 for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)a.push({cat:2,p:{g:p.g,steps:[...p.steps,{o,s,r}]}});
 if(c)c.generated=(c.generated||0)+a.length;return a}
 const anchor=r=>({g:Math.floor(r()*6),steps:[{o:Math.floor(r()*6),s:0,r:0},{o:Math.floor(r()*6),s:r()<.5?0:1,r:r()<.5?0:1}]});
 const offline={calls:0,checks:0,generated:0,attempts:0,rejected:0},used=new Set(),ord=sh(ids,rng(190091));
 function reachable(a,y,depth){const seen=new Set([key(a)]);let frontier=[a];const eq=p=>{offline.checks++;return ord.every(k=>val(p,k,offline)===y[k])};if(eq(a))return true;
 for(let d=1;d<=depth;d++){let next=[];for(const p of frontier)for(const e of edits(p,offline)){let k=key(e.p);if(seen.has(k))continue;seen.add(k);if(eq(e.p))return true;if(d<depth)next.push(e.p)}frontier=next}return false}
 function target(r,cats){for(let i=0;i<10000;i++){offline.attempts++;let a=anchor(r),p=a;for(const cat of cats)p=pick(edits(p).filter(e=>e.cat===cat),r).p;const y=ids.map(k=>val(p,k,offline)),k=y.join(",");if(used.has(k)||reachable(a,y,cats.length-1)){offline.rejected++;continue}used.add(k);return {a,p,y,cats,depth:cats.length}}throw Error("target generation exhausted")}
 const pairs=[[0,0],[0,1],[1,0],[0,2],[2,0],[1,2],[2,1],[2,2]];
 const trainR=rng(190012),testR=rng(190019),training=[],targets=[];
 // Training templates limited to four pairs; test two-edit templates held out from training.
 for(let i=0;i<32;i++)training.push({...target(trainR,pairs[i%4]),seed:190100+i});
 for(let s=0;s<24;s++){const [a,b]=sh(pairs.slice(4),testR).slice(0,2);for(let j=0;j<4;j++)targets.push({curriculum:s,task:j,seed:191000+s*31+j,...target(testR,j===0?a:j===1?b:j===2?[2,2,2]:[2,2,2,2])})}
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),clamp=x=>Math.max(0,Math.min(1,x));
 function feat(node,am){const p=node.p,f=Array(16).fill(0);f[0]=1;f[1]=node.m/12;f[2]=(am-node.m)/12;f[3+node.cat]=1;f[6+p.g]=1;f[12]=p.steps.length/6;f[13]=node.depth/3;f[14]=node.mean/12;f[15]=node.mask/4095;return f}
 function measure(p,obs,y,c){let m=0,mask=0,mean=0;for(let i=0;i<12;i++){let v=val(p,obs[i],c),d=v-y[i];if(d){m++;mask|=1<<i}mean+=Math.abs(d)}return {m,mask,mean:mean/12}}
 const w=Array(16).fill(0),trainCost={calls:0,generated:0,previews:0,updates:0,labels:0},trainRows=[];
 for(const t of training){const obs=sh(ids,rng(t.seed)).slice(0,16),y=obs.map(k=>t.y[k]),am=measure(t.a,obs,y,trainCost).m;trainCost.labels+=16;
 for(const [i,e] of sh(edits(t.a,trainCost),rng(t.seed+101)).entries()){let p={...e,...measure(e.p,obs,y,trainCost),depth:1};trainCost.previews++;let child=sh(edits(e.p,trainCost),rng(t.seed+303+i*991)).slice(0,2),m=12;for(const q of child){m=Math.min(m,measure(q.p,obs,y,trainCost).m);trainCost.previews++}
 let f=feat(p,am),z=m/12,err=z-dot(w,f);for(let j=0;j<w.length;j++)w[j]+=.04*err*f[j];trainCost.updates++;trainRows.push({seed:t.seed,parent:key(e.p),m:p.m,target:m,features:f})}}
 const modes=["random","residual","monotone","diverse","rollout","learned","hybrid","adaptive-depth","fixed-depth-two"];
 function trial(t,mode){
 const obs=sh(ids,rng(t.seed)).slice(0,16),ys=obs.map(k=>t.y[k]),exam=ids.filter(k=>!obs.includes(k));
 const c={calls:0,generated:0,previews:0,duplicates:0,proposals:0,rankScores:0,diversityComparisons:0,rolloutPreviews:0,challengeRejects:0,depth1:0,depth2:0,depth3:0};
 const am=measure(t.a,obs,ys,c).m,seen=new Set([key(t.a)]),layers=[[],[],[],[]],expandedRoots=new Set();let found=null;
 function evaluate(e,depth,parent,limit,roll=false){if(found||c.previews>=limit)return null;c.proposals++;const k=key(e.p);if(seen.has(k)){c.duplicates++;return null}seen.add(k);c.previews++;c["depth"+depth]++;if(roll)c.rolloutPreviews++;let q={...e,...measure(e.p,obs,ys,c),depth,root:depth===1?k:parent.root,previous:parent?parent.m:am,order:layers[depth].length};layers[depth].push(q);if(depth===2)expandedRoots.add(q.root);
 if(q.m===0){let ok=true;for(let i=12;i<16;i++)if(val(q.p,obs[i],c)!==ys[i]){ok=false;break}if(ok)found=q;else c.challengeRejects++}return q}
 const first=sh(edits(t.a,c),rng(t.seed+101));for(const e of first){if(found)break;evaluate(e,1,null,360)}
 const bitcount=x=>{let n=0;while(x){x&=x-1;n++}return n};
 function diverse(parents){const buckets=[0,1,2].map(cat=>parents.filter(p=>p.cat===cat).sort((a,b)=>a.m-b.m||a.order-b.order));let out=[];while(buckets.some(a=>a.length)){for(const b of buckets){if(!b.length)continue;let best=0,score=-Infinity;for(let i=0;i<b.length;i++){let p=b[i],nov=out.length?12:0;for(const q of out){c.diversityComparisons++;nov=Math.min(nov,bitcount(p.mask^q.mask))}let z=nov-.5*p.m;if(z>score){score=z;best=i}}out.push(b.splice(best,1)[0])}}return out}
 function phase(depth,limit){
 let ps=layers[depth-1].slice();if(mode==="monotone")ps=ps.filter(p=>p.m<p.previous);
 if(mode==="diverse")ps=diverse(ps);else if(mode!=="random"){for(const p of ps){p.rank=mode==="learned"?clamp(dot(w,feat(p,am)))*12:mode==="hybrid"?.5*p.m+.5*clamp(dot(w,feat(p,am)))*12:p.m;if(mode==="learned"||mode==="hybrid")c.rankScores++}ps.sort((a,b)=>a.rank-b.rank||a.order-b.order)}
 if(mode==="rollout"&&depth===3)ps=ps.slice(0,12);
 const qs=ps.map(p=>({p,children:sh(edits(p.p,c),rng(t.seed+303+depth*17011+p.order*991)),i:0,best:p.m}));
 if(mode==="rollout"){for(const q of qs){let n=0;while(q.i<q.children.length&&n<2&&!found&&c.previews<limit){const v=evaluate(q.children[q.i++],depth,q.p,limit,true);if(v){n++;q.best=Math.min(q.best,v.m)}}if(found||c.previews>=limit)break}qs.sort((a,b)=>a.best-b.best||a.p.m-b.p.m||a.p.order-b.p.order)}
 // Each pass uses eight novel previews per parent; duplicate proposals do not consume candidate budget.
 while(!found&&c.previews<limit){let progressed=false;for(const q of qs){let n=0;while(q.i<q.children.length&&n<8&&!found&&c.previews<limit){progressed=true;const v=evaluate(q.children[q.i++],depth,q.p,limit);if(v)n++}if(found||c.previews>=limit)break}if(!progressed)break}
 }
 if(!found)phase(2,mode==="fixed-depth-two"?360:mode==="adaptive-depth"?160:220);if(!found&&mode!=="fixed-depth-two")phase(3,360);
 const exact=!!found&&exam.every(k=>val(found.p,k)===t.y[k]);return {curriculum:t.curriculum,task:t.task,depth:t.depth,mode,accepted:!!found,exact,falseAccept:!!found&&!exact,found:found?{p:found.p,depth:found.depth,root:found.root}:null,anchorMismatch:am,expandedRoots:[...expandedRoots],...c}
 }
 const rows=[];for(const t of targets)for(const m of modes)rows.push(trial(t,m));
 const summary=[];for(const mode of modes)for(const group of ["all","two","three","four"]){let a=rows.filter(x=>x.mode===mode&&(group==="all"||x.depth===({two:2,three:3,four:4}[group])));let z=k=>a.reduce((s,x)=>s+Number(x[k]),0);summary.push({mode,group,n:a.length,exact:z("exact"),accepted:z("accepted"),falseAccept:z("falseAccept"),previews:z("previews"),calls:z("calls"),generated:z("generated"),duplicates:z("duplicates"),rankScores:z("rankScores"),diversityComparisons:z("diversityComparisons"),rolloutPreviews:z("rolloutPreviews"),depth1:z("depth1"),depth2:z("depth2"),depth3:z("depth3")})}
 // Post-lock exact first-parent viability for depth-two targets only.
 const dc={calls:0,checks:0,generated:0},diagnostic=[];
 for(const t of targets.filter(t=>t.depth===2)){const obs=sh(ids,rng(t.seed)).slice(0,16),y=obs.map(k=>t.y[k]),am=measure(t.a,obs,y,dc).m;let vp=[];for(const e of edits(t.a,dc)){if(edits(e.p,dc).some(f=>{dc.checks++;return ids.every(k=>val(f.p,k,dc)===t.y[k])}))vp.push({key:key(e.p),m:measure(e.p,obs,y,dc).m})}
 diagnostic.push({curriculum:t.curriculum,task:t.task,viable:vp,strict:vp.some(p=>p.m<am),anchorMismatch:am,coverage:rows.filter(x=>x.curriculum===t.curriculum&&x.task===t.task).map(x=>({mode:x.mode,covered:vp.some(p=>x.expandedRoots.includes(p.key)),exact:x.exact}))})}
 return {protocol:{training:training.length,held:targets.length,scalars:16,cap:360,offline,trainCost,diagnosticCost:dc},weights:w,summary,rows,targets,training,trainRows,diagnostic}
}
console.log(JSON.stringify(runB19(),null,2));
