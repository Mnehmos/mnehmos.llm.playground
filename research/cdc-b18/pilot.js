"use strict";
function runB18(){
 const N=169,ids=Array.from({length:N},(_,i)=>i),grid=ids.map(i=>[Math.floor(i/13),i%13]),mod=x=>(x%13+13)%13;
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const pick=(a,r)=>a[Math.floor(r()*a.length)],clone=p=>({g:p.g,steps:p.steps.map(s=>({...s}))});
 const key=p=>p.g+":"+p.steps.map(s=>[s.o,s.s,s.r].join("")).join(".");
 function val(p,k,c){const [x,y]=grid[k];let z=ops[p.steps[0].o](x,y);if(c)c.calls++;for(let i=1;i<p.steps.length;i++){const s=p.steps[i],q=s.s?y:x;z=s.r?ops[s.o](q,z):ops[s.o](z,q);if(c)c.calls++}if(c)c.calls++;return G[p.g](z,x,y)}
 function edits(p){const out=[];for(let j=0;j<p.steps.length;j++)for(let o=0;o<6;o++)if(o!==p.steps[j].o){const q=clone(p);q.steps[j].o=o;out.push({p:q,cat:0})}
 for(let g=0;g<6;g++)if(g!==p.g)out.push({p:{steps:p.steps,g},cat:1});
 for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)out.push({p:{g:p.g,steps:[...p.steps,{o,s,r}]},cat:2});return out}
 function anchor(r){return {g:Math.floor(r()*6),steps:[{o:Math.floor(r()*6),s:0,r:0},{o:Math.floor(r()*6),s:r()<.5?0:1,r:r()<.5?0:1}]}}
 const offline={calls:0,checks:0,retries:0,generated:0};const order=sh(ids,rng(180099));
 function equiv(p,y){offline.checks++;for(const k of order)if(val(p,k,offline)!==y[k])return false;return true}
 function target(r,cats,used){for(let z=0;z<10000;z++){offline.generated++;const a=anchor(r);let p=a;for(const c of cats)p=pick(edits(p).filter(e=>e.cat===c),r).p;
 const y=ids.map(k=>val(p,k,offline)),k=y.join(",");
 if(used.has(k)||equiv(a,y)){offline.retries++;continue}
 const first=edits(a);if(first.some(e=>equiv(e.p,y))){offline.retries++;continue}
 if(cats.length===3&&first.some(e=>edits(e.p).some(f=>equiv(f.p,y)))){offline.retries++;continue}
 used.add(k);return {a,p,y,cats}}
 throw Error("generation cap")}
 const modes=["restart","local-random","residual","persistent-residual","learned","learned-reset","hybrid","shuffled-residual","full-search"];
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 function feat(parent,am){const p=parent.e.p,f=Array(14).fill(0);f[0]=1;f[1]=parent.m/12;f[2]=(am-parent.m)/12;f[3+parent.e.cat]=1;f[6+p.g]=1;f[12]=p.steps.length/5;f[13]=parent.mean/6;return f}
 function train(w,f,y){let err=y-dot(w,f);for(let i=0;i<w.length;i++)w[i]+=.04*err*f[i]}
 function trial(t,seed,mode,st){
  const obs=sh(ids,rng(seed)).slice(0,16),exam=ids.filter(k=>!obs.includes(k)),ys=obs.map(k=>t.y[k]),fake=sh(ys.slice(0,12),rng(seed+91919));
  const c={calls:0,previews:0,proposals:0,duplicates:0,challengeRejects:0,updates:0,scores:0,firstStage:0,secondStage:0};
  const seen=new Set([key(t.a)]),cap=mode==="full-search"?Infinity:240;
  let found=null;const am=obs.slice(0,12).reduce((s,k,i)=>s+(val(t.a,k,c)!==ys[i]),0);
  function evalP(e,stage,path){if(c.previews>=cap||found)return null;c.proposals++;let k=key(e.p);if(seen.has(k)){c.duplicates++;return null}seen.add(k);c.previews++;if(stage===1)c.firstStage++;else c.secondStage++;
   let m=0,fm=0,mean=0;for(let i=0;i<12;i++){let v=val(e.p,obs[i],c);m+=v!==ys[i];fm+=v!==fake[i];mean+=Math.abs(v-ys[i]);}
   if(!m){let ok=true;for(let i=12;i<16;i++)if(val(e.p,obs[i],c)!==ys[i]){ok=false;break}if(ok)found={p:e.p,path};else c.challengeRejects++}
   return {e,m,fm,mean:mean/12,path}
  }
  const first=sh(edits(t.a),rng(seed+101));
  if(mode==="restart"){
   const paths=[];for(let j=0;j<first.length;j++){const e=first[j];paths.push({e,path:[e.cat],stage:1});for(const f of edits(e.p))paths.push({e:f,path:[e.cat,f.cat],stage:2})}
   for(const p of sh(paths,rng(seed+202))){if(found||c.previews>=cap)break;evalP(p.e,p.stage,p.path)}
  }else{
   const parents=[];for(const e of first){let v=evalP(e,1,[e.cat]);if(v)parents.push(v);if(found||c.previews>=cap)break}
   const learned=["learned","learned-reset","hybrid"].includes(mode);
   if(mode==="learned-reset")st.w=Array(14).fill(0);
   for(let j=0;j<parents.length;j++){const p=parents[j];p.i=j;p.f=feat(p,am);p.score=learned?dot(st.w,p.f):0;if(learned)c.scores++}
   if(mode==="residual")parents.sort((a,b)=>a.m-b.m||a.i-b.i);
   if(mode==="persistent-residual")parents.sort((a,b)=>a.m-b.m||(st.mem[b.e.cat]||0)-(st.mem[a.e.cat]||0)||a.i-b.i);
   if(mode==="shuffled-residual")parents.sort((a,b)=>a.fm-b.fm||a.i-b.i);
   if(mode==="learned"||mode==="learned-reset")parents.sort((a,b)=>b.score-a.score||a.i-b.i);
   if(mode==="hybrid")parents.sort((a,b)=>a.m-b.m||b.score-a.score||a.i-b.i);
   for(const p of parents){
    if(found||c.previews>=cap)break;
    const children=sh(edits(p.e.p),rng(seed+303+p.i*991));
    if(mode==="persistent-residual")children.sort((a,b)=>(st.mem[p.e.cat*3+b.cat+3]||0)-(st.mem[p.e.cat*3+a.cat+3]||0));
    for(const e of children){if(found||c.previews>=cap)break;let v=evalP(e,2,[p.e.cat,e.cat]);if(v&&learned){train(st.w,p.f,(p.m-v.m)/12);c.updates++}}
   }
  }
  if(found&&mode==="persistent-residual"){const [a,b]=found.path;st.mem[a]=(st.mem[a]||0)+1;if(b!==undefined)st.mem[3+a*3+b]=(st.mem[3+a*3+b]||0)+1}
  const exact=!!found&&exam.every(k=>val(found.p,k)===t.y[k]);
  return {mode,accepted:!!found,exact,falseAccept:!!found&&!exact,anchorMismatch:am,found,observations:16,...c};
 }
 const r=rng(180018),rows=[],targets=[],states=[];
 const pairs=[[0,0],[0,1],[1,0],[0,2],[2,0],[1,2],[2,1],[2,2]];
 for(let s=0;s<48;s++){
  let [a,b]=sh(pairs,r).slice(0,2),used=new Set(),ss=Object.fromEntries(modes.map(m=>[m,{w:Array(14).fill(0),mem:Array(12).fill(0)}]));
  for(let j=0;j<6;j++){
   let cats=j<3?a:j<5?b:[2,2,2],kind=j===0?"first":j<3?"related":j===3?"changed":j===4?"changed-related":"deeper";
   let t=target(r,cats,used),seed=181000+s*31+j;targets.push({curriculum:s,task:j,kind,seed,...t});
   for(const mode of modes)rows.push({curriculum:s,task:j,kind,...trial(t,seed,mode,ss[mode])})
  }states.push({curriculum:s,ss});
 }
 const summary=[];for(const mode of modes)for(const group of ["all","representable","first","related","changed","changed-related","deeper"]){const a=rows.filter(x=>x.mode===mode&&(group==="all"||group==="representable"&&x.kind!=="deeper"||x.kind===group));const z=k=>a.reduce((s,x)=>s+Number(x[k]),0);summary.push({mode,group,n:a.length,accepted:z("accepted"),exact:z("exact"),falseAccept:z("falseAccept"),previews:z("previews"),calls:z("calls"),proposals:z("proposals"),duplicates:z("duplicates"),challengeRejects:z("challengeRejects"),scores:z("scores"),updates:z("updates"),firstStage:z("firstStage"),secondStage:z("secondStage")})}
 return {protocol:{curricula:48,tasks:288,scalars:14,observations:16,exam:153,cap:240,offline},summary,rows,targets,states};
}
console.log(JSON.stringify(runB18(),null,2));
