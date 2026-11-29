// Run with PR63 native_core.js and original tensors. Exports run04.
function run04(C,w,id){
 const start=Date.now(),p=C.panels03(),cal=p.cal.slice(0,4),exam=[...p.exam.slice(0,4),...p.exam.slice(64,68)],groups={embedding:[2],attention:[7],hidden:[15],interacting:[7,15,19]},radii=[.01,.1,1],h=.001,records=[],base={};let rows=0;
 function forward(v,panel){return panel.map(p=>{rows++;let q=C.baseState(v,p);let mx=Math.max(...q.old),loss=mx+Math.log(q.old.reduce((s,x)=>s+Math.exp(x-mx),0))-q.old[p.y];return {y:p.y,logits:Array.from(q.old),z:Array.from(q.z),loss,correct:Number(C.argmax(q.old)===p.y)}})}
 function mean(x){return x.reduce((s,v)=>s+v,0)/x.length}
 const b=forward(w,cal),e=forward(w,exam);base.cal=mean(b.map(x=>x.loss));base.exam=mean(e.map(x=>x.loss));base.calCorrect=b.reduce((s,x)=>s+x.correct,0);base.examCorrect=e.reduce((s,x)=>s+x.correct,0);
 function delta(v,b){return {loss:mean(v.map((x,i)=>x.loss-b[i].loss)),rms:Math.sqrt(mean(v.flatMap((x,i)=>x.logits.map((y,j)=>(y-b[i].logits[j])**2)))),cross:v.reduce((s,x,i)=>s+x.z.reduce((a,z,j)=>a+Number((z>0)!==(b[i].z[j]>0)),0),0),correct:v.reduce((s,x)=>s+x.correct,0),pred:v.map(x=>x.logits)}}
 for(const [group,ids] of Object.entries(groups)){
  let dirs=ids.map(k=>{let seen=new Set(),a=[];for(let i=0;a.length<16;i++){let j=k===2?((i%8)*64+(i*17+3)%64):((i*7919+23*k)%w[k].length);if(!seen.has(j)){seen.add(j);a.push([j,(i%2?1:-1)/Math.sqrt(16*ids.length)])}}return [k,a]});
  function perturb(s){let v=w.slice();for(let [k,a] of dirs){v[k]=w[k].slice();for(let [j,d] of a)v[k][j]+=s*d}return v}
  const plus=delta(forward(perturb(h),cal),b),minus=delta(forward(perturb(-h),cal),b),d1=(plus.loss-minus.loss)/(2*h),d2=(plus.loss+minus.loss)/(h*h);
  for(let s of radii){let a=delta(forward(perturb(s),cal),b),q=delta(forward(perturb(s),exam),e),first=s*d1,second=first+s*s*d2/2;records.push({group,s,d1,d2,first,second,cal:a,exam:q,err1:Math.abs(first-a.loss),err2:Math.abs(second-a.loss),heldErr1:Math.abs(first-q.loss),heldErr2:Math.abs(second-q.loss),heldRolloutErr:Math.abs(a.loss-q.loss),stencilCross:plus.cross+minus.cross})}
 }
 return {id,base,rows,ms:Date.now()-start,records};
}
if(typeof module!=="undefined")module.exports={run04};
