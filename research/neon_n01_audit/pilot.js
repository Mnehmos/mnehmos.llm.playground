// Replays archived PR141 decoder scores; does NOT execute parent neural forwards.
// node research/neon_n01_audit/pilot.js
const fs=require('fs'), path=require('path');
function pilot(j) {
 const relu=x=>Math.max(0,x), groups=[[0,13],[13,26],[26,29]], scores=j.decoder.best.P, arg=x=>x.indexOf(Math.max(...x)), mse=(x,y)=>x.reduce((a,v,i)=>a+(v-y[i])**2,0)/x.length;
 const labels=scores.map(p=>groups.map(([a,b])=>arg(p.slice(a,b))));
 const margins=scores.map(p=>groups.map(([a,b])=>{let q=p.slice(a,b).sort((x,y)=>y-x);return q[0]-q[1]}));
 const delta=Math.min(...margins.slice(0,256).flat())*.5;
 const offsets=[0,1,2].map(s=>{const count=Array(13).fill(0);for(let i=0;i<160;i++){const [m,a,k]=j.canonical[i];if(k===s)count[((Math.round(6*(j.targets[i][0]+1))-m-a)%13+13)%13]++}return arg(count)});
 const clip=x=>relu(x)-relu(x-1);
 const decode=p=>groups.map(([a,b])=>{let q=p.slice(a,b);return q.map((v,i)=>clip(Math.min(...q.filter((_,k)=>k!==i).map(u=>v-u))/delta)).reduce((s,v,i)=>s+v*i,0)});
 const native=(m,a,s)=>{const n=m+a+s;return [(n-13*(clip(n-12)+clip(n-25)))/6-1,(relu(m-a)+relu(a-m))/6-1]};
 const hard=labels.map(([m,a,s])=>native(m,a,offsets[s]));
 const reluPred=scores.map(p=>{const [m,a]=decode(p),q=p.slice(26,29);const s=q.map((v,i)=>clip(Math.min(...q.filter((_,k)=>k!==i).map(u=>v-u))/delta)).reduce((s,v,i)=>s+v*offsets[i],0);return native(m,a,s)});
 const base=[0,1].map(k=>j.targets.slice(0,160).reduce((s,y)=>s+y[k],0)/160);
 const split=[[0,160],[160,256],[256,352],[352,448]].map(([a,b])=>({n:b-a,minimumMargin:Math.min(...margins.slice(a,b).flat()),exactLabels:labels.slice(a,b).filter((v,i)=>v.every((x,k)=>x===j.canonical[a+i][k])).length,targets:[0,1].map(k=>{let y=j.targets.slice(a,b).map(v=>v[k]);return {mean:mse(y.map(()=>base[k]),y),hard:mse(hard.slice(a,b).map(v=>v[k]),y),relu:mse(reluPred.slice(a,b).map(v=>v[k]),y),hardExact:hard.slice(a,b).filter((v,i)=>Math.abs(v[k]-y[i])<1e-12).length,reluExact:reluPred.slice(a,b).filter((v,i)=>Math.abs(v[k]-y[i])<1e-12).length}})}));
 let discrepancies=0;for(let m=0;m<13;m++)for(let a=0;a<13;a++)for(let s of offsets){let [y,z]=native(m,a,s);if(Math.abs(y-((m+a+s)%13/6-1))>1e-12||Math.abs(z-(Math.abs(m-a)/6-1))>1e-12)discrepancies++}
 return {origin:j.id,offsets,delta,split,exhaustive:{n:507,discrepancies},parentBlob:j.parentBlob,coreBlob:j.coreBlob,sourceBlob:j.sourceBlob}
}
if(require.main===module)console.log(JSON.stringify(['T307','H6301','P_C'].map(i=>pilot(JSON.parse(fs.readFileSync(path.join(__dirname,'../cie_universal_06_sufficiency/results_'+i+'.json'),'utf8')))),null,2));
module.exports={pilot};