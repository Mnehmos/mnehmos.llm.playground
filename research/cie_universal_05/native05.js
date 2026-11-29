// Universal-05 prospectively registered external-readout pilot.
// Run with exact PR63 native_core.js and PR54 model bytes.
function run05(C,w,id){
 const start=Date.now(),p=C.panels03(),rows=[...p.train,...p.cal,...p.exam],N=rows.length,exam=176;
 const native=rows.map(r=>C.baseState(w,r)),old=native.map(r=>C.argmax(r.old)),raw=native.map(r=>Array.from(r.r));
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
 function norm(a){let mu=avg(a.slice(0,128)),sd=Math.max(1e-8,Math.sqrt(avg(a.slice(0,128).map(x=>(x-mu)**2))));return {mu,sd,x:a.map(x=>(x-mu)/sd)}}
 const ns=Array.from({length:64},(_,j)=>norm(raw.map(r=>r[j]))),X=rows.map((r,i)=>ns.map(q=>q.x[i]));
 const labels=rows.map(r=>{let t=r.t,rev=t[1]>=16,m=rev?t[3]:t[0],mu=(rev?t[4]:t[1])-13,a=rev?t[0]:t[3],au=(rev?t[1]:t[4])-16,M=m*[1,5,8][mu]%13,A=a*[1,2,7][au]%13,S=[1,11,6][t[6]-19];let u=M%2?1:-1,v=A%2?1:-1;return [u,v,-u*v,u===1&&v===1?1:-1,S===1?1:-1]});
 const dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0),clip=x=>Math.max(-4,Math.min(4,x)),idx=(s,n)=>Array.from({length:n},(_,i)=>s+i);
 let fits=[];
 function ridge(F,inds,Y,tag){let d=F[0].length,A=Array.from({length:d},(_,i)=>Array.from({length:d+1},(_,j)=>i===j?1:0));
 for(let k=0;k<inds.length;k++){let x=F[inds[k]];for(let i=0;i<d;i++){for(let j=0;j<d;j++)A[i][j]+=x[i]*x[j];A[i][d]+=x[i]*Y[k]}}
 for(let i=0;i<d;i++){let q=i;for(let j=i+1;j<d;j++)if(Math.abs(A[j][i])>Math.abs(A[q][i]))q=j;[A[i],A[q]]=[A[q],A[i]];let s=A[i][i];if(!Number.isFinite(s)||Math.abs(s)<1e-14)throw Error("ridge pivot");for(let k=i;k<=d;k++)A[i][k]/=s;for(let j=0;j<d;j++)if(j!==i){let v=A[j][i];for(let k=i;k<=d;k++)A[j][k]-=v*A[i][k]}}
 let b=A.map(r=>r[d]);if(!b.every(Number.isFinite))throw Error("nonfinite");fits.push({tag,n:inds.length,d,b});return b}
 function metrics(pred,y){function panel(s,e){let a=pred.slice(s,e),b=y.slice(s,e);return {correct:a.reduce((z,x,i)=>z+Number((x>=0)===(b[i]>=0)),0),n:a.length,mse:avg(a.map((x,i)=>(x-b[i])**2))}}return {cal:panel(128,176),familiar:panel(176,240),unseen:panel(240,304)}}
 const F=X.map(x=>[...x,1]),prim=[],sham=[],primitive=[];
 for(let k=0;k<2;k++){let inds=idx(k*32,32),Y=inds.map(i=>labels[i][k]),b=ridge(F,inds,Y,"primitive"+k),q=ridge(F,inds,Y.map((_,i)=>Y[(i+7)%32]),"sham"+k);prim.push(F.map(x=>dot(x,b)));sham.push(F.map(x=>dot(x,q)));primitive.push({k,metrics:metrics(prim[k],labels.map(x=>x[k])),exam:prim[k].slice(exam)})}
 const extra={reuse:norm(prim[0].map((x,i)=>clip(x)*clip(prim[1][i]))),sham:norm(sham[0].map((x,i)=>clip(x)*clip(sham[1][i]))),generic:norm(X.map(x=>clip(x[0])*clip(x[1])))};
 const records=[],ends={};for(let [arm,q] of Object.entries(extra)){const G=X.map((x,i)=>[...x,q.x[i],1]);ends[arm]=[];for(let k=2;k<5;k++)for(let n of [8,16,32]){let inds=idx(k===3?96:64,n),y=labels.map(x=>x[k]),b=ridge(G,inds,inds.map(i=>y[i]),arm+"_"+k+"_"+n),pred=G.map(x=>dot(x,b)),abl=pred.map((x,i)=>x-q.x[i]*b[64]);records.push({arm,k,n,metrics:metrics(pred,y),ablation:metrics(abl,y),exam:pred.slice(exam),ablationExam:abl.slice(exam)});if(n===32)ends[arm].push(b)}}
 const oldAfter=rows.slice(exam).map(r=>C.argmax(C.baseState(w,r).old)),primAfter=F.map(x=>fits.slice(0,4).filter(f=>f.tag.startsWith("primitive")).map(f=>dot(x,f.b)));
 return {id,ms:Date.now()-start,forwardRows:N+128,old:{cal:old.slice(128,176).filter((x,i)=>x===rows[i+128].y).length,familiar:old.slice(176,240).filter((x,i)=>x===rows[i+176].y).length,unseen:old.slice(240).filter((x,i)=>x===rows[i+240].y).length,exam:old.slice(exam),after:oldAfter,changes:oldAfter.filter((x,i)=>x!==old[exam+i]).length},primitive,primitiveChanges:primAfter.reduce((s,x,i)=>s+Number(x[0]!==prim[0][i])+Number(x[1]!==prim[1][i]),0),fits,ends,records,normalization:ns.map(({mu,sd})=>({mu,sd})),extraNormalization:Object.fromEntries(Object.entries(extra).map(([k,{mu,sd}])=>[k,{mu,sd}])),examLabels:labels.slice(exam),nativeScalars:w.reduce((s,x)=>s+x.length,0),fitCount:fits.length,fitLabels:fits.reduce((s,f)=>s+f.n,0)};
}
if(typeof module!=="undefined")module.exports={run05};
