// Corrected native R2b decoder/MLP chord screen. See REGISTRATION.md.
function run03(C,w,id){
 const {linear,encode,encodeSparse,baseState,sparseLinear,panels03,argmax}=C;
 let isP=id.startsWith("P_"), lin=isP?sparseLinear:linear,enc=isP?encodeSparse:encode;
 const time=()=>Date.now(),clock={encode:0,fit:0,matching:0,derivative:0,calibration:0,exam:0},counts={enc:0,solves:0,metric:0,probe:0,derivatives:0,calRows:0,examRows:0};
 let start=time(),p=panels03();for(let k of Object.keys(p)){p[k]=p[k].map(x=>baseState(w,x,lin,enc));counts.enc+=p[k].length;}clock.encode=time()-start;
 const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;},sq=a=>dot(a,a),zarr=n=>new Float64Array(n);
 const old=w[19],zero=zarr(832),b0=w[16];
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
 function ridge(rows,targets,lam=1e-3){let t=time(),d=64,A=Array.from({length:d},()=>zarr(d)),B=Array.from({length:d},()=>zarr(13));
  for(let i=0;i<rows.length;i++){let x=rows[i].r,y=targets[i];for(let j=0;j<d;j++){for(let k=0;k<=j;k++)A[j][k]+=x[j]*x[k];for(let k=0;k<13;k++)B[j][k]+=x[j]*y[k];}}
  let tr=A.reduce((s,r,i)=>s+r[i],0)/d;for(let i=0;i<d;i++){A[i][i]+=lam*Math.max(tr,1e-8);for(let j=0;j<=i;j++){let v=A[i][j];for(let k=0;k<j;k++)v-=A[i][k]*A[j][k];A[i][j]=i===j?Math.sqrt(Math.max(v,1e-20)):v/A[j][j];}}
  let out=zarr(832);for(let k=0;k<13;k++){let a=zarr(d);for(let i=0;i<d;i++){let v=B[i][k];for(let j=0;j<i;j++)v-=A[i][j]*a[j];a[i]=v/A[i][i];}for(let i=d-1;i>=0;i--){let v=a[i];for(let j=i+1;j<d;j++)v-=A[j][i]*out[k*d+j];out[k*d+i]=v/A[i][i];}}
  counts.solves++;clock.fit+=time()-t;return out;}
 function soft(z){let m=Math.max(...z),e=z.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0);return [e.map(x=>x/s),m+Math.log(s)];}
 function ce(z,y){return soft(z)[1]-z[y];}
 const paramsDen=Math.sqrt((sq(old)+sq(b0))/(2*832+256))+1;
 const probeVec=[Float64Array.from({length:64},(_,i)=>(i%2?1:-1)/8),Float64Array.from({length:64},(_,i)=>(Math.floor(i/3)%2?1:-1)/8)];
 const wz=probeVec.map(v=>linear(v,w[15],null,256));
 for(let row of p.cal.slice(0,12)){row.probes=probeVec.map((v,k)=>{let a=wz[k].map((x,j)=>row.z[j]>0?x:0),r=linear(a,w[17],null,64);for(let j=0;j<64;j++)r[j]+=v[j];return {r,old:linear(r,old,null,13)}})}
 const centeredSq=a=>{let m=avg(a);return a.reduce((s,v)=>s+(v-m)**2,0)};
 const outputDen=1+Math.sqrt(p.cal.reduce((s,r)=>s+centeredSq(r.old),0)/(p.cal.length*26));
 const hiddenDen=1+Math.sqrt(p.cal.reduce((s,r)=>s+sq(r.r),0)/(p.cal.length*64));
 const depDen=1+Math.sqrt(p.cal.slice(0,12).reduce((s,r)=>s+r.probes.reduce((t,q)=>t+centeredSq(q.old),0),0)/(12*2*26));
 const label=(r,task)=>task==="shift"?(r.y+1)%13:r.alien;
 let results=[];
 function makeActions(task){
  let target=p.train.map(r=>Float64Array.from({length:13},(_,k)=>4*Number(k===label(r,task))));
  let newW=ridge(p.train,target),oldFit=ridge(p.train,p.train.map(r=>r.old),1e-6),oldD=oldFit.map((x,i)=>x-old[i]),des=newW.map((x,i)=>x-old[i]);
  let t=time(),g=zarr(256);
  for(let r of p.train){let pr=soft(linear(r.r,newW,null,13))[0];pr[label(r,task)]-=1;let grad=zarr(64);for(let k=0;k<13;k++)for(let j=0;j<64;j++)grad[j]+=pr[k]*newW[k*64+j];for(let j=0;j<256;j++)if(r.z[j]>0){let v=0;for(let i=0;i<64;i++)v+=grad[i]*w[17][i*256+j];g[j]+=v/p.train.length;}}
  let ids=Array.from({length:256},(_,i)=>i).sort((a,b)=>Math.abs(g[b])-Math.abs(g[a])).slice(0,8),gn=Math.sqrt(ids.reduce((s,i)=>s+g[i]*g[i],0));let bias=ids.map(i=>[i,gn? -g[i]/gn:0]);clock.fit+=time()-t;
  return [{name:"new_only",o:zero,n:newW,b:[]},{name:"joint",o:oldD,n:newW,b:[]},{name:"shared",o:zero,n:newW,b:bias},{name:"destructive",o:des,n:newW,b:bias}];
 }
 function adjust(row,a,s){let r=row.r.slice(),cross=0;for(let [i,b] of a.b){let z=row.z[i],v=z+s*b,d=Math.max(0,v)-Math.max(0,z);if((v>0)!==(z>0))cross++;for(let j=0;j<64;j++)r[j]+=w[17][j*256+i]*d;}let o=linear(r,old,null,13),od=linear(r,a.o,null,13),n=linear(r,a.n,null,13);for(let k=0;k<13;k++){o[k]+=s*od[k];n[k]*=s;}return {r,o,n,cross};}
 function metrics(a,s){let t=time(),output=0,hid=0,dep=0,cross=0;
  for(let row of p.cal){let q=adjust(row,a,s);cross+=q.cross;hid+=sq(q.r.map((x,i)=>x-row.r[i]));output+=centeredSq(q.o.map((x,i)=>x-row.old[i]))+centeredSq(q.n);}
  for(let row of p.cal.slice(0,12))for(let k=0;k<2;k++){let q=row.probes[k],r=q.r.slice();for(let [i,b] of a.b){let d=(Number(row.z[i]+s*b>0)-Number(row.z[i]>0))*wz[k][i];for(let j=0;j<64;j++)r[j]+=w[17][j*256+i]*d;}let o=linear(r,old,null,13),od=linear(r,a.o,null,13),n=linear(r,a.n,null,13);for(let j=0;j<13;j++){o[j]+=s*od[j]-q.old[j];n[j]*=s;}dep+=centeredSq(o)+centeredSq(n);}
  counts.metric++;counts.calRows+=p.cal.length;counts.probe+=24;clock.matching+=time()-t;
  return {parameter:Math.abs(s)*Math.sqrt((sq(a.o)+sq(a.n)+a.b.reduce((z,[i,v])=>z+v*v,0))/(2*832+256))/paramsDen,output:Math.sqrt(output/(p.cal.length*26))/outputDen,hidden:Math.sqrt(hid/(p.cal.length*64))/hiddenDen,dependency:Math.sqrt(dep/(12*2*26))/depDen,cross};
 }
 function loss(rows,a,s,task,kind){let t=time(),l=0,oc=0,nc=0,cross=0,raw=[];for(let row of rows){let q=adjust(row,a,s),y=label(row,task),op=argmax(q.o),np=argmax(q.n);l+=ce(q.o,row.y)+ce(q.n,y);oc+=Number(op===row.y);nc+=Number(np===y);cross+=q.cross;if(kind==="exam")raw.push([row.t,row.y,y,op,np]);}clock[kind]+=time()-t;counts[kind==="exam"?"examRows":"calRows"]+=rows.length;return {loss:l/rows.length,old:oc,new:nc,n:rows.length,cross,raw};}
 function deriv(a,task){let t=time(),d1=0,d2=0,boundary=0;for(let row of p.cal){let dr=zarr(64);for(let [i,b] of a.b){let active=row.z[i]>0||(row.z[i]===0&&b>0);if(row.z[i]===0)boundary++;if(active)for(let j=0;j<64;j++)dr[j]+=w[17][j*256+i]*b;}
  let l1=linear(dr,old,null,13),o1=linear(row.r,a.o,null,13),n1=linear(row.r,a.n,null,13),o2=linear(dr,a.o,null,13).map(x=>2*x),n2=linear(dr,a.n,null,13).map(x=>2*x);for(let k=0;k<13;k++)l1[k]+=o1[k];
  for(let [lg,g,h,y] of [[row.old,l1,o2,row.y],[zarr(13),n1,n2,label(row,task)]]){let pr=soft(lg)[0],mu=dot(pr,g);d1+=mu-g[y];d2+=dot(pr,g.map(x=>x*x))-mu*mu+dot(pr,h)-h[y];}}
  clock.derivative+=time()-t;counts.derivatives+=p.cal.length;return {d1:d1/p.cal.length,d2:d2/p.cal.length,boundary};}
 for(let task of ["shift","alien"]){let noop={name:"noop",o:zero,n:zero,b:[]},baseCal=loss(p.cal,noop,0,task,"calibration"),baseExam=loss(p.exam,noop,0,task,"exam"),actions=makeActions(task),records=[],full=[];
  for(let a of actions){let d=deriv(a,task),cache=new Map();let met=s=>{if(!cache.has(s))cache.set(s,metrics(a,s));return cache.get(s)};
   let scales=[.000244140625,.0009765625,.00390625,.015625,.0625,.25,1,4,16];for(let s of scales)met(s);
   let locked=[];for(let metric of ["parameter","output","hidden","dependency"]){let goal=.03,best=scales.reduce((b,s)=>Math.abs(met(s)[metric]-goal)<Math.abs(met(b)[metric]-goal)?s:b,scales[0]);for(let i=1;i<scales.length;i++){let lo=scales[i-1],hi=scales[i],v=met(lo)[metric]-goal,u=met(hi)[metric]-goal;if(v*u>0||v===u)continue;for(let k=0;k<8;k++){let mid=(lo+hi)/2,m=met(mid)[metric]-goal;if(Math.abs(m)<Math.abs(met(best)[metric]-goal))best=mid;if(v*m<=0){hi=mid;u=m}else{lo=mid;v=m}}}let m=met(best),match=Math.abs(m[metric]-goal)<=.006;locked.push({metric,scale:best,match,disp:m});}
   let c=loss(p.cal,a,1,task,"calibration"),e=loss(p.exam,a,1,task,"exam");full.push({name:a.name,cal:c,exam:e,disp:met(1)});
   for(let l of locked){let s=l.scale,c=loss(p.cal,a,s,task,"calibration"),e=loss(p.exam,a,s,task,"exam");records.push({name:a.name,...l,d1:d.d1,d2:d.d2,boundary:d.boundary,first:-s*d.d1,second:-s*d.d1-.5*s*s*d.d2,rollout:baseCal.loss-c.loss,held:baseExam.loss-e.loss,cal:c,exam:e});}
  }
  results.push({task,baseCal,baseExam,records,full});
 }return {id,clock,counts,results};
}
if(typeof module!=="undefined")module.exports={run03};
