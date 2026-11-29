function run(){
const grid=a=>a.flatMap(x=>a.map(y=>[x,y])), cal=grid([-2,-1,0,1,2]), exam=grid([-2.5,-1.5,-.5,.5,1.5,2.5]), phi=([x,y])=>[1,x,y,x*x,x*y,y*y,x*x*x,x*x*y,x*y*y,y*y*y], dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function fit(X,y,p){let q=[],R=Array.from({length:p},()=>Array(p).fill(0));for(let j=0;j<p;j++){let v=X.map(r=>r[j]);for(let i=0;i<j;i++){R[i][j]=dot(q[i],v);v=v.map((a,k)=>a-R[i][j]*q[i][k]);}R[j][j]=Math.sqrt(dot(v,v));q.push(v.map(a=>a/R[j][j]));}let b=q.map(v=>dot(v,y));for(let j=p-1;j>=0;j--){for(let k=j+1;k<p;k++)b[j]-=R[j][k]*b[k];b[j]/=R[j][j];}return b;}
let results=[];
for(const mode of ['adaptive','largest','smallest']){
let rows=[];
for(let family=1;family<=4;family++){
let accepted=0,qualified=0,falsePass=0,features=0,qr=0,attempts=0,examFeatures=0;
for(let seed=1;seed<=32;seed++){let s=seed+family*100;const rand=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s>>>16)%7-3};let p=[0,3,6,10,0][family],c=Array.from({length:p},rand);if(p)c[p-1]=c[p-1]||1;let f=([x,y])=>family===4?seed*(x**5-5*x**3+4*x):dot(c,phi([x,y]));let y=cal.map(f);
for(const k of mode==='adaptive'?[3,6,10]:mode==='largest'?[10]:[3]){attempts++;features+=25*k;qr+=25*k*k;let X=cal.map(x=>phi(x).slice(0,k)),b=fit(X,y,k);if(Math.max(...X.map((r,i)=>Math.abs(dot(b,r)-y[i])))>1e-8)continue;accepted++;examFeatures+=36*k;let ok=exam.every(x=>Math.abs(dot(b,phi(x))-f(x))<=1e-8);qualified+=+ok;falsePass+=+!ok;break;}
}
rows.push({family,accepted,qualified,falsePass,features,qr,attempts,examFeatures});
}results.push({mode,rows});}return results;}
console.log(JSON.stringify(run(),null,2));