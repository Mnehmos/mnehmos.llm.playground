function study(){
const P=1009,mod=x=>((x%P)+P)%P;let F=[{ids:[],name:"1"}];for(let d=1;d<=2;d++){function add(ids,min){if(ids.length===d){F.push({ids,name:ids.map(x=>"x"+x).join("*")});return}for(let j=min;j<10;j++)add([...ids,j],j)}add([],0)}
const val=(f,x)=>f.ids.reduce((a,i)=>a*x[i],1);
function metadata(seed,n,J,q,shift){let s=seed>>>0,r=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s>>>16};let t=Uint8Array.from({length:J*n},()=>r()%n),mask=[],K=0,first=0,M=0,N=0,A=new Set(),B=new Set();for(let i=0;i<J*q;i++){let k=shift?(i%3===0?0:i%3===1?n:r()%(n+1)):r()%(n+1),z=0,p=Array.from({length:n},(_,j)=>j);for(let j=0;j<k;j++){let h=j+r()%(n-j);[p[j],p[h]]=[p[h],p[j]];z|=1<<p[j]}mask.push({z:z>>>0,k});K+=k;M+=Math.min(k,n-k);if(k)A.add(i%J);if(k>0&&k<n){B.add(i%J);N++}if(!i)first=k}
return {n,J,q,t,mask,x:[n,J,q,K,A.size,N,M,first,seed%97,B.size]}}
function measure(a){let {n,J,q,t,mask,x}=a;let full=n===32?4294967295:(2**n-1),counts=[],ref=mask.map(({z},i)=>{let v=0;for(let x=0;x<n;x++)if((z>>>t[(i%J)*n+x])&1)v|=1<<x;return v>>>0});
for(let mode=0;mode<4;mode++){let count=0,basis=new Uint32Array(J*n),ready=new Uint8Array(J);function build(j){if(ready[j])return;ready[j]=1;for(let x=0;x<n;x++){basis[j*n+t[j*n+x]]|=1<<x;count++}}if(mode===0)for(let j=0;j<J;j++)build(j);for(let i=0;i<mask.length;i++){let {z,k}=mask[i],j=i%J,v=0;if(mode===2){if(k===n)v=full;else if(k)for(let x=0;x<n;x++){if((z>>>t[j*n+x])&1)v|=1<<x;count++}}else if(mode===3&&(k===0||k===n)){v=k?full:0}else{if(mode===1&&k===0){v=0}else{build(j);let invert=mode!==1&&k>n/2;if(invert)z=(z^full)>>>0;for(;z;z=(z&(z-1))>>>0){v|=basis[j*n+31-Math.clz32(z&-z)];count++}if(invert)v=(v^full)>>>0}}if((v>>>0)!==ref[i])throw Error("output mismatch")}counts.push(count)}
return{x,y:counts,checks:ref.length*4,adverse:ref.length*n}}

const tick=()=>Date.now(),abs=x=>x<0n?-x:x,gcd=(a,b)=>{a=abs(a);b=abs(b);while(b){let t=a%b;a=b;b=t}return a};
function norm(row){let g=0n;for(let v of row)g=gcd(g,v);return g>1n?row.map(v=>v/g):row}
function exactBasis(vectors,d){let basis=[];for(let v of vectors){let w=v.map(BigInt);for(let {p,row} of basis){if(w[p]){let a=row[p],b=w[p];w=norm(w.map((x,i)=>a*x-b*row[i]))}}let p=w.slice(0,d).findIndex(x=>x!==0n);if(p<0){if(w.slice(d).some(x=>x!==0n))return {basis,inconsistent:true};continue}basis.push({p,row:norm(w)})}return {basis,inconsistent:false}}
function modBasis(){let basis=[];return {get rank(){return basis.length},add(v){let w=v.map(mod);for(let {p,row} of basis){let a=w[p];if(a)for(let i=0;i<w.length;i++)w[i]=mod(w[i]-a*row[i])}let p=w.findIndex(x=>x!==0);if(p<0)return false;let z=1;while(mod(z*w[p])!==1)z++;w=w.map(x=>mod(x*z));basis.push({p,row:w});return true}}}
function rat(n,d=1n){if(d<0n){n=-n;d=-d}let g=gcd(n,d);return [n/g,d/g]}
function sub(a,b){return rat(a[0]*b[1]-b[0]*a[1],a[1]*b[1])}
function model(rows,cols,targets){let d=cols.length,ex=exactBasis(rows.map(r=>[...cols.map(c=>val(F[c],r.x)),...targets(r)]),d);if(ex.inconsistent)return null;let size=targets(rows[0]).length,coeff=Array.from({length:size},()=>Array.from({length:d},()=>[0n,1n]));for(let {p,row} of ex.basis.slice().reverse())for(let j=0;j<size;j++){let z=[row[d+j],1n];for(let i=0;i<d;i++)if(i!==p&&row[i])z=sub(z,rat(row[i]*coeff[j][i][0],coeff[j][i][1]));coeff[j][p]=rat(z[0],z[1]*row[p])}return {rank:ex.basis.length,coeff}}
function prediction(m,cols,x){return m.coeff.map(cs=>{let z=[0n,1n];for(let i=0;i<cs.length;i++)if(cs[i][0])z=sub(z,rat(-cs[i][0]*BigInt(val(F[cols[i]],x)),cs[i][1]));return z})}
function matches(p,y){return p.every((v,i)=>v[0]===BigInt(y[i])*v[1])}
const cols=F.map((_,i)=>i),prior=["x0*x1","x6","x0*x4","x3","x0*x5","x0*x9"].map(s=>F.findIndex(f=>f.name===s)),rows=[];
let audits=[];
for(let rep=0;rep<4;rep++){let t=tick(),pool=Array.from({length:112},(_,i)=>metadata(21000+rep*1000+i,[4,8,16,12,5][i%5],1+i%11,1+i*7%19,i%4===0));let held=Array.from({length:96},(_,i)=>metadata(31000+rep*1000+i,i<48?[4,8,16][i%3]:[5,12,24,32][i%4],1+i%13,1+i*5%23,i>=48));let metadataMs=tick()-t,vec=(a,c)=>c.map(j=>val(F[j],a.x)),fullVec=pool.map(a=>vec(a,cols));t=tick();let exactRank=exactBasis(fullVec,cols.length).basis.length,rankMs=tick()-t;let mb=modBasis();fullVec.forEach(v=>mb.add(v));let rank=mb.rank;if(rank!==exactRank)throw Error("mod rank loss");
let truth=held.map(measure),fixed=truth.reduce((s,r)=>s.map((v,i)=>v+r.y[i]),[0,0,0,0]),oracle=truth.reduce((s,r)=>s+Math.min(...r.y),0);
let seed=rep+191;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed}let random=pool.map((_,i)=>i);for(let i=random.length-1;i>0;i--){let j=rand()%(i+1);[random[i],random[j]]=[random[j],random[i]]}let weighted=pool.map((_,i)=>i).sort((a,b)=>pool[a].n*pool[a].J*pool[a].q-pool[b].n*pool[b].J*pool[b].q||a-b);
for(let policy of ["full","random","rank","weighted","prior","prior-adverse"]){let selected=[],measured=[],selMs=0,acqMs=0,fitMs=0,units=0,checks=0,adverse=policy==="prior-adverse",targets=r=>adverse?[...r.y,r.adverse]:r.y,chosen=policy.startsWith("prior")?prior:cols;
function acquire(i){let t=tick(),v=measure(pool[i]);acqMs+=tick()-t;selected.push(i);measured.push(v);units+=v.y.reduce((s,x)=>s+x,0)+(adverse?v.adverse:0);checks+=v.checks}
function choose(c,order,all=false,limit=Infinity){let t=tick(),basis=modBasis(),ids=[];for(let i of selected)basis.add(vec(pool[i],c));for(let i of order){if(selected.includes(i))continue;let independent=basis.add(vec(pool[i],c));if(all||independent)ids.push(i);if(ids.length>=limit||(!all&&basis.rank===c.length))break}selMs+=tick()-t;for(let i of ids)acquire(i)}
if(policy==="full")choose(cols,random,true);else if(policy==="random"){let t=tick(),basis=modBasis(),ids=[];for(let i of random){ids.push(i);basis.add(fullVec[i]);if(basis.rank===rank)break}selMs+=tick()-t;for(let i of ids)acquire(i)}else choose(chosen,policy==="rank"?random:weighted);
let t=tick(),m=model(measured,chosen,targets);fitMs+=tick()-t;let fallback=false,auditCount=0;
if(policy.startsWith("prior")){let before=selected.length;choose(cols,weighted,false,6);auditCount=selected.length-before;t=tick();let consistent=m&&measured.every(r=>matches(prediction(m,chosen,r.x),targets(r)));fitMs+=tick()-t;if(!consistent){fallback=true;chosen=cols;choose(cols,weighted);t=tick();m=model(measured,chosen,targets);fitMs+=tick()-t}}
let errors=0,wrong=0,production=0,decisionMs=0,abstain=!m;
for(let i=0;i<held.length;i++){if(!m){production+=truth[i].y[3];continue}let t=tick(),p=prediction(m,chosen,held[i].x),v=p.slice(0,4).map(r=>Number(r[0])/Number(r[1])),a=v.indexOf(Math.min(...v));decisionMs+=tick()-t;errors+=p.filter((z,j)=>z[0]!==BigInt(targets(truth[i])[j])*z[1]).length;wrong+=+(truth[i].y[a]!==Math.min(...truth[i].y));production+=truth[i].y[a]}
rows.push({rep,policy,rank,selected:selected.length,auditCount,fallback,abstain,modelRank:m?.rank??null,units,checks,errors,wrong,production,oracle,bestFixed:Math.min(...fixed),metadataMs,rankMs,selMs,acqMs,fitMs,decisionMs})
}
audits.push({rep,rank,exactRank,cols:cols.length,fixed,oracle,heldChecks:truth.reduce((s,r)=>s+r.checks,0)})
}return {prior:prior.map(i=>F[i].name),rows,audits}

}
console.log(JSON.stringify(study()));