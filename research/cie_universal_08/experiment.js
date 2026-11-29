function run(){
const X=Array.from({length:9},(_,i)=>i), H=Array.from({length:64},(_,i)=>i), L=(x,j)=>{let a=1;for(let k=0;k<6;k++)if(k!==j)a*= (x-k)/(j-k);return Math.round(a)}, f=(h,x)=>Array.from({length:6},(_,j)=>((h>>j)&1)*L(x,j)).reduce((a,b)=>a+b,0), cost=x=>x<6?1:4;
let rows=[];
for(const mode of ['fixed','random','variance','entropy']){
let identified=0,totalCost=0,queries=0,scores=0,aliasFalse=0,trace=[];
for(const target of H){let C=H.slice(),U=X.slice(),b=6,q=0,s=target+1;
while(C.length>1){let A=U.filter(x=>cost(x)<=b);if(!A.length)break;
let x=A[0];
if(mode==='random'){s=(Math.imul(s,1664525)+1013904223)>>>0;x=A[s%A.length];}
if(mode==='variance'||mode==='entropy'){let best=-Infinity;for(const z of A){let v=C.map(h=>f(h,z));scores+=v.length;let m=v.reduce((a,b)=>a+b,0)/v.length;let counts={};for(const a of v)counts[a]=(counts[a]||0)+1;let score=mode==='variance'?v.reduce((a,b)=>a+(b-m)**2,0)/v.length:-Object.values(counts).reduce((a,n)=>a+n/v.length*Math.log2(n/v.length),0)/cost(z);if(score>best){best=score;x=z;}}}
C=C.filter(h=>f(h,x)===f(target,x));U=U.filter(z=>z!==x);b-=cost(x);q++;
}
identified+=+(C.length===1);aliasFalse+=+(C.length===1 && f(C[0],9)!==f(target,9)+362880);totalCost+=6-b;queries+=q;trace.push({target,candidates:C.length,cost:6-b,queries:q});
}rows.push({mode,identified,totalCost,queries,scores,aliasFalse,trace});}return rows;}
console.log(JSON.stringify(run(),null,2));