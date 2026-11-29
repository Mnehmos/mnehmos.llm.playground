function selector(datasets){
const methods=["all","dp","product","root","recursive"],fields=9;
const train=datasets.filter(d=>d.name.startsWith("stress")),test=datasets.filter(d=>!d.name.startsWith("stress"));
const bin=(d,row)=>{let x=row[1]/d.base**d.k;return x===1?5:x<=.25?0:x<=.5?1:x<=.75?2:x<=.9?3:4;};
const met=(row,i)=>{let j=2+i*fields;return {inspect:row[j]+row[j+1],total:row[j+7]};};
let out=[];
for(let lambda of [.001,.01,.1,1])for(let reps of [1,10,100]){
 let scores=Array.from({length:6},()=>Array(5).fill(0)),counts=Array(6).fill(0),global=Array(5).fill(0),profileInspections=0,profilePathCost=0,profileCases=0,trainComparisons=0;
 const cost=(r,i)=>{let s=met(r,i);return lambda*s.inspect+reps*s.total/r[1];};
 for(let d of train)for(let row of d.rows){let b=bin(d,row);counts[b]++;for(let i=0;i<5;i++){let x=cost(row,i),m=met(row,i);scores[b][i]+=x;global[i]+=x;profileInspections+=m.inspect;profilePathCost+=m.total;profileCases+=row[1];}}
 const argmin=a=>{let j=0;for(let i=1;i<a.length;i++){trainComparisons++;if(a[i]<a[j])j=i;}return j;};
 let table=scores.map((a,i)=>argmin(counts[i]?a:global)),tests=[];
 for(let d of test){let totals=Object.fromEntries([...methods,"learned","hybrid","hindsight"].map(m=>[m,0])),choices=Array(5).fill(0),raw=[];
 for(let row of d.rows){let n=row[1],b=bin(d,row),c=methods.map((_,i)=>cost(row,i)),i=table[b],j=n===1?1:n===d.base**d.k?0:i;for(let m=0;m<5;m++)totals[methods[m]]+=c[m];totals.learned+=c[i]+lambda;totals.hybrid+=c[j]+lambda;totals.hindsight+=Math.min(...c);choices[j]++;raw.push([row[0],b,i,j]);}
 let best=methods.reduce((a,m)=>totals[m]<totals[a]?m:a),saving=totals[best]-totals.hybrid,trainingCost=lambda*(profileInspections+trainComparisons+counts.reduce((a,b)=>a+b,0))+profilePathCost;
 tests.push({name:d.name,totals,best,saving,choices,breakEvenWithFullProfile:saving>0?Math.ceil(trainingCost/saving):null,breakEvenWithInspectionsOnly:saving>0?Math.ceil(lambda*(profileInspections+trainComparisons+counts.reduce((a,b)=>a+b,0))/saving):null,raw});
 }
 out.push({lambda,reps,table:table.map(i=>methods[i]),counts,profileInspections,profilePathCost,profileCases,trainComparisons,tests});
}
return out;}

const fs=require('fs');const datasets=require('./summary.json').map(s=>({...s,rows:JSON.parse(fs.readFileSync(__dirname+'/'+s.name+'.json','utf8'))}));console.log(JSON.stringify(selector(datasets)));