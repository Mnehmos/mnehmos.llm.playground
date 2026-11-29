function run(){
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), basis=Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>+(i===j))), exam=Array.from({length:81},(_,i)=>basis.map((_,j)=>Math.floor(i/3**j)%3-1));
let out=[];
for(const mode of ['dedicated','discovery','oracle','shared']) {
let tasks=0,full=0,fits=0,featureWrites=0,readoutWrites=0,checks=0,fail=0;
for(let seed=1;seed<=32;seed++){
let s=seed;const rand=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s>>>16)%7-3};
let h=[...basis.map(x=>x.slice()),...basis.map(()=>basis.map(rand))], w=[Array(8).fill(1)], targets=[basis.map((_,j)=>h.reduce((a,v)=>a+v[j],0))], acquired=0;
for(let t=0;t<4;t++){
const target=basis.map(rand); if(mode==='dedicated')continue;
let row=Array(8).fill(0);
if(mode==='shared'){for(let j=0;j<4;j++){row[j]=target[j];readoutWrites++;}}
else{
let slot=4+t, coeff=null;
if(mode==='discovery'){
// Fit candidate using observed basis responses of the first four units.
// Search only not-yet-reused slots; exact residual test.
for(let j=4+t;j<8;j++){fits++;let c=basis.map(x=>dot(h[j],x));if(h[j].every((v,k)=>v===c[k])){slot=j;coeff=c;break;}}
}else coeff=h[slot].slice();
if(!coeff)continue;
for(const r of w){let old=r[slot];for(let j=0;j<4;j++){r[j]+=old*coeff[j];readoutWrites++;}r[slot]=0;readoutWrites++;}
h[slot]=target.slice();featureWrites+=4;row[slot]=1;readoutWrites++;
}
w.push(row);targets.push(target);let ok=true;
for(let j=0;j<w.length;j++)for(const x of exam){checks++;if(w[j].reduce((a,v,k)=>a+v*dot(h[k],x),0)!==dot(targets[j],x))ok=false;}
if(ok){tasks++;acquired++;}else fail++;
}
if(acquired===4)full++;
}
out.push({mode,tasks,full,fits,featureWrites,readoutWrites,checks,fail});
}return out;
}
console.log(JSON.stringify(run(),null,2));