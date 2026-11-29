function refinement(origins){
const [a,b,c,d]=[0xaaaa,0xcccc,0xf0f0,0xff00],p=a^b,q=c&d,r=a|c,u=p^c,v=q&b,w=r^d,F=[p,q,r,u,v,w,u|d,v^a,w&b,(a&d)^(b|c)];
const pop=m=>m.toString(2).replace(/0/g,"").length;
let result=[];
for(let D of [{id:"FULL",support:65535},...origins]){
let X=Array.from({length:16},(_,i)=>i).filter(i=>D.support>>i&1),labels=X.map(x=>F.reduce((z,f,i)=>z|((f>>x&1)<<i),0)),rows=[],hist={},saved=0,naive=0,zero=0,maxSave=0,examples=[];
for(let m=0;m<1024;m++){let remaining=1023^m;for(let s=remaining;;s=(s-1)&remaining){
let n=m|s,g=new Map();for(let y of labels){let k=y&m;if(!g.has(k))g.set(k,new Map());let t=g.get(k);if(!t.has(y&n))t.set(y&n,t.size);}
let width=Math.ceil(Math.log2(Math.max(...[...g.values()].map(x=>x.size)))),cost=pop(s),back=new Map();
for(let y of labels){let k=y&m,idx=g.get(k).get(y&n),encoded=k*16+idx;if(idx>=2**width||back.has(encoded)&&back.get(encoded)!==(y&n))throw Error("collision");back.set(encoded,y&n);}
if(width>cost)throw Error("bound");let delta=cost-width;saved+=delta;naive+=cost;if(cost&&width===0)zero++;if(delta>maxSave){maxSave=delta;examples=[{m,n,width,cost}];}else if(delta===maxSave&&examples.length<5)examples.push({m,n,width,cost});
let key=cost+":"+width;hist[key]=(hist[key]||0)+1;rows.push([m,n,width]);if(s===0)break;}}
result.push({id:D.id,pairs:rows.length,saved,naive,zero,maxSave,examples,hist,rows});}
return result;}

console.log(JSON.stringify(refinement(require('./inputs.json'))));