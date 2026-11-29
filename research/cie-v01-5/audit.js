function audit(origins){
const A=[0xaaaa,0xcccc,0xf0f0,0xff00], [a,b,c,d]=A,p=a^b,q=c&d,r=a|c,u=p^c,v=q&b,w=r^d,F=[p,q,r,u,v,w,u|d,v^a,w&b,(a&d)^(b|c)];
const select=(arr,m)=>arr.filter((_,i)=>m>>i&1), val=(f,x)=>f>>x&1, pop=m=>m.toString(2).replace(/0/g,"").length;
const points=mask=>Array.from({length:16},(_,i)=>i).filter(i=>mask>>i&1);
const key=(fs,x)=>fs.reduce((v,f,i)=>v|(val(f,x)<<i),0);
function groups(fs,X){let g=new Map();for(let x of X){let k=key(fs,x);if(!g.has(k))g.set(k,[]);g.get(k).push(x);}return [...g.values()];}
function recover(f,g){return g.every(xs=>xs.every(x=>val(f,x)===val(f,xs[0])));}
function decoder(f,fs,X){let d=new Map();for(let x of X){let k=key(fs,x),y=val(f,x);if(d.has(k)&&d.get(k)!==y)return false;d.set(k,y);}return X.every(x=>d.get(key(fs,x))===val(f,x));}
const levels=[A],seen=new Set(A);
for(let n=1;n<=6;n++){let next=new Set();for(let i=0;i<n;i++){let j=n-1-i;if(i>j)continue;for(let x of levels[i])for(let y of levels[j])for(let m of [x&y,x|y,x^y])if(!seen.has(m))next.add(m);}levels.push([...next]);for(let m of next)seen.add(m);}
const domains=[{id:"FULL",support:65535},...origins], out=[], allX=points(65535);let checks=0;
for(let D of domains){let X=points(D.support),rows=[],prefixes=[],falseCount=0,subsetFalse=0,projectionFalse=0,projectionCases=0;
for(let m=0;m<1024;m++){let fs=select(F,m),g=groups(fs,X),gf=groups(fs,allX);
let local=0,full=0;for(let j=0;j<10;j++){let h=F[j],v=recover(h,g),z=recover(h,gf);if(v!==decoder(h,fs,X)||z!==decoder(h,fs,allX))throw Error("decoder mismatch");checks+=2;if(v)local|=1<<j;if(z)full|=1<<j;if(v&&!z)falseCount++;}
if(local!==full)subsetFalse++;
let candidates=[];for(let am=0;am<16;am++){let ga=groups(select(A,am),X),gaf=groups(select(A,am),allX);let ok=fs.every(f=>recover(f,ga)),okf=fs.every(f=>recover(f,gaf));if(ok){candidates.push(am);projectionCases++;if(!okf)projectionFalse++;}}
let min=Math.min(...candidates.map(pop)),opt=candidates.filter(am=>pop(am)===min);
let row={m,classes:g.length,bits:Math.ceil(Math.log2(g.length)),fullClasses:gf.length,local,full,minAtomWidth:min,optimalAtomMasks:opt,unsafeOptimalMasks:opt.filter(am=>!fs.every(f=>recover(f,groups(select(A,am),allX))))};rows.push(row);
if((m&(m+1))===0){let hCount=0,restricted=new Set();for(let f of seen)if(recover(f,g)){hCount++;restricted.add(f&D.support);}prefixes.push({...row,incumbents:pop(m),grammarGlobalFunctions:hCount,grammarDistinctOnDomain:restricted.size,unrestrictedOnDomain:2**g.length});}
}
out.push({id:D.id,support:D.support,rows,prefixes,falseCount,subsetFalse,projectionFalse,projectionCases});}
return {origins,levels:levels.map(x=>x.length),checks,domains:out};}

console.log(JSON.stringify(audit(require('./inputs.json')),null,2));