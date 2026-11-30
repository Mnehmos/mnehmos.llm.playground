// Run with node audit.js path/to/IM-H.v2.pt path/to/IM-T.v3.pt
// Float64 independent implementation, not PyTorch bitwise parity. Reads uncompressed pinned storage layout; not generic pickle loader.
function audit(name,b){
 let d=new DataView(b.buffer,b.byteOffset,b.byteLength),u16=i=>d.getUint16(i,true),u32=i=>d.getUint32(i,true),str=(i,n)=>String.fromCharCode(...b.slice(i,i+n));let e=b.length-22;while(u32(e)!==0x06054b50)e--;let i=u32(e+16),w={},pickle="";
 for(let j=0;j<u16(e+10);j++){let n=u16(i+28),x=u16(i+30),c=u16(i+32),l=u32(i+42),s=l+30+u16(l+26)+u16(l+28),k=str(i+46,n),len=u32(i+20);if(u16(i+10)!==0)throw Error("compressed");if(k.endsWith("data.pkl"))pickle=str(s,len);let match=k.match(/\/data\/(\d+)$/);if(match)w[+match[1]]=Array.from({length:len/4},(_,j)=>d.getFloat32(s+4*j,true));i+=46+n+x+c}
 const H=name.includes("-H"),m=H?3:2,expected=H?[27,192,16,48,3,108,6]:[18,352,32,1024,32,192,6];if(expected.some((n,i)=>w[i].length!==n))throw Error("storage shape");if(!(H?pickle.includes("base.r1.weight")&&pickle.includes("base.head.weight"):pickle.includes("base.hidden.0.weight")&&pickle.includes("base.out.weight")))throw Error("state dict");
 const codes=Array.from({length:9},(_,i)=>w[0].slice(i*m,(i+1)*m)),relu=x=>Math.max(0,x),argmax=x=>x.indexOf(Math.max(...x)),sq=(a,b)=>a.reduce((s,x,i)=>s+(x-b[i])**2,0);
 function lin(x,wi,bi){return w[bi].map((b,i)=>x.reduce((s,v,j)=>s+v*w[wi][i*x.length+j],b))}
 function cell(op,a,b,c,f,l,s){let x=[...Array.from({length:4},(_,i)=>+(i===op)),a,b,c,f,l,...s],h=lin(x,1,2).map(relu),o,raw;
 if(H){let g=lin(h,3,4).map(x=>1/(1+Math.exp(-x))),t=g.reduce((a,b)=>a+b,0),r=[relu(t),relu(t-1),relu(t-2)],p=r[0]-2*r[1]+2*r[2],q=r[1]-r[2];o=lin([...h,p,q],5,6);raw=[q,...o.slice(4).map(Math.tanh)]}
 else{o=lin(lin(h,3,4).map(relu),5,6);raw=o.slice(4).map(Math.tanh)}
 return {o,raw}}
 function refstep(op,s,a,b,c,f,l){if(op<2){let t=op===0?a+b+s:a+1-b+s+f;return [Math.floor(t/2),t%2]}if(op===3)return [0,c?a:b];if(a!==b)s=l?(a>b?0:2):(a>b?2:0);return [s,s]}
 function run(op,mode){let start=op===2?1:0,queue=[[-1,start,1]],seen=new Set(),bad=0,firstBad=null,edges=0,margin=Infinity,ratio=Infinity,r2=Infinity,rinf=Infinity,witness=null,relations={};
 while(queue.length){let [id,s,f]=queue.pop(),key=[id,s,f].join();if(seen.has(key))continue;seen.add(key);(relations[id]??=new Set()).add(s);
 for(let a of [0,1])for(let b of [0,1])for(let c of mode==="variable"?[0,1]:[+mode])for(let l of [0,1]){
 edges++;let [ns,y]=refstep(op,s,a,b,c,f,l),{o,raw}=cell(op,a,b,c,f,l,id<0?Array(m).fill(0):codes[id]),ds=codes.map(z=>sq(raw,z)),k=ds.indexOf(Math.min(...ds)),marg=op===2?l?o[1+y]-Math.max(...o.slice(1,4).filter((_,i)=>i!==y)):Infinity:o[0]*(y?1:-1);
 margin=Math.min(margin,marg);let ok=op===2?(!l||argmax(o.slice(1,4))===y):+(o[0]>0)===y;if(!ok){bad++;firstBad??={id,s,a,b,c,f,l,y,o}}
 if(!l){queue.push([k,ns,0]);let sorted=ds.slice().sort((a,b)=>a-b);ratio=Math.min(ratio,Math.sqrt(sorted[1]/Math.max(sorted[0],1e-24)));for(let j=0;j<codes.length;j++)if(j!==k){let dif=codes[j].map((v,i)=>v-codes[k][i]),norm2=Math.sqrt(dif.reduce((a,b)=>a+b*b,0)),norm1=dif.reduce((a,b)=>a+Math.abs(b),0),gap=ds[j]-ds[k],rr=gap/(2*norm2),ri=gap/(2*norm1);if(rr<r2){r2=rr;witness={op,mode,id,s,a,b,c,f,l,k,j,raw,normal:dif.map(x=>x/norm2),radius:rr}}rinf=Math.min(rinf,ri)}}
 }}
 let nearest=z=>{let q=codes.map(c=>sq(z,c));return q.indexOf(Math.min(...q))};let probe=[.99,1.01].map(scale=>nearest(witness.raw.map((v,i)=>v+scale*witness.radius*witness.normal[i])));
 return {op:["ADD","SUB","CMP","SEL"][op],mode,states:seen.size,edges,bad,firstBad,margin,ratio,r2,rinf,probe,expected:[witness.k,witness.j],witness,ambiguousCodeCount:Object.values(relations).filter(s=>s.size>1).length}}
 let runs=[];for(let op=0;op<4;op++)for(let mode of ["0","1","variable"])runs.push(run(op,mode));return {name,runs}}
const fs=require('fs');console.log(JSON.stringify(process.argv.slice(2).map(p=>audit(require('path').basename(p,'.pt'),fs.readFileSync(p))),null,2));
