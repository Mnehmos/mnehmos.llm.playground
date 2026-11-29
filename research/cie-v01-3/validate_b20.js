function validate(panel, archived) {
 const N=13, K=169, mod=x=>(x%13+13)%13;
 const bin=(o,a,b)=>[()=>mod(a+b),()=>mod(a-b),()=>mod(a*b),()=>Math.min(a,b),()=>Math.max(a,b),()=>mod(a^b)][o]();
 const consume=(g,z,x,y)=>{switch(g){case 0:return z;case 1:return mod(z*z);case 2:return z<6?2:9;case 3:return mod(3*z+4);case 4:return x<y?z:mod(z+2);case 5:return y===0?0:mod(z*y);}};
 const apply=(i,z,x,y)=>{let o=i>>2,q=(i&2)?y:x;return (i&1)?bin(o,q,z):bin(o,z,q)};
 const pre=(a,p,k)=>{let x=k/13|0,y=k%13,z=bin(p/6|0,x,y);let s=a.steps[1];return apply((p%6)*4+2*s.s+s.r,z,x,y)};
 const raw=(p,k)=>{let x=k/13|0,y=k%13,z=bin(p.steps[0].o,x,y);for(let s of p.steps.slice(1))z=apply(4*s.o+2*s.s+s.r,z,x,y);return consume(p.g,z,x,y)};
 function obs(seed){let a=Array.from({length:169},(_,i)=>i);for(let i=168;i>0;i--){seed=(Math.imul(seed,1664525)+1013904223)>>>0;let j=Math.floor(seed/4294967296*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a.slice(0,16)}
 function evaluate(a,p,g,seq,k){let z=pre(a,p,k),x=k/13|0,y=k%13;for(let i of seq)z=apply(i,z,x,y);return consume(g,z,x,y)}
 function groups(a){let out=[];function walk(seq,code){for(let g=0;g<6;g++){let ps=[];for(let p=0;p<36;p++){let d=seq.length+(g!==a.g)+(p/6|0)!==0; // compute explicitly below
 d=seq.length+Number(g!==a.g)+Number((p/6|0)!==a.steps[0].o)+Number(p%6!==a.steps[1].o);if(d<=3)ps.push(p);}
 if(ps.length)out.push({seq,code,g,ps});}
 if(seq.length<3)for(let i=0;i<24;i++)walk([...seq,i],code*25+i+1);}
 walk([],0);return out;}
 function pack(){let table=new Uint16Array(169*24*13);for(let k=0;k<169;k++)for(let a=0;a<24;a++)for(let z=0;z<13;z++){let v=apply(a,z,k/13|0,k%13);table[(k*24+a)*13+v]|=1<<z;}return table;}
 function solve(t,mode,table,c){let a=t.a,os=obs(t.seed),gs=groups(a),found=[];let pvals=os.map(k=>Array.from({length:36},(_,p)=>pre(a,p,k)));c.binary+=os.length*36*2;
 let bmaps=os.map(()=>new Map()),imaps=os.map(()=>new Map());
 function back(r,g,seq,at,code){let key=g*16000+code,m=bmaps[r];if(m.has(key))return m.get(key);let k=os[r],x=k/13|0,y=k%13,mask=0;
 if(at===seq.length){for(let z=0;z<13;z++){c.consumer++;if(consume(g,z,x,y)===t.y[k])mask|=1<<z;}}
 else {let op=seq[at],pow=25**(seq.length-at-1),tail=code%pow,need=back(r,g,seq,at+1,tail);if(need){let ik=op*8192+need,im=imaps[r];if(im.has(ik))mask=im.get(ik);else{if(mode==="packed"){let n=need;while(n){let low=n&-n,v=31-Math.clz32(low);mask|=table[(k*24+op)*13+v];n^=low;c.unions++;}}else{for(let z=0;z<13;z++){c.binary++;if(need&(1<<apply(op,z,x,y)))mask|=1<<z;}}im.set(ik,mask);c.inverseEntries++;}}}
 m.set(key,mask);return mask;}
 for(let s of gs){if(mode==="direct"){for(let p of s.ps){let ok=true;for(let r=0;r<os.length;r++){let k=os[r],x=k/13|0,y=k%13,z=pvals[r][p];for(let op of s.seq){z=apply(op,z,x,y);c.binary++;}c.consumer++;if(consume(s.g,z,x,y)!==t.y[k]){ok=false;break}}if(ok)found.push(p*100000+s.g*16000+s.code);}}
 else{let remain=s.ps;for(let r=0;r<os.length&&remain.length;r++){let mask=back(r,s.g,s.seq,0,s.code);remain=remain.filter(p=>{c.prefixTests++;return Boolean(mask&(1<<pvals[r][p]))});}for(let p of remain)found.push(p*100000+s.g*16000+s.code);}
 }return found.sort((a,b)=>a-b);}
 const prior=new Map(archived.filter(r=>r.split==="fresh").map(r=>[r.seed,r.ids]));if(prior.size!==48||panel.length!==48)throw Error("panel count "+prior.size+" "+panel.length);
 const timing=[], rows=[];let countTargets=0;for(let t of panel)for(let k=0;k<169;k++){if(raw(t.p,k)!==t.y[k])throw Error("target mismatch");countTargets++;}
 for(let rep=0;rep<2;rep++){for(let mode of (rep%2?["packed","local","direct"]:["direct","local","packed"])){let start=Date.now(),table=mode==="packed"?pack():null,c={binary:table?169*24*13:0,consumer:0,unions:0,prefixTests:0,inverseEntries:0};let equality=0;
 for(let t of panel){let s=solve(t,mode,table,c),expected=prior.get(t.seed);if(s.length!==expected.length||s.some((v,i)=>v!==expected[i]))throw Error("survivor mismatch "+mode+" "+t.seed+" "+s.length+" "+expected.length);equality++;
 if(rep===0&&mode==="direct"){let behaviors=new Set(),trueCount=0;for(let id of s){let p=id/100000|0,g=(id%100000)/16000|0,code=(id%100000)%16000,seq=[];while(code){seq.unshift(code%25-1);code=code/25|0;}let y=Array.from({length:169},(_,k)=>evaluate(t.a,p,g,seq,k));let str=y.join(",");behaviors.add(str);if(y.every((v,k)=>v===t.y[k]))trueCount++;}rows.push({seed:t.seed,depth:t.depth,syntaxes:s.length,behaviors:behaviors.size,trueCount,ids:s});}}
 timing.push({rep,mode,ms:Date.now()-start,packedBytes:table?.byteLength??0,equality,...c,includesBehaviorAudit:rep===0&&mode==="direct"});
 }}
 return {targetChecks:countTargets, timing,rows};
}
module.exports=validate;
