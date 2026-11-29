function runB20(panel,mode,limit=0){
 const ids=Array.from({length:169},(_,i)=>i),grid=ids.map(i=>[Math.floor(i/13),i%13]),mod=x=>(x%13+13)%13;
 const ops=[(a,b)=>mod(a+b),(a,b)=>mod(a-b),(a,b)=>mod(a*b),Math.min,Math.max,(a,b)=>mod(a^b)];
 const G=[h=>h,h=>mod(h*h),h=>h<6?2:9,h=>mod(3*h+4),(h,x,y)=>x<y?h:mod(h+2),(h,x,y)=>y===0?0:mod(h*y)];
 const actions=[];for(let o=0;o<6;o++)for(let s=0;s<2;s++)for(let r=0;r<2;r++)actions.push({o,s,r});
 const prefixes=Array.from({length:36},(_,i)=>[Math.floor(i/6),i%6]),bits=prefixes.map((_,i)=>1n<<BigInt(i));
 const sequences=[[{code:0,seq:[]}]];
 for(let l=1;l<=3;l++)sequences.push(sequences[l-1].flatMap(q=>actions.map((_,i)=>({code:q.code*25+i+1,seq:[...q.seq,i]}))));
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function sh(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const pick=(a,r)=>a[Math.floor(r()*a.length)];
 function binary(o,a,b,c){if(c)c.binary++;return ops[o](a,b)}
 function consume(g,z,x,y,c){if(c)c.consumer++;return G[g](z,x,y)}
 function app(a,z,x,y,c){let q=a.s?y:x;return a.r?binary(a.o,q,z,c):binary(a.o,z,q,c)}
 function pre(a,p,k,c){const [x,y]=grid[k];let z=binary(prefixes[p][0],x,y,c);return app({...a.steps[1],o:prefixes[p][1]},z,x,y,c)}
 function prog(a,p,g,seq,k,c){const [x,y]=grid[k];let z=pre(a,p,k,c);for(const i of seq)z=app(actions[i],z,x,y,c);return consume(g,z,x,y,c)}
 function groups(a,rad){let all=[];for(let l=0;l<=rad;l++)for(let g=0;g<6;g++){let b=rad-l-(g!==a.g);if(b<0)continue;let elig=prefixes.map((p,i)=>({i,cost:(p[0]!==a.steps[0].o)+(p[1]!==a.steps[1].o)})).filter(p=>p.cost<=b).map(p=>p.i),mask=elig.reduce((z,p)=>z|bits[p],0n);
 for(const s of sequences[l])all.push({g,...s,elig,mask})}return all}
 const id=(p,g,code)=>p*100000+g*16000+code;
 function decode(n){const p=Math.floor(n/100000),g=Math.floor((n%100000)/16000),code=(n%100000)%16000,seq=[];for(let k=code;k;k=Math.floor(k/25))seq.unshift(k%25-1);if(seq.some(i=>i<0||i>=24)||id(p,g,code)!==n)throw Error("decode");return {p,g,seq}}
 function edits(p){let a=[];for(let j=0;j<p.steps.length;j++)for(let o=0;o<6;o++)if(o!==p.steps[j].o)a.push({cat:0,p:{g:p.g,steps:p.steps.map((s,i)=>i===j?{...s,o}:s)}});
 for(let g=0;g<6;g++)if(g!==p.g)a.push({cat:1,p:{g,steps:p.steps}});
 for(const s of actions)a.push({cat:2,p:{g:p.g,steps:[...p.steps,s]}});return a}
 const anchor=r=>({g:Math.floor(r()*6),steps:[{o:Math.floor(r()*6),s:0,r:0},{o:Math.floor(r()*6),s:r()<.5?0:1,r:r()<.5?0:1}]});
 function raw(p,k,c){const [x,y]=grid[k];let z=binary(p.steps[0].o,x,y,c);for(let j=1;j<p.steps.length;j++)z=app(p.steps[j],z,x,y,c);return consume(p.g,z,x,y,c)}
 function count(){return {binary:0,consumer:0,forwardLookups:0,forwardHits:0,forwardEntries:0,preimageLookups:0,preimageHits:0,preimageEntries:0,inverseLookups:0,inverseHits:0,inverseEntries:0,indexBuilds:0,indexEntries:0,unionLookups:0,unionHits:0,unionEntries:0,bitUnions:0,bitIntersections:0,stateTests:0,groups:0,pairs:0,rowTests:0,outputDecodes:0,hybridGroups:0}}
 const offline={binary:0,consumer:0,attempts:0,rejected:0,candidateChecks:0};const used=new Set(),r=rng(200020),fresh=[];
 function make(cats,seed){for(let z=0;z<10000;z++){offline.attempts++;let a=anchor(r),p=a;for(const cat of cats)p=pick(edits(p).filter(e=>e.cat===cat),r).p;const y=ids.map(k=>raw(p,k,offline)),str=y.join(",");if(used.has(str)){offline.rejected++;continue}
 let low=false;for(const s of groups(a,cats.length-1)){for(const q of s.elig){offline.candidateChecks++;if(ids.every(k=>prog(a,q,s.g,s.seq,k,offline)===y[k])){low=true;break}}if(low)break}
 if(low){offline.rejected++;continue}used.add(str);return {a,p,y,depth:cats.length,cats,seed}}throw Error("generation cap")}
 const pairs=[[0,1],[0,2],[2,0],[1,2],[2,2]],triples=[[2,2,2],[0,1,2],[2,0,2],[2,1,2]];
 function syntaxKey(p){return p.g+":"+p.steps.map(s=>[s.o,s.s,s.r].join("")).join(".")}
 function syntax(a,p,g,seq){return {g,steps:[{...a.steps[0],o:prefixes[p][0]},{...a.steps[1],o:prefixes[p][1]},...seq.map(i=>actions[i])]}}
 const graphAudit=[];
 for(const t of []){let seen=new Set([syntaxKey(t.a)]),front=[t.a];for(let d=1;d<=3;d++){let next=[];for(const p of front)for(const e of edits(p)){let k=syntaxKey(e.p);if(!seen.has(k)){seen.add(k);next.push(e.p)}}front=next}
 let canon=new Set();for(const s of groups(t.a,3))for(const p of s.elig)canon.add(syntaxKey(syntax(t.a,p,s.g,s.seq)));
 if(canon.size!==seen.size||[...canon].some(k=>!seen.has(k)))throw Error("canonical reachability mismatch");
 graphAudit.push({seed:t.seed,graph:seen.size,canonical:canon.size,depth3Frontier:front.length})}
 const basis=limit?new Uint16Array(169*24*13):null,ready=limit?new Uint8Array(169*24):null;let builds=0,setupCalls=0,ors=0;function build(k,op){let j=k*24+op;if(ready[j])return;let [x,y]=grid[k];for(let z=0;z<13;z++){let v=app(actions[op],z,x,y,null);basis[j*13+v]|=1<<z;setupCalls++}ready[j]=1;builds++}if(limit===2)for(let k=0;k<169;k++)for(let op=0;op<24;op++)build(k,op);const persistent=new Map();let peak=0,hits=0,misses=0,evictions=0;
 function solve(t,mode){
 const a=t.a,obs=sh(ids,rng(t.seed)).slice(0,16),y=obs.map(k=>t.y[k]),c=count(),gs=groups(a,3),found=[];
 const fcache=obs.map(()=>new Map()), pcache=obs.map(()=>new Map()), icache=obs.map(()=>new Map()), ucache=obs.map(()=>new Map()), idx=obs.map(()=>null);
 function F(row,p,code){let k=p*16000+code,m=fcache[row];c.forwardLookups++;if(m.has(k)){c.forwardHits++;return m.get(k)}
 let z;if(!code)z=pre(a,p,obs[row],c);else{const [x,y]=grid[obs[row]];z=app(actions[code%25-1],F(row,p,Math.floor(code/25)),x,y,c)}
 m.set(k,z);c.forwardEntries++;return z}
 function inverse(row,op,mask){let k=op*8192+mask,m=icache[row];c.inverseLookups++;if(m.has(k)){c.inverseHits++;return m.get(k)}
 if(limit){build(obs[row],op);let out=0,j=(obs[row]*24+op)*13;for(let v=mask;v;v&=v-1){out|=basis[j+31-Math.clz32(v&-v)];ors++}m.set(k,out);c.inverseEntries++;return out}let pk=obs[row]*196608+k;if(limit&&persistent.has(pk)){hits++;let v=persistent.get(pk);m.set(k,v);c.inverseEntries++;return v}if(limit)misses++;let out=0;const [x,y]=grid[obs[row]];for(let z=0;z<13;z++){let v=app(actions[op],z,x,y,c);c.stateTests++;if(mask&(1<<v))out|=1<<z}
 if(limit){if(persistent.size>=limit){persistent.delete(persistent.keys().next().value);evictions++}persistent.set(pk,out);peak=Math.max(peak,persistent.size)}m.set(k,out);c.inverseEntries++;return out}
 function B(row,g,code,len){let k=g*16000+code,m=pcache[row];c.preimageLookups++;if(m.has(k)){c.preimageHits++;return m.get(k)}
 let out=0;if(!len){const [x,y0]=grid[obs[row]];for(let z=0;z<13;z++){c.stateTests++;if(consume(g,z,x,y0,c)===y[row])out|=1<<z}}
 else{let pow=25**(len-1),op=Math.floor(code/pow)-1,tail=code%pow;let m0=B(row,g,tail,len-1);out=m0?inverse(row,op,m0):0}
 m.set(k,out);c.preimageEntries++;return out}
 function I(row,mask){let m=ucache[row];c.unionLookups++;if(m.has(mask)){c.unionHits++;return m.get(mask)}
 if(!idx[row]){let a0=Array(13).fill(0n);for(let p=0;p<36;p++){let z=F(row,p,0);a0[z]|=bits[p];c.bitUnions++}idx[row]=a0;c.indexBuilds++;c.indexEntries+=13}
 let b=0n;for(let z=0;z<13;z++)if(mask&(1<<z)){b|=idx[row][z];c.bitUnions++}m.set(mask,b);c.unionEntries++;return b}
 function check(p,s,cached){for(let i=0;i<obs.length;i++){c.rowTests++;let v;if(cached){const [x,y0]=grid[obs[i]];v=consume(s.g,F(i,p,s.code),x,y0,c)}else v=prog(a,p,s.g,s.seq,obs[i],c);if(v!==y[i])return false}return true}
 for(const s of gs){c.groups++;c.pairs+=s.elig.length;
 if(mode==="direct"||mode==="forward-cache"||(mode==="hybrid"&&s.elig.length<=2)){
 if(mode==="hybrid")c.hybridGroups++;for(const p of s.elig)if(check(p,s,mode!=="direct"))found.push(id(p,s.g,s.code))
 }else{let b=s.mask;for(let i=0;i<obs.length;i++){c.rowTests++;const m=B(i,s.g,s.code,s.seq.length);b&=I(i,m);c.bitIntersections++;if(!b)break}
 if(b)for(const p of s.elig){c.outputDecodes++;if(b&bits[p])found.push(id(p,s.g,s.code))}}
 }
 found.sort((a,b)=>a-b);return {mode,found,c}
 }
 function audit(t,found){let c={binary:0,consumer:0},truth=0,beh=new Set(),verified=0;const obs=sh(ids,rng(t.seed)).slice(0,16),exam=ids.filter(k=>!obs.includes(k));for(const n of found){const {p,g,seq}=decode(n);
 const pred=exam.map(k=>prog(t.a,p,g,seq,k,c));verified+=pred.length;beh.add(pred.join(","));if(pred.every((v,i)=>v===t.y[exam[i]]))truth++}
 return {survivors:found.length,truth,behaviors:beh.size,accept:beh.size===1,correct:beh.size===1&&truth===found.length,ambiguous:beh.size>1,empty:!found.length,verification:c,verified}}
 const rows=[],survivorSets=[];
 function runPanel(panel,split,modes){for(let j=0;j<panel.length;j++){let t=panel[j],rr=modes.map(m=>solve(t,m));let base=rr[0].found;for(let r of rr)if(r.found.length!==base.length||r.found.some((v,i)=>v!==base[i]))throw Error("solver set mismatch "+split+" "+j);
 let q=audit(t,base);if(t.depth<=3&&!q.truth)throw Error("true reachable target lost");if(t.depth>3&&q.truth)throw Error("negative target reached");
 survivorSets.push({split,j,seed:t.seed,depth:t.depth,ids:base});
 for(const r of rr)rows.push({split,j,seed:t.seed,depth:t.depth,mode:r.mode,...q,...r.c})}}
 runPanel(panel,"fresh",[mode]); let summary=[];for(const split of ["fresh","B19-replay"])for(const mode of ["direct","forward-cache","backward","hybrid"])for(const depth of [0,2,3,4]){const rr=rows.filter(x=>x.split===split&&x.mode===mode&&(!depth||x.depth===depth));if(!rr.length)continue;let z=k=>rr.reduce((s,x)=>s+Number(x[k]),0);let c={split,mode,depth,n:rr.length,nonempty:rr.length-z("empty"),accepted:z("accept"),correct:z("correct"),falseAccept:z("accept")-z("correct"),ambiguous:z("ambiguous"),trueCandidateTasks:rr.filter(x=>x.truth>0).length,survivors:z("survivors"),trueSyntax:z("truth"),distinctBehaviors:z("behaviors"),verificationCalls:rr.reduce((s,x)=>s+x.verification.binary+x.verification.consumer,0)};for(const k of Object.keys(count()))c[k]=z(k);summary.push(c)}
 return {cache:{builds,setupCalls,ors,bytes:limit?basis.byteLength+ready.byteLength:0},protocol:{fresh:fresh.length,historical:0,offline,graphAudit,observations:16,exam:153,radius:3},summary,rows,fresh,survivorSets};
}



module.exports=runB20;
