function capSensitivity(origins){
 const atom=[0xaaaa,0xcccc,0xf0f0,0xff00], [a,b,c,d]=atom, p=a^b,q=c&d,r=a|c,u=p^c,v=q&b,w=r^d, targets=[p,q,r,u,v,w,u|d,v^a,w&b,(a&d)^(b|c)];
 // Each level retains functions of minimum operator cost; optimal subtrees suffice for minimum-cost trees.
 const levels=[new Map(atom.map((m,i)=>[m,i]))], seen=new Map(atom.map((m,i)=>[m,{cost:0,tree:i}]));
 for(let n=1;n<=6;n++){let next=new Map();for(let i=0;i<n;i++){let j=n-1-i;if(i>j)continue;for(let [x,l] of levels[i])for(let [y,r] of levels[j])for(let op of ["&","|","^"]){let m=op==="&"?x&y:op==="|"?x|y:x^y;if(!seen.has(m)&&!next.has(m))next.set(m,[op,l,r]);}}
 for(let [m,tree] of next)seen.set(m,{cost:n,tree});levels.push(next);}
 const out=[];for(let o of origins)for(let k=0;k<10;k++){let tm=targets[k],mask=o.support, alternatives=[];for(let [m,v] of seen)if(m!==tm&&(m&mask)===(tm&mask))alternatives.push({m,...v});alternatives.sort((a,b)=>a.cost-b.cost||a.m-b.m);
 out.push({origin:o.id,k,originalCap:o.policies.cold[k].cap,minTargetCost:seen.get(tm).cost,minAlias:alternatives[0]??null,aliasesThrough6:alternatives.length});}
 return {levels:levels.map(x=>x.size),rows:out,checked:seen.size};
}
module.exports=capSensitivity;
