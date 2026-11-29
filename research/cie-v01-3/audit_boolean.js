function auditBoolean(origins) {
 const ev=(t,s)=>{if(Number.isInteger(t))return (s>>t)&1;let l=ev(t[1],s),r=ev(t[2],s);switch(t[0]){case "&":return l*r;case "|":return Math.max(l,r);case "^":return Number(l!==r);default:throw Error("bad op");}};
 const target=(k,s)=>{const a=s&1,b=(s>>1)&1,c=(s>>2)&1,d=(s>>3)&1;const p=Number(a!==b),q=c*d,r=Math.max(a,c),u=Number(p!==c),v=q*b,w=Number(r!==d);return [p,q,r,u,v,w,Math.max(u,d),Number(v!==a),w*b,Number(a*d!==Math.max(b,c))][k];};
 const table=t=>Array.from({length:16},(_,s)=>ev(t,s)).reduce((m,v,s)=>m|(v<<s),0);
 const levels=[new Map([0,1,2,3].map(a=>[table(a),a]))];
 for(let n=1;n<=3;n++){let m=new Map();for(let i=0;i<n;i++)for(let [x,l] of levels[i])for(let [y,r] of levels[n-i-1])for(let op of ["&","|","^"]){let z=op==="&"?x&y:op==="|"?x|y:x^y;if(!m.has(z))m.set(z,[op,l,r]);}levels.push(m);}
 const rows=[],failures=[],ambiguity=[];let all=0,panel=0,obs=0;
 for(let R of origins){let support=new Set(R.pre.map(r=>r.sig)),mask=[...support].reduce((m,s)=>m|(1<<s),0);if(mask!==R.support)throw Error("support mismatch");
 for(let [policy,ts] of Object.entries(R.policies))for(let t of ts){for(let s=0;s<16;s++){all++;if(ev(t.chosen.tree,s)!==target(t.k,s))failures.push([R.id,policy,t.k,s]);}for(let r of R.pre){panel++;if(ev(t.chosen.tree,r.sig)!==target(t.k,r.sig))throw Error("panel");}for(let [s,y] of t.obs){obs++;if(y!==target(t.k,s))throw Error("observation");}if((table(t.chosen.tree)&mask)!==t.chosen.mask)throw Error("mask");rows.push({origin:R.id,policy,k:t.k,cap:t.cap});}
 for(let t of R.policies.cold){let tm=Array.from({length:16},(_,s)=>target(t.k,s)).reduce((m,y,s)=>m|(y<<s),0),survivors=new Map();for(let n=0;n<=t.cap;n++)for(let [m,tree] of levels[n])if((m&mask)===(tm&mask))survivors.set(m,tree);
 let witness=[...survivors].find(([m])=>m!==tm);ambiguity.push({origin:R.id,k:t.k,cap:t.cap,semanticSurvivors:survivors.size,missing:[...Array(16).keys()].filter(s=>!support.has(s)),witness:witness?{mask:witness[0],tree:witness[1],diff:[...Array(16).keys()].filter(s=>(tm^witness[0])&(1<<s))}:null});}
 }
 return {rows,all,panel,obs,failures,levelCounts:levels.map(x=>x.size),ambiguity};
}
module.exports=auditBoolean;
