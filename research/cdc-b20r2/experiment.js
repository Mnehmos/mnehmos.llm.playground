function experiment(){
const bit=(f,x)=>f>>x&1;let total=0,relax=0,empty=0,witness=null;
for(let a=0;a<16;a++)for(let b=0;b<16;b++)for(let g=0;g<16;g++){
// shared Boolean parameter p, two branches a(x,p), b(x,p), reconverge g
let tables=[0,1].map(p=>Array.from({length:2},(_,x)=>bit(g,2*bit(a,2*x+p)+bit(b,2*x+p))));
for(let y=0;y<4;y++){let target=[bit(y,0),bit(y,1)],direct=[0,1].filter(p=>tables[p].every((v,x)=>v===target[x]));let join=[0,1].filter(p=>target.every((v,x)=>{let left=bit(a,2*x+p),right=bit(b,2*x+p);return bit(g,2*left+right)===v}));if(String(direct)!==String(join))throw Error("join");let marginal=target.every((v,x)=>[0,1].some(p=>[0,1].some(q=>bit(g,2*bit(a,2*x+p)+bit(b,2*x+q))===v)));total++;if(!direct.length){empty++;if(marginal){relax++;witness??={a,b,g,target,tables}}}}
}
let pairs=0,disconnected=0,connected=0,example=null;for(let f=0;f<256;f++)for(let s=0;s<8;s++)for(let t=s+1;t<8;t++)if(bit(f,s)===bit(f,t)){pairs++;let seen=new Set([s]),q=[s];while(q.length){let v=q.pop();for(let i=0;i<3;i++){let w=v^(1<<i);if(!seen.has(w)&&bit(f,w)===bit(f,s)){seen.add(w);q.push(w)}}}if(seen.has(t))connected++;else{disconnected++;example??={f,s,t}}}
return {dag:{total,empty,relax,witness},preservation:{pairs,connected,disconnected,example}}
}
console.log(JSON.stringify(experiment()));