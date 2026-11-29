function run(){
const results=[];
for(const mode of ["direct","reorganize","sham","unrestricted"])for(const budget of [1,2]){
let qualified=0, retained=0, checks=0;
for(let k=-16;k<=16;k++){if(!k)continue;
let states=[[.5,.5,0]];
for(let t=0;t<budget;t++){
let next=[];
for(const [a,b,d] of states){
next.push([a,b,d]);
if(mode==="reorganize")next.push([a+b,0,d]);
if(b===0||mode==="unrestricted")next.push([a,b,k]);
}
states=next;
}
let success=false;
for(const [a,b,d] of states){
let old=true,fresh=true;
for(let x=-7;x<=7;x++)for(let z=-31;z<=31;z++){checks++;old=old&&a*x+b*x===x;fresh=fresh&&d*z===k*z;}
if(!old)throw Error("retention");
success=success||(old&&fresh);
}
retained++;qualified+=Number(success);
}
results.push({mode,budget,qualified,retained,checks});
}return results;
}
console.log(JSON.stringify(run(),null,2));