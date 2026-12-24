// Carrying a full mug, as a Markov decision process. States: steady, wobbling, spilled. Actions: slow, fast.
export const S=['steady','wobbling','spilled'],A=['slow','fast'],T=4;
// w: chance that going fast makes the mug wobble. spill: reward per step once it is spilled.
export const reward=(s,a,spill)=>s===2?spill:a?2:1;
export const next=(s,a,w)=>s===2?[[2,1]]:s===0?(a?[[0,1-w],[1,w]]:[[0,1]]):(a?[[1,.5],[2,.5]]:[[0,1]]);
// policy: [chance of fast when steady, chance of fast when wobbling]. Once spilled there is only one thing to do.
export const pi=(s,a,p)=>s===2?(a?0:1):a?p[s]:1-p[s];
// every possible run s1,a1,...,s4,a4 with its probability and total reward
export function runs(p,w,spill){const out=[];const go=(s,t,pr,R,tr)=>{for(const a of[0,1]){const q=pr*pi(s,a,p);if(!q)continue;const r=R+reward(s,a,spill),k=[...tr,[s,a]];if(t===T){out.push({tr:k,p:q,R:r});continue}for(const[n,x]of next(s,a,w))if(x)go(n,t+1,q*x,r,k)}};go(0,1,1,0,[]);return out}
// state-action marginals: mu[t][s][a], from one step of the chain at a time
export function marginals(p,w){const mu=[];let m=[1,0,0];for(let t=0;t<T;t++){const x=m.map((v,s)=>[v*pi(s,0,p),v*pi(s,1,p)]);mu.push(x);const n=[0,0,0];x.forEach((v,s)=>v.forEach((q,a)=>{if(q)for(const[k,y]of next(s,a,w))n[k]+=q*y}));m=n}return mu}
export const J=(p,w,spill)=>marginals(p,w).reduce((j,x)=>j+x.reduce((a,v,s)=>a+v[0]*reward(s,0,spill)+v[1]*reward(s,1,spill),0),0);
export function sample(p,w,u){let s=0;const tr=[];for(let t=0;t<T;t++){const a=u()<pi(s,1,p)?1:0;tr.push([s,a]);let r=u();for(const[n,x]of next(s,a,w))if((r-=x)<0){s=n;break}}return tr}
export function prob(tr,p,w){let q=1;const f=[];tr.forEach(([s,a],t)=>{f.push(pi(s,a,p));if(t<tr.length-1)f.push((next(s,a,w).find(x=>x[0]===tr[t+1][0])??[0,0])[1])});return{f,p:f.reduce((a,b)=>a*b,1)}}
