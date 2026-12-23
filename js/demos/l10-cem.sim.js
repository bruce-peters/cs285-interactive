// Plan T waypoints (2T numbers) from START to GOAL past three mugs. The plan A is scored by J(A) = -(cost), and only the score is used.
export const START=[-1.65,.55],GOAL=[1.65,-.35],MUGS=[[-.55,.1],[.35,-.5],[.45,.65]],HIT=.34,BOX=[1.8,1.1];
// cost: summed squared step length times the number of steps (short and even), plus 6 per unit of path inside a mug's circle
export function cost(A){const n=A.length/2;let px=START[0],pz=START[1],len=0,bad=0;
  for(let i=0;i<=n;i++){const x=i<n?A[2*i]:GOAL[0],z=i<n?A[2*i+1]:GOAL[1],dx=x-px,dz=z-pz,L=Math.hypot(dx,dz);len+=L*L;const m=Math.max(2,Math.ceil(L/.06));
    for(let j=0;j<m;j++){const X=px+dx*(j+.5)/m,Z=pz+dz*(j+.5)/m;for(const q of MUGS){const d=Math.hypot(X-q[0],Z-q[1]);if(d<HIT)bad+=L/m*(1+2*(HIT-d)/HIT)}}px=x;pz=z}
  return len*(n+1)+6*bad}
// The path up to the first touch of a mug (gripper radius included), and whether it touched.
export function follow(A){const n=A.length/2,P=[START];let p=START;for(let i=0;i<=n;i++){const q=i<n?[A[2*i],A[2*i+1]]:GOAL;for(let j=1;j<=40;j++){const x=p[0]+(q[0]-p[0])*j/40,z=p[1]+(q[1]-p[1])*j/40;if(MUGS.some(o=>Math.hypot(x-o[0],z-o[1])<HIT-.02)){P.push([x,z]);return{P,hit:true}}}P.push(q);p=q}return{P,hit:false}}
export const touches=A=>follow(A).hit;
const SD0=.8;
// Cross-entropy method. Returns one record per round: samples, elites, and the refitted Gaussian.
export function cem({T,N,M,rounds,rng,seed=1}){const u=rng(seed),d=2*T,H=[];let mu=Array(d).fill(0),sd=Array(d).fill(SD0),best=1e9,bestA=null;
  for(let k=0;k<rounds;k++){const S=Array.from({length:N},()=>{const A=mu.map((m,i)=>m+sd[i]*u.normal());return{A,c:cost(A)}}).sort((a,b)=>a.c-b.c),E=S.slice(0,M);if(S[0].c<best){best=S[0].c;bestA=S[0].A}
    const m2=mu.map((_,i)=>E.reduce((s,e)=>s+e.A[i],0)/M),s2=mu.map((_,i)=>Math.sqrt(E.reduce((s,e)=>s+(e.A[i]-m2[i])**2,0)/M));
    H.push({S,M,from:{mu,sd},mu:m2,sd:s2,best,bestA,c:cost(m2)});mu=m2;sd=s2}
  return H}
// Random shooting: same first distribution, never refitted. best[k] is the best cost after (k+1)*N samples.
export function shoot({T,N,rounds,rng,seed=1}){const u=rng(seed),d=2*T,out=[];let best=1e9,A=null;for(let k=0;k<rounds;k++){for(let i=0;i<N;i++){const a=Array.from({length:d},()=>SD0*u.normal()),c=cost(a);if(c<best){best=c;A=a}}out.push({best,A})}return out}
