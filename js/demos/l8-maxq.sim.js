// Clip 5: four ways to find max_a Q(s,a) when the action is a list of real numbers. Q here is a fixed toy critic over where to grasp.
export const X=1.6,Z=.95,LIM=[X,Z,1,1,1,1,1,1,1,1],MUG={at:[-.75,.15],w:.4,h:.5},BOLT={at:[.95,-.3],w:.25,h:.95};
// extra action numbers (yaw, height, finger opening, ...) each scale the value down when they are off
const EX=[.3,-.2,.1,-.4,.25,0,-.15,.35],WX=.5,g=(a,b)=>Math.exp(-((a[0]-b.at[0])**2+(a[1]-b.at[1])**2)/(2*b.w*b.w))*b.h;
export function Q(a){let e=0;for(let i=2;i<a.length;i++)e+=(a[i]-EX[i-2])**2;return(g(a,MUG)+g(a,BOLT))*Math.exp(-e/(2*WX*WX))}
export const slice=(x,z)=>g([x,z],MUG)+g([x,z],BOLT),TOP=slice(...BOLT.at),onBolt=a=>Math.hypot(a[0]-BOLT.at[0],a[1]-BOLT.at[1])<.3;
const best=S=>S.reduce((m,s)=>s.q>m.q?s:m),clip=(v,i)=>Math.max(-LIM[i],Math.min(LIM[i],v));
export function random(u,d,N){const S=Array.from({length:N},()=>{const a=Array.from({length:d},(_,i)=>LIM[i]*(2*u()-1));return{a,q:Q(a)}});return{rounds:[S],pick:best(S),calls:N}}
export const ROUNDS=4;
export function cem(u,d,N){const n=Math.max(2,Math.round(N/ROUNDS)),k=Math.max(2,Math.round(n*.1)),rounds=[],fits=[];let mu=null,sd=null;
  for(let r=0;r<ROUNDS;r++){const S=Array.from({length:n},()=>{const a=Array.from({length:d},(_,i)=>mu?clip(mu[i]+sd[i]*u.normal(),i):LIM[i]*(2*u()-1));return{a,q:Q(a)}});rounds.push(S);
    const E=S.slice().sort((x,y)=>y.q-x.q).slice(0,k);mu=mu?mu.slice():new Array(d);sd=new Array(d);for(let i=0;i<d;i++){mu[i]=E.reduce((s,e)=>s+e.a[i],0)/k;sd[i]=Math.sqrt(E.reduce((s,e)=>s+(e.a[i]-mu[i])**2,0)/k)+.02}fits.push({mu,sd})}
  return{rounds,fits,pick:best(rounds.flat()),calls:n*ROUNDS}}
// an actor for one state: its output is pushed along dQ/da for N steps
export function actor(u,d,N,lr=.05){let a=Array.from({length:d},(_,i)=>LIM[i]*(2*u()-1));const path=[a];for(let t=0;t<N;t++){const q1=g(a,MUG),q2=g(a,BOLT),f=Math.exp(-a.slice(2).reduce((s,v,i)=>s+(v-EX[i])**2,0)/(2*WX*WX));
    a=a.map((v,i)=>clip(v+lr*(i<2?f*(q1*(MUG.at[i]-v)/MUG.w**2+q2*(BOLT.at[i]-v)/BOLT.w**2):(q1+q2)*f*(EX[i-2]-v)/WX**2),i));path.push(a)}
  return{path,pick:{a,q:Q(a)},calls:1}}
// NAF: the best least-squares fit of V - 1/2 sum p_i (a_i - mu_i)^2, p_i >= 0, to Q on a grid over the table
export const naf=(()=>{const F=[],n=5,A=Array.from({length:n},()=>new Array(n+1).fill(0));for(let i=0;i<=40;i++)for(let j=0;j<=24;j++){const x=-X+2*X*i/40,z=-Z+2*Z*j/24,f=[1,x,z,x*x,z*z],y=slice(x,z);for(let r=0;r<n;r++){for(let c=0;c<n;c++)A[r][c]+=f[r]*f[c];A[r][n]+=f[r]*y}}
  for(let i=0;i<n;i++){let p=i;for(let r=i;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;[A[i],A[p]]=[A[p],A[i]];for(let r=0;r<n;r++)if(r!==i){const m=A[r][i]/A[i][i];for(let c=i;c<=n;c++)A[r][c]-=m*A[i][c]}}
  const w=A.map((r,i)=>r[n]/r[i]),P=[-2*w[3],-2*w[4]],mu=[w[1]/P[0],w[2]/P[1]],V=w[0]+.5*(P[0]*mu[0]**2+P[1]*mu[1]**2);return{P,mu,V,f:(x,z)=>V-.5*(P[0]*(x-mu[0])**2+P[1]*(z-mu[1])**2)}})();
export const run=(how,u,d,N)=>how==='random'?random(u,d,N):how==='cem'?cem(u,d,N):how==='actor'?actor(u,d,N):{pick:{a:[...naf.mu,...EX.slice(0,d-2)],q:slice(...naf.mu)},calls:1};
export function repeat(how,rng,d,N,n=Math.min(150,Math.ceil(20000/N))){let q=0,b=0,c=0;for(let i=0;i<n;i++){const r=run(how,rng(100+i),d,N);q+=r.pick.q/n;b+=onBolt(r.pick.a)/n;c=r.calls}return{q,bolt:b,calls:c}}
