// A gripper on a rail with 20 stops. Every move costs 1. The tray is the last stop and ends the run. Moves: 0 = left, 1 = right. One move in ten fails.
// Logged data: single moves from random stops, made by the old controller, which goes left with chance `left`.
export const NS=20,GOAL=19,GAMMA=.97,SLIP=.1;
export const step=(s,a)=>Math.max(0,Math.min(NS-1,s+(a?1:-1)));
export function logs(n,left,u){const D=[];while(D.length<n){const s=Math.floor(u()*NS);if(s===GOAL)continue;const a=+(u()>=left);D.push({s,a,r:-1,s2:u()<SLIP?s:step(s,a)})}return D}
// Exact values of a policy pi[s] = chance to go right.
export function truth(pi){const V=new Float64Array(NS);for(let k=0;k<900;k++)for(let s=0;s<NS;s++)V[s]=s===GOAL?0:-1+GAMMA*(SLIP*V[s]+(1-SLIP)*(pi[s]*V[step(s,1)]+(1-pi[s])*V[step(s,0)]));return V}
export function optimal(){const V=new Float64Array(NS);for(let k=0;k<300;k++)for(let s=0;s<NS;s++)V[s]=s===GOAL?0:-1+GAMMA*(SLIP*V[s]+(1-SLIP)*Math.max(V[step(s,0)],V[step(s,1)]));return V}
// Features: K bumps spread evenly over the rail, or one feature per stop (a table) when K = 20. The tray itself has no features, because its value is known to be 0.
export function phi(s,K){const f=new Float64Array(K);if(s===GOAL)return f;if(K>=NS){f[s]=1;return f}if(K===1){f[0]=1;return f}const w=1.0*(NS-1)/(K-1);let z=0;for(let i=0;i<K;i++){f[i]=Math.exp(-.5*((s-i*(NS-1)/(K-1))/w)**2);z+=f[i]}for(let i=0;i<K;i++)f[i]/=z;return f}
export function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let c=0;c<n;c++){let p=c;for(let i=c+1;i<n;i++)if(Math.abs(M[i][c])>Math.abs(M[p][c]))p=i;[M[c],M[p]]=[M[p],M[c]];if(Math.abs(M[c][c])<1e-12)continue;for(let i=0;i<n;i++)if(i!==c){const f=M[i][c]/M[c][c];if(f)for(let j=c;j<=n;j++)M[i][j]-=f*M[c][j]}}return M.map((r,i)=>Math.abs(r[i])<1e-12?0:r[n]/r[i])}
// Same moves are grouped with a count, which gives the same sums and is faster.
export function group(D){const m=new Map();for(const d of D){const k=(d.s*2+d.a)*NS+d.s2,g=m.get(k);if(g)g.n++;else m.set(k,{...d,n:1})}return[...m.values()]}
// A = Phi'Phi - gamma Phi'Phi_next, b = Phi'r, both from samples. A tiny ridge keeps A invertible when a feature was never seen.
export function normal(X,Y,R,C,ridge=1e-3){const K=X[0].length,A=Array.from({length:K},()=>new Float64Array(K)),b=new Float64Array(K);X.forEach((x,i)=>{const y=Y[i],c=C[i];for(let j=0;j<K;j++)if(x[j]){b[j]+=c*x[j]*R[i];for(let k=0;k<K;k++)A[j][k]+=c*x[j]*(x[k]-GAMMA*y[k])}});for(let j=0;j<K;j++)A[j][j]+=ridge;return{A,b}}
export function lstd(D,K){D=group(D);const{A,b}=normal(D.map(d=>phi(d.s,K)),D.map(d=>phi(d.s2,K)),D.map(d=>d.r),D.map(d=>d.n)),w=solve(A,b);return{A,b,w,V:s=>phi(s,K).reduce((v,f,i)=>v+f*w[i],0)}}
// Q-features: one copy of the K features per action, and zeros for the other action.
export const phiQ=(s,a,K)=>{const f=phi(s,K),o=new Float64Array(2*K);for(let i=0;i<K;i++)o[a*K+i]=f[i];return o};
export const qOf=(w,s,a,K)=>phiQ(s,a,K).reduce((v,f,i)=>v+f*w[i],0);
export const count=D=>{const c=Array.from({length:NS},()=>[0,0]);D.forEach(d=>c[d.s][d.a]+=d.n??1);return c};
// Average over all stops of what a policy costs from there.
export const average=V=>V.reduce((a,b)=>a+b,0)/(NS-1);
// Least-squares policy iteration. The first policy to score goes left or right by coin flip. Returns the policy and Q of every round.
// seen=true lets the policy use only moves that are in the log at that stop.
export function lspi(D,K,rounds,seen=false){const cnt=count(D),no=(s,a)=>seen&&!cnt[s][a];let pi=Array(NS).fill(.5);D=group(D);const H=[],X=D.map(d=>phiQ(d.s,d.a,K)),R=D.map(d=>d.r),C=D.map(d=>d.n);for(let k=0;k<rounds;k++){const{A,b}=normal(X,D.map(d=>{const l=phiQ(d.s2,0,K),q=phiQ(d.s2,1,K);return l.map((v,i)=>(1-pi[d.s2])*v+pi[d.s2]*q[i])}),R,C),w=solve(A,b),Q=Array.from({length:NS},(_,s)=>[qOf(w,s,0,K),qOf(w,s,1,K)]);const old=pi;pi=Q.map((q,s)=>+((no(s,1)?-1e9:q[1])>(no(s,0)?-1e9:q[0])));H.push({pi:old,Q,next:pi,same:old.every((v,s)=>s===GOAL||v===pi[s])})}return H}
