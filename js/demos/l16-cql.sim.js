// The gripping station of Lecture 15 again, now with the CQL penalty. Logs only, no new tries.
// Every round solves: min_Q  alpha * ( E_s log sum_a exp Q(s,a)  -  E_log Q(s,a) )  +  1/2 E_log ( Q(s,a) - y )^2,   y = r + gamma max_a' Q_old(s',a').
// The problem is convex in the last-layer weights, so a few Newton steps give the exact minimum.
import {K,G,NA,GAMMA,phi,grid,pick,judge,chol,solve,dot} from './l15-gap.sim.js';
export function softmax(q){const m=Math.max(...q),e=q.map(v=>Math.exp(v-m)),z=e.reduce((a,b)=>a+b);return e.map(v=>v/z)}
export function learner(D,F,{alpha=1,up=true,ridge=1e-3}={}){const N=grid(F),n=D.length,X=D.map(d=>phi(F,d.s,d.a)),A=Array.from({length:K},()=>new Float64Array(K)),mean=new Float64Array(K);
  for(const x of X)for(let i=0;i<K;i++){mean[i]+=x[i]/n;if(x[i])for(let j=0;j<=i;j++)A[i][j]+=x[i]*x[j]/n}for(let i=0;i<K;i++)A[i][i]+=ridge;let w=new Float64Array(K);const L0=chol(A,K),me={N,W:[w],H:[judge(N,w)],
    step(){const M=N.map((_,g)=>pick(N,w,g)[0]),b=new Float64Array(K);D.forEach((d,i)=>{const z=d.n*(G-1),g=Math.min(G-2,z|0),t=z-g,y=d.r+GAMMA*(M[g]*(1-t)+M[g+1]*t),x=X[i];for(let k=0;k<K;k++)b[k]+=x[k]*y/n});
      if(!alpha)w=solve(L0,b,K);else{let v=w;for(let it=0;it<12;it++){const g=new Float64Array(K),H=A.map(r=>Float64Array.from(r));for(let i=0;i<K;i++){let q=-b[i];for(let j=0;j<K;j++)q+=(j<=i?A[i][j]:A[j][i])*v[j];g[i]=q-(up?alpha*mean[i]:0)}
        for(const row of N){const p=softmax(row.map(x=>dot(x,v))),m=new Float64Array(K);row.forEach((x,k)=>{if(p[k]>1e-9)for(let i=0;i<K;i++)m[i]+=p[k]*x[i]});for(let i=0;i<K;i++)g[i]+=alpha*m[i]/G;
          row.forEach((x,k)=>{const c=alpha*p[k]/G;if(c>1e-9)for(let i=0;i<K;i++){const u=c*(x[i]-m[i]);if(u)for(let j=0;j<=i;j++)H[i][j]+=u*(x[j]-m[j])}})}
        const d=solve(chol(H,K),g,K);let s=0;v=v.map((q,i)=>{s=Math.max(s,Math.abs(d[i]));return q-d[i]});if(s<1e-3)break}w=v}
      me.W.push(w);me.H.push(judge(N,w));return me},to(k){while(me.H.length<=k)me.step();return me}};return me}
// Where the logged operators live: average learned value at their own actions.
export const logged=(D,F,w)=>D.reduce((a,d)=>a+dot(phi(F,d.s,d.a),w),0)/D.length;
