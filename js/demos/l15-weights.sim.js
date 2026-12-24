// Judge a new policy from the runs of an old one. A picker has two states: 0 = tidy bin, 1 = jammed bin. Two actions: 0 = slow, 1 = fast.
// Fast picks more parts and jams the bin more often. The old policy flips a coin at every step. The new one goes fast with chance p.
export const BETA=.5,REW=[[.5,1],[0,0]],JAM=[[.03,.06],[.4,.7]]; // JAM[s][a]: chance that the bin is jammed at the next step
export const prob=(p,a)=>a?p:1-p,rho=(p,a)=>prob(p,a)/.5;
const next=(s,a)=>[1-JAM[s][a],JAM[s][a]];
// Exact values of the new policy: V[t][s] = expected reward from step t to the end, no discount.
export function values(p,T){const V=Array.from({length:T+1},()=>[0,0]),Q=[];for(let t=T-1;t>=0;t--){Q[t]=[0,1].map(s=>[0,1].map(a=>{const n=next(s,a);return REW[s][a]+n[0]*V[t+1][0]+n[1]*V[t+1][1]}));V[t]=[0,1].map(s=>(1-p)*Q[t][s][0]+p*Q[t][s][1])}return{V,Q}}
// Occupancy: chance of being in (s,a) at step t, for any policy.
export function occupancy(p,T){let d=[1,0];const O=[];for(let t=0;t<T;t++){O.push([0,1].map(s=>[d[s]*(1-p),d[s]*p]));const n=[0,0];for(let s=0;s<2;s++)for(let a=0;a<2;a++){const q=next(s,a);n[0]+=O[t][s][a]*q[0];n[1]+=O[t][s][a]*q[1]}d=n}return O}
// Marginal weight w(s,a): how much more often the new policy is in (s,a), over the whole run.
export function marginal(p,T){const A=occupancy(p,T),B=occupancy(.5,T),sum=(O,s,a)=>O.reduce((x,o)=>x+o[s][a],0);return[0,1].map(s=>[0,1].map(a=>sum(A,s,a)/sum(B,s,a)))}
// A learned Q that is too high by `bias` (as a share of the true value) for fast picks and too low for slow ones.
export function guess(p,T,bias){const{Q}=values(p,T);const Qh=Q.map(q=>q.map(r=>r.map((v,a)=>v*(1+(a?bias:-bias)))));return{Q:Qh,V:Qh.map(q=>q.map(r=>(1-p)*r[0]+p*r[1])).concat([[0,0]])}}
export function logs(n,T,u){const D=[];for(let i=0;i<n;i++){let s=0;const R=[];for(let t=0;t<T;t++){const a=+(u()<.5);R.push([s,a,REW[s][a]]);s=+(u()<JAM[s][a])}D.push(R)}return D}
// What one logged run says about the new policy. The estimate is the average over runs.
export function single(kind,R,p,T,G,W){
  if(kind==='traj'){let w=1,r=0;for(const[,a,x]of R){w*=rho(p,a);r+=x}return w*r}
  if(kind==='step'){let w=1,r=0;for(const[,a,x]of R){w*=rho(p,a);r+=w*x}return r}
  if(kind==='marg'){let r=0;for(const[s,a,x]of R)r+=W[s][a]*x;return r}
  let v=0;for(let t=R.length-1;t>=0;t--){const[s,a,x]=R[t];v=G.V[t][s]+rho(p,a)*(x+v-G.Q[t][s][a])}return v}
// Exact standard deviation of single(...), by dynamic programming on the first and second moments. No sampling.
export function spread(kind,p,T,G,W){
  const ex=(s,f)=>{let v=0;for(let a=0;a<2;a++){const n=next(s,a);for(let m=0;m<2;m++)v+=.5*n[m]*f(a,m)}return v};
  if(kind==='traj'){let A=[1,1],B=[0,0],C=[0,0],M=[0,0];for(let t=0;t<T;t++){const f=(s)=>[ex(s,(a,m)=>rho(p,a)**2*A[m]),ex(s,(a,m)=>rho(p,a)**2*(REW[s][a]*A[m]+B[m])),ex(s,(a,m)=>rho(p,a)**2*(REW[s][a]**2*A[m]+2*REW[s][a]*B[m]+C[m])),ex(s,(a,m)=>rho(p,a)*(REW[s][a]+M[m]))];const x=f(0),y=f(1);A=[x[0],y[0]];B=[x[1],y[1]];C=[x[2],y[2]];M=[x[3],y[3]]}return{mean:M[0],sd:Math.sqrt(Math.max(0,C[0]-M[0]**2))}}
  let M=[0,0],C=[0,0];for(let t=T-1;t>=0;t--){const c=(s,a)=>kind==='marg'?[W[s][a]*REW[s][a],1]:kind==='step'?[rho(p,a)*REW[s][a],rho(p,a)]:[G.V[t][s]+rho(p,a)*(REW[s][a]-G.Q[t][s][a]),rho(p,a)],
    f=s=>[ex(s,(a,m)=>{const[k,g]=c(s,a);return k+g*M[m]}),ex(s,(a,m)=>{const[k,g]=c(s,a);return k*k+2*k*g*M[m]+g*g*C[m]})],x=f(0),y=f(1);M=[x[0],y[0]];C=[x[1],y[1]]}return{mean:M[0],sd:Math.sqrt(Math.max(0,C[0]-M[0]**2))}}
