// 2026 extra, lecture 10: the same tray task trained four ways from the same random start. Tabular softmax policy on a 7 x 5 grid.
// One batch = RUNS runs of the robot. Then: critic, GAE, and either one step or K steps on that batch.
export const NX=7,NZ=5,A=4,RUNS=16,TMAX=40,G=.97,LAMBDA=.95,LR=6,SLIP=.1,BATCHES=30,RATE=5;
export const START=[0,3],GOAL=[6,1],HOLES=[[3,3],[3,2],[4,3]],MOVE=[[1,0],[0,-1],[-1,0],[0,1]];
export const id=([i,j])=>j*NX+i,S=NX*NZ;const hole=new Set(HOLES.map(id)),goal=id(GOAL);
export const kind=s=>s===goal?'goal':hole.has(s)?'hole':'';
export const go=(s,a)=>{const i=s%NX+MOVE[a][0],j=Math.floor(s/NX)+MOVE[a][1];return i<0||j<0||i>=NX||j>=NZ?s:j*NX+i};
export const probs=(H,s)=>{const o=s*A;let m=-1e9,t=0;const p=[0,0,0,0];for(let a=0;a<A;a++)m=Math.max(m,H[o+a]);for(let a=0;a<A;a++)t+=p[a]=Math.exp(H[o+a]-m);for(let a=0;a<A;a++)p[a]/=t;return p};
export function run(H,u){let s=id(START);const R=[];for(let t=0;t<TMAX;t++){const p=probs(H,s);let x=u(),a=0;while(a<A-1&&(x-=p[a])>0)a++;const b=u()<SLIP?Math.floor(u()*A):a,n=go(s,b),k=kind(n),r=k==='goal'?1:k==='hole'?-1:-.02;R.push({s,a,r,n,end:!!k,p:p[a]});if(k)break;s=n}return R}
// exact average return of a policy, by sweeping the grid
export function value(H){const V=new Float64Array(S);for(let it=0;it<120;it++)for(let s=0;s<S;s++){if(kind(s))continue;const p=probs(H,s);let v=0;for(let a=0;a<A;a++)for(let b=0;b<A;b++){const w=p[a]*((a===b)*(1-SLIP)+SLIP/A);if(!w)continue;const n=go(s,b),k=kind(n);v+=w*(k==='goal'?1:k==='hole'?-1:-.02+G*V[n])}V[s]=v}return V[id(START)]}
// critic (a table of average returns) and normalised GAE advantages, for one batch
function credit(B,V){const sum=new Float64Array(S),n=new Float64Array(S);for(const R of B){let g=0;for(let t=R.length-1;t>=0;t--){const e=R[t];g=e.r+(e.end?0:t===R.length-1?G*V[e.n]:G*g);sum[e.s]+=g;n[e.s]++}}for(let s=0;s<S;s++)if(n[s])V[s]+=.5*(sum[s]/n[s]-V[s]);
  const D=[];for(const R of B){let g=0;for(let t=R.length-1;t>=0;t--){const e=R[t],d=e.r+(e.end?0:G*V[e.n])-V[e.s];g=d+(t===R.length-1?0:G*LAMBDA*g);D.push({...e,A:g})}}
  const m=D.reduce((x,e)=>x+e.A,0)/D.length,sd=Math.sqrt(D.reduce((x,e)=>x+(e.A-m)**2,0)/D.length)+1e-6;for(const e of D)e.A=(e.A-m)/sd;return D}
export const kl=(D,H,Old)=>{let k=0;for(const e of D){const p=probs(Old,e.s),q=probs(H,e.s);for(let a=0;a<A;a++)k+=p[a]*Math.log(p[a]/Math.max(q[a],1e-12))}return k/D.length}; // KL(old || new), averaged over the batch
// gradient of the mean of c_i log pi(a_i|s_i)
function push(D,H,c){const g=new Float64Array(S*A);D.forEach((e,i)=>{const w=c[i]/D.length;if(!w)return;const p=probs(H,e.s);for(let a=0;a<A;a++)g[e.s*A+a]+=w*((a===e.a)-p[a])});return g}
const add=(H,g,k)=>H.map((h,i)=>h+k*g[i]),dot=(a,b)=>a.reduce((t,x,i)=>t+x*b[i],0);
export function cg(F,b,n=12){let x=b.map(()=>0),r=b.slice(),p=b.slice(),q=dot(r,r);for(let i=0;i<n&&q>1e-12;i++){const z=F(p),a=q/dot(p,z);x=x.map((v,j)=>v+a*p[j]);r=r.map((v,j)=>v-a*z[j]);const q2=dot(r,r);p=r.map((v,j)=>v+q2/q*p[j]);q=q2}return x}
// method: plain (K steps, no correction), clip, kl, trpo. eps is the clip range. The KL limit is eps^2/2, about the same size of change.
export function update(D,H,o){const Old=H,lim=o.eps**2/2;
  if(o.method==='trpo'){const g=push(D,H,D.map(e=>e.A)),F=v=>{const y=v.map(x=>.01*x);for(const e of D){const p=probs(H,e.s),k=e.s*A;let m=0;for(let a=0;a<A;a++)m+=p[a]*v[k+a];for(let a=0;a<A;a++)y[k+a]+=p[a]*(v[k+a]-m)/D.length}return y},x=cg(F,g),q=dot(g,x);return add(H,x,Math.sqrt(2*lim/Math.max(q,1e-12)))}
  for(let i=0;i<o.K;i++){const c=D.map(e=>{const w=probs(H,e.s)[e.a]/e.p;if(o.method==='plain')return e.A;if(o.method==='kl')return w*e.A+o.beta;return Math.abs(w-1)<o.eps||(e.A>0?w<1:w>1)?w*e.A:0});H=add(H,push(D,H,c),LR)}
  if(o.method==='kl')o.beta=Math.max(0,Math.min(20,o.beta+RATE*(kl(D,H,Old)-lim)));return H}
export function* learn(u,{method,K,eps}){let H=new Float64Array(S*A);const V=new Float64Array(S),o={method,K,eps,beta:.5};yield{H,J:value(H),kl:0,steps:0};let steps=0;for(let b=0;b<BATCHES;b++){const B=Array.from({length:RUNS},()=>run(H,u)),D=credit(B,V),N=update(D,H,o);steps+=method==='trpo'?1:K;const k=kl(D,N,H);H=N;yield{H,J:value(H),kl:k,steps,beta:o.beta}}}
