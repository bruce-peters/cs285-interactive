// A gripping station with logged data only. State s: part size, 0 to 1. Action a: grip force, 0 to 1. The next part is random.
// Reward: +1 for a good hold, down to -1 when the part slips or gets crushed. Discount 0.9, so the best possible value is 10.
// The Q-function is a small network with frozen random ReLU units. Only the last layer is fitted, by least squares.
export const GAMMA=.9,K=40,NA=21,best=s=>.3+.3*s,reward=(s,a)=>2*Math.exp(-(((a-best(s))/.16)**2))-1,TOP=1/(1-GAMMA);
export const units=u=>Array.from({length:K-1},()=>{const t=2*Math.PI*u(),x=u(),y=u();return[Math.cos(t),Math.sin(t),-(Math.cos(t)*x+Math.sin(t)*y)]});
export const phi=(F,s,a)=>{const v=new Float64Array(K);v[0]=1;for(let i=1;i<K;i++){const f=F[i-1],h=f[0]*s+f[1]*a+f[2];v[i]=h>0?h*2:0}return v};
// Operators grip at their own habit, a bit too soft, spread by `width`.
export const habit=s=>best(s)-.12;
export function logs(n,width,u){const D=[];for(let i=0;i<n;i++){const s=u(),a=Math.max(0,Math.min(1,habit(s)+width*u.normal()));D.push({s,a,r:reward(s,a)+.15*u.normal(),n:u()})}return D}
export function chol(A,n){const L=A.map(r=>Float64Array.from(r));for(let j=0;j<n;j++){for(let k=0;k<j;k++){const c=L[j][k];if(c)for(let i=j;i<n;i++)L[i][j]-=L[i][k]*c}const d=Math.sqrt(Math.max(L[j][j],1e-12));for(let i=j;i<n;i++)L[i][j]/=d}return L}
export function solve(L,b,n){const x=Float64Array.from(b);for(let i=0;i<n;i++){let v=x[i];for(let k=0;k<i;k++)v-=L[i][k]*x[k];x[i]=v/L[i][i]}for(let i=n-1;i>=0;i--){let v=x[i];for(let k=i+1;k<n;k++)v-=L[k][i]*x[k];x[i]=v/L[i][i]}return x}
export const dot=(a,b)=>{let v=0;for(let i=0;i<K;i++)v+=a[i]*b[i];return v};
// Fixed grid of part sizes (13) and forces (21), used for the max and for judging.
export const G=13,grid=F=>Array.from({length:G},(_,g)=>Array.from({length:NA},(_,k)=>phi(F,g/(G-1),k/(NA-1))));
export const pick=(N,w,g)=>{let m=-1e300,k=0;N[g].forEach((x,i)=>{const v=dot(x,w);if(v>m){m=v;k=i}});return[m,k]};
// What the greedy policy thinks it is worth, and what it really earns when it runs.
export function judge(N,w){let think=0,get=0;for(let g=0;g<G;g++){const[m,k]=pick(N,w,g);think+=m/G;get+=reward(g/(G-1),k/(NA-1))/G}return{think,get:get/(1-GAMMA)}}
// Fitted Q-iteration on logs. step() = one round: y = r + gamma max_a' Q(s',a'), then least squares on Q(s,a) = y.
// With tries > 0 the robot also tries its own pick on that many new parts after every round, and the result joins the data.
export function learner(D,F,{tries=0,u=null,ridge=1e-3}={}){const N=grid(F),X=[],Y=[],A=Array.from({length:K},()=>new Float64Array(K));D=[];let L=null,w=new Float64Array(K);
  const add=d=>{const x=phi(F,d.s,d.a);D.push(d);X.push(x);for(let i=0;i<K;i++)if(x[i])for(let j=0;j<=i;j++)A[i][j]+=x[i]*x[j];L=null};
  const me={N,D,W:[w],H:[judge(N,w)],add,
    step(){L??=chol(A.map((r,i)=>r.map((v,j)=>v/D.length+(i===j?ridge:0))),K);const M=N.map((_,g)=>pick(N,w,g)[0]),b=new Float64Array(K);
      D.forEach((d,i)=>{const z=d.n*(G-1),g=Math.min(G-2,z|0),t=z-g,y=d.r+GAMMA*(M[g]*(1-t)+M[g+1]*t),x=X[i];for(let k=0;k<K;k++)b[k]+=x[k]*y/D.length});
      w=solve(L,b,K);me.W.push(w);me.H.push(judge(N,w));
      for(let j=0;j<tries;j++){const s=u(),a=pick(N,w,Math.round(s*(G-1)))[1]/(NA-1);add({s,a,r:reward(s,a)+.15*u.normal(),n:u(),mine:me.H.length-1})}return me},
    to(k){while(me.H.length<=k)me.step();return me}};return me}
export const learn=(D,F,o)=>{const l=learner(D,F,o);D.forEach(l.add);return l};
export const operator=(width,u)=>{let r=0;const n=4000;for(let i=0;i<n;i++){const s=u(),a=Math.max(0,Math.min(1,habit(s)+width*u.normal()));r+=reward(s,a)/n}return r/(1-GAMMA)};
