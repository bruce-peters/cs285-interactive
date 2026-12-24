// Five offline methods on the same logs, all run exactly on a small table. 9 x 6 cells, moves: right, left, front, back. One move in ten slips sideways.
// The tray pays 1 and ends the run. Two cells with a glass jar cost 1 and end the run. Discount 0.95. Runs stop after 40 moves.
export const NX=9,NZ=6,NS=NX*NZ,NA=4,GAMMA=.95,START=2*NX,TRAY=2*NX+8,JAR=[2*NX+4,3*NX+4],LONG=40;
const MV=[[1,0],[-1,0],[0,1],[0,-1]],end=s=>s===TRAY||JAR.includes(s),hop=(s,a)=>{const x=s%NX+MV[a][0],z=(s/NX|0)+MV[a][1];return x<0||z<0||x>=NX||z>=NZ?s:z*NX+x};
export const next=(s,a)=>[[hop(s,a),.9],[hop(s,a<2?2:0),.05],[hop(s,a<2?3:1),.05]],pay=s=>s===TRAY?1:JAR.includes(s)?-1:0;
export const T=Array.from({length:NS},(_,s)=>Array.from({length:NA},(_,a)=>next(s,a)));
// Exact share of runs that end in the tray, and share that hit a jar, within 40 moves.
export function evaluate(pi){let d=new Float64Array(NS),tray=0,jar=0;d[START]=1;for(let k=0;k<LONG;k++){const e=new Float64Array(NS);for(let s=0;s<NS;s++)if(d[s])for(let a=0;a<NA;a++)if(pi[s][a])for(const[n,p]of T[s][a]){const m=d[s]*pi[s][a]*p;n===TRAY?tray+=m:end(n)?jar+=m:e[n]+=m}d=e}return{tray,jar}}
export function optimal(){let V=new Float64Array(NS),Q;for(let k=0;k<200;k++){Q=T.map((r,s)=>r.map(o=>o.reduce((v,[n,p])=>v+p*(pay(n)+(end(n)?0:GAMMA*V[n])),0)));V=Q.map((q,s)=>end(s)?0:Math.max(...q))}return Q}
const QS=optimal(),BEST=QS.map(q=>q.indexOf(Math.max(...q)));
// Operators. Good ones follow a sound route. Weak ones wander: they head for a random spot first and only then for the tray. Everyone also makes a random move with chance eps.
export function logs(n,good,eps,u){const D=[];for(let i=0;i<n;i++){const ok=u()<good;let s=START,via=ok?null:Math.floor(u()*NS),r=0;const R=[];for(let t=0;t<LONG&&!end(s);t++){if(via===s||(via!=null&&t>14))via=null;let a;if(u()<eps)a=Math.floor(u()*NA);else if(via!=null){const dx=via%NX-s%NX,dz=(via/NX|0)-(s/NX|0);a=Math.abs(dx)>Math.abs(dz)?(dx>0?0:1):(dz>0?2:3)}else a=BEST[s];let z=u(),n=T[s][a][0][0];for(const[m,p]of T[s][a]){n=m;if((z-=p)<0)break}R.push([s,a,pay(n),n]);r+=pay(n)*GAMMA**t;s=n}D.push({R,r})}return D}
const zero=()=>Array.from({length:NS},()=>new Float64Array(NA)),norm=c=>c.map(r=>{const z=r[0]+r[1]+r[2]+r[3];return z?Array.from(r,v=>v/z):[.25,.25,.25,.25]}),greedy=Q=>Q.map(q=>{const k=q.indexOf(Math.max(...q));return[0,1,2,3].map(a=>+(a===k))});
function model(D){const N=zero(),R=zero(),P=Array.from({length:NS},()=>Array.from({length:NA},()=>new Map()));for(const d of D)for(const[s,a,r,n]of d.R){N[s][a]++;R[s][a]+=r;P[s][a].set(n,(P[s][a].get(n)??0)+1)}return{N,R,L:P.map((r,s)=>r.map((m,a)=>[...m].map(([n,c])=>[n,c/N[s][a]]))),r:R.map((x,s)=>Array.from(x,(v,a)=>N[s][a]?v/N[s][a]:0))}}
const back=(m,s,a,V)=>m.r[s][a]+m.L[s][a].reduce((v,[n,p])=>v+(end(n)?0:GAMMA*p*V[n]),0);
export const methods={
  clone:D=>norm(model(D).N),
  best:D=>{const k=Math.max(1,Math.round(D.length*.25));return norm(model([...D].sort((a,b)=>b.r-a.r).slice(0,k)).N)},
  // plain Q-learning: a pair without data keeps the first guess of the network, a random number between -1 and 1
  plain:(D,u)=>{const m=model(D),Q=zero();for(const q of Q)for(let a=0;a<NA;a++)q[a]=2*u()-1;for(let k=0;k<80;k++){const V=Q.map(q=>Math.max(...q));for(let s=0;s<NS;s++)for(let a=0;a<NA;a++)if(m.N[s][a])Q[s][a]=back(m,s,a,V)}return greedy(Q)},
  // IQL: V = expectile (tau = .9) of Q over logged actions, then weight the logged actions by exp(A / lambda)
  iql:(D,u,tau=.9,lam=.03)=>{const m=model(D),Q=zero(),V=new Float64Array(NS);for(let k=0;k<80;k++){for(let s=0;s<NS;s++)for(let a=0;a<NA;a++)if(m.N[s][a])Q[s][a]=back(m,s,a,V);for(let s=0;s<NS;s++){let lo=1e9,hi=-1e9;for(let a=0;a<NA;a++)if(m.N[s][a]){lo=Math.min(lo,Q[s][a]);hi=Math.max(hi,Q[s][a])}if(hi<lo)continue;for(let i=0;i<22;i++){const v=(lo+hi)/2;let t=0;for(let a=0;a<NA;a++)t+=m.N[s][a]*(Q[s][a]>v?tau:1-tau)*(Q[s][a]-v);t>0?lo=v:hi=v}V[s]=lo}}
    return norm(m.N.map((n,s)=>n.map((c,a)=>c?c*Math.exp(Math.min(20,(Q[s][a]-V[s])/lam)):0)))},
  // CQL: minimise alpha * n(s) * (log sum exp Q - E_data Q) + 1/2 sum n(s,a) (Q - y)^2 at every state
  cql:(D,u,alpha=.1)=>{const m=model(D),Q=zero();for(const q of Q)for(let a=0;a<NA;a++)q[a]=2*u()-1;const n=m.N.map(r=>r[0]+r[1]+r[2]+r[3]);for(let k=0;k<80;k++){const V=Q.map(q=>Math.max(...q));for(let s=0;s<NS;s++){if(!n[s])continue;const y=[0,1,2,3].map(a=>m.N[s][a]?back(m,s,a,V):0),q=Q[s];for(let i=0;i<6;i++){const M=Math.max(...q),e=Array.from(q,v=>Math.exp((v-M)/.1)),z=e[0]+e[1]+e[2]+e[3];for(let a=0;a<NA;a++){const p=e[a]/z,f=m.N[s][a]/n[s];q[a]-=(alpha*(p-f)+f*(q[a]-y[a]))/(f+alpha*p*(1-p)/.1+.02)}}}}return greedy(Q)}};
