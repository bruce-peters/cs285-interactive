// Imagined rollouts in a learned model: long ones from the start, short ones from the start, short ones that branch off real states.
// State = position on the table (table units, 1 = 18.5 cm). Each step the policy moves right and steers toward its route. A drift field pushes the arm.
import {ridge} from './l11-math.sim.js';
export const T=40,X0=-1.65,DX=.0825,SIG=.012,CM=18.5;
export const drift=([x,z])=>[.03*Math.sin(2.1*x+1.3*z),.034*Math.cos(2.6*x-1.1*z)];
export const ROUTE={old:x=>.85*Math.sin(Math.PI*(x-X0)/3.3),now:x=>-.1*Math.sin(Math.PI*(x-X0)/3.3)};
export const act=(who,[x,z])=>[DX,Math.max(-.07,Math.min(.07,.22*(ROUTE[who](x)-z)))];
export const world=(s,a)=>{const d=drift(s);return[s[0]+a[0]+d[0],s[1]+a[1]+d[1]]};
export function real(who,u=null,explore=0){const X=[[X0,0]],A=[];for(let t=0;t<T;t++){const a=act(who,X[t]);if(u){a[0]+=explore*u.normal();a[1]+=explore*u.normal()}A.push(a);const n=world(X[t],a);if(u){n[0]+=SIG*u.normal();n[1]+=SIG*u.normal()}X.push(n)}return{X,A}}
// the model: next state = s + a + W phi(s), bumps on a grid, least squares with a small penalty
const G=[];for(let i=0;i<7;i++)for(let j=0;j<4;j++)G.push([-1.8+i*.6,-.9+j*.6]);const phi=([x,z])=>[1,x,z,...G.map(([a,b])=>Math.exp(-((x-a)**2+(z-b)**2)/.32))];
export const data=(n,u)=>Array.from({length:n},()=>real('old',u,.05));
export function fit(runs){const X=[],Y=[];for(const r of runs)for(let t=0;t<T;t++){const s=r.X[t],a=r.A[t],n=r.X[t+1];X.push(phi(s));Y.push([n[0]-s[0]-a[0],n[1]-s[1]-a[1]])}const{W}=ridge(X,Y,.0005*X.length);return(s,a)=>{const p=phi(s);let x=0,z=0;for(let i=0;i<p.length;i++){x+=W[0][i]*p[i];z+=W[1][i]*p[i]}return[s[0]+a[0]+x,s[1]+a[1]+z]}}
export function roll(f,s,k,who='now'){const P=[s];for(let t=0;t<k;t++)P.push(f(P[t],act(who,P[t])));return P}
export const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const NOW=real('now').X,near=s=>Math.min(...NOW.map(q=>dist(q,s)));
// average over R data sets, one per call of step(): model error after k imagined steps (cm), and how far the states are from where the new policy really goes
export function averager(n,rng,R=24,M=40){const Z=()=>Array(T+1).fill(0),o={start:Z(),branch:Z(),off:Z()};let q=0;return{o,get done(){return q>=R},step(){const u=rng(++q),D=data(n,u),f=fit(D),P=roll(f,[X0,0],T);P.forEach((s,k)=>o.start[k]+=dist(s,NOW[k])/R*CM);
  for(let i=0;i<M;i++){const t=Math.floor(u()*T),s=D[Math.floor(u()*n)].X[t],K=T-t,a=roll(f,s,K),b=roll(world,s,K);for(let k=0;k<=T;k++){const j=Math.min(k,K);o.branch[k]+=dist(a[j],b[j])/R/M*CM;o.off[k]+=near(b[j])/R/M*CM}}}}}
