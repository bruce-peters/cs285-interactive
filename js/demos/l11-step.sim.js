// How far to move the policy on a learned model. The policy is a Gaussian over one number x (how fast the arm slides a part), fixed width SD.
// The real score climbs with speed until the part tips over: a slope and then a cliff. The model is Bayesian regression: a straight line plus bumps.
import {chol,solveL,solveLT,dot} from './l11-math.sim.js';
export const SD=.1,TRY=8,NOISE=.04,START=-.72,EDGE=.55,ROUNDS=12;
export const truth=x=>{const up=.2+.6*(x+1)/1.55;return x<EDGE?up:Math.max(.02,up-6*(x-EDGE))};
const CX=[...Array(13)].map((_,i)=>-1.08+i*.18),W=.17,PB=.15,PL=1; // spread of the bumps, spread of the line
const phi=x=>[1,x,...CX.map(c=>Math.exp(-((x-c)**2)/(2*W*W)))];
export const GRID=[...Array(101)].map((_,i)=>-1+i*.02),F=GRID.map(phi);
export function fit(D){const m=CX.length+2,A=Array.from({length:m},(_,i)=>{const r=new Float64Array(m);r[i]=1/(i<2?PL:PB)**2;return r}),b=new Float64Array(m);for(const[x,y]of D){const f=phi(x);for(let i=0;i<m;i++){b[i]+=f[i]*y/NOISE**2;for(let j=0;j<=i;j++)A[i][j]+=f[i]*f[j]/NOISE**2}}
  const L=chol(A),w=solveLT(L,solveL(L,b));return GRID.map((x,i)=>{const v=solveL(L,F[i]);return[dot(w,F[i]),Math.sqrt(dot(v,v))]})} // on the grid: mean and spread of the prediction
export const kl=(a,b)=>(a-b)**2/(2*SD*SD),reach=eps=>SD*Math.sqrt(2*eps);
// expected score of a policy centered at grid point i under values v
const smooth=(v,i)=>{let s=0,n=0;for(let k=-12;k<=12;k++){const j=i+k;if(j<0||j>=v.length)continue;const w=Math.exp(-((k*.02)**2)/(2*SD*SD));s+=w*v[j];n+=w}return s/n};
export const real=x=>{const i=Math.round((x+1)/.02);return smooth(GRID.map(truth),i)};
export function move(M,at,{rule,eps,lam}){const v=M.map(([m,s])=>m-(rule==='doubt'?lam*s:0));let b=-1e9,k=0;GRID.forEach((x,i)=>{if(rule==='trust'&&kl(x,at)>eps+1e-9)return;const q=smooth(v,i);if(q>b){b=q;k=i}});return{at:GRID[k],said:smooth(M.map(q=>q[0]),k)}}
export const collect=(at,u)=>Array.from({length:TRY},()=>{const x=Math.max(-1,Math.min(1,at+SD*u.normal()));return[x,truth(x)+NOISE*u.normal()]});
export function rounds(o,n,u){let at=Math.round((START+1)/.02)*.02-1,D=collect(at,u);const R=[{at,real:real(at),said:null,D,M:fit(D)}];for(let i=0;i<n;i++){const M=R.at(-1).M,m=move(M,at,o);at=m.at;D=D.concat(collect(at,u));R.push({at,real:real(at),said:m.said,D,M:fit(D)})}return R}
