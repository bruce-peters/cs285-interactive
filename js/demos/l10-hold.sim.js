// Balance the pole near upright with LQR. The real pole is the nonlinear one from l10-swing. LQR gets its straight-line version at th = 0.
// Random pushes hit the pole: each step its turning rate gets an extra kick of size sigma (rad/s).
import {backward,mv,mul,tr,add,dot,total} from './l10-math.sim.js';import {pole} from './l10-swing.sim.js';
export const P=pole(),T=150,COST=[4,.2,4,.1],TRACK=.33,FALL=1.0;
const F=P.F([0,0,0,0],[0]);
export const solve=r=>backward(Array.from({length:T},()=>({F,f:[0,0,0,0],C:[0,1,2,3,4].map(i=>[0,1,2,3,4].map(j=>i===j?(i<4?COST[i]:r):0)),c:[0,0,0,0,0]})),4);
export const stepCost=(x,u,r)=>.5*(COST.reduce((s,w,i)=>s+w*x[i]*x[i],0)+r*u*u);
// gains(t) gives K, or null for "replay the plan": the plan for a pole that starts upright is u = 0 all the way.
export function run(B,{sigma=0,lean=0,feedback=true,linear=false,steps=T},u){let x=[0,0,lean,0];const X=[x],U=[];let end=null;
  for(let t=0;t<steps;t++){const a=feedback?mv(B[Math.min(t,T-1)].K,x):[0];U.push(a[0]);x=linear?mv(F,[...x,...a]):P.f(x,a);x=[x[0],x[1],x[2],x[3]+sigma*u.normal()];X.push(x);if(!linear&&(Math.abs(x[2])>FALL||Math.abs(x[0])>TRACK)){end=Math.abs(x[0])>TRACK?'track':'fell';break}}
  return{X,U,end}}
// Spread of the state on the straight-line model: S' = (A+BK) S (A+BK)' + W
export function spread(B,sigma,steps=T){let S=Array.from({length:4},()=>Array(4).fill(0));const O=[S],W=[0,1,2,3].map(i=>[0,1,2,3].map(j=>i===3&&j===3?sigma*sigma:0));for(let t=0;t<steps;t++){const K=B[t].K[0],M=F.map(r=>r.slice(0,4).map((v,j)=>v+r[4]*K[j]));S=add(mul(mul(M,S),tr(M)),W);O.push(S)}return O}
// Expected extra cost from noise: sum over t of 1/2 trace(V_{t+1} W)
export const noiseCost=(B,sigma)=>{let s=0;for(let t=0;t<T-1;t++)s+=.5*B[t+1].V[3][3]*sigma*sigma;return s};
