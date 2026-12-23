// A pole hinged at the gripper. State [p, v, th, w]: gripper position and speed (m, m/s), pole angle from upright and its rate.
// The action u is the gripper's acceleration (m/s^2). Point mass at length L, no friction.
import {ilqrStep,backward,approx,forward,promised,total,rollout} from './l10-math.sim.js';
export const G=9.81;
export const pole=({L=.18,dt=.02}={})=>({n:4,m:1,dt,L,
  f:([p,v,th,w],[u])=>{const w1=w+dt*(G*Math.sin(th)-u*Math.cos(th))/L,v1=v+dt*u;return[p+dt*v1,v1,th+dt*w1,w1]},
  F:([p,v,th,w],[u])=>{const a=dt*(G*Math.cos(th)+u*Math.sin(th))/L,b=-dt*Math.cos(th)/L;
    return[[1,dt,0,0,dt*dt],[0,1,0,0,dt],[0,0,1+dt*a,dt,dt*b],[0,0,a,1,b]]}});
// Swing-up: cheap effort on the way, a big quadratic cost on the last state. th = pi hangs down, th = 0 is upright.
export function swingUp({r=.02,T=100,...o}={}){const P=pole(o),q=[1,0,0,0].map(v=>v*2),e=[300,20,300,12];
  P.r=r;P.T=T;P.cost=(x,[u],t)=>{let s=.5*r*u*u;const w=t===T-1?e:q;for(let i=0;i<4;i++)s+=.5*w[i]*x[i]*x[i];return s};
  P.grad=(x,[u],t)=>{const w=t===T-1?e:q;return{c:[...x.map((v,i)=>w[i]*v),r*u],C:[0,1,2,3,4].map(i=>[0,1,2,3,4].map(j=>i===j?(i<4?w[i]:r):0))}};
  P.x1=[0,0,Math.PI,0];return P}
export function solve(P,{iters=40,search=true}={}){let U=Array.from({length:P.T},()=>[0]),X=rollout(P,P.x1,U);const H=[{X,U,J:total(P,X,U),a:null}];
  for(let i=0;i<iters;i++){const s=ilqrStep(P,X,U,{search});H[i].B=s.B;H[i].a=s.a;X=s.X;U=s.U;H.push({X,U,J:s.J});if(!isFinite(s.J))break}
  return H}
export {forward,promised,backward,approx};
