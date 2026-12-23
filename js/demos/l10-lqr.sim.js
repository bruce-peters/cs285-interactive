// The gripper slides along a rail. State x = [p, v] (m, m/s), action u = acceleration (m/s^2), DT seconds per step.
// Cost per step: 1/2 (p-g)^2 + 1/2 QV v^2 + 1/2 r u^2. The goal g shows up only in the linear part c, so it ends up in k_t.
import {backward,mv} from './l10-math.sim.js';
export const DT=.05,T=40,QV=.01,P0=-.3;
export const problem=(r,g=0)=>Array.from({length:T},()=>({F:[[1,DT,DT*DT/2],[0,1,DT]],f:[0,0],C:[[1,0,0],[0,QV,0],[0,0,r]],c:[-g,0,0]}));
export const solve=(r,g)=>backward(problem(r,g),2);
export function forward(B,x1=[P0,0]){const X=[x1],U=[];for(let t=0;t<T;t++){const[p,v]=X[t],u=mv(B[t].K,X[t])[0]+B[t].k[0];U.push(u);if(t<T-1)X.push([p+DT*v+DT*DT/2*u,v+DT*u])}return{X,U}}
export const cost=({X,U},r,g)=>X.reduce((s,[p,v],t)=>s+.5*(p-g)**2+.5*QV*v*v+.5*r*U[t]**2,0);
// V_t(x) including the constant, so that the bottom of the bowl is a true cost
export function value(B,t,r,g){const b=B[t],c=consts(B,g)[t];return(p,v)=>.5*(b.V[0][0]*p*p+2*b.V[0][1]*p*v+b.V[1][1]*v*v)+b.v[0]*p+b.v[1]*v+c}
export function consts(B,g){const O=Array(T);let c=0;for(let t=T-1;t>=0;t--){const{k,Q,q}=B[t];c+=.5*g*g+q[2]*k[0]+.5*Q[2][2]*k[0]*k[0];O[t]=c}return O}
