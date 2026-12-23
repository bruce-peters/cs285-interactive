// The gripper moves left to right at a steady speed. The action pushes it sideways. State [y, w]: sideways position (cm) and speed (cm/step).
// Cost: stay near an S-shaped target curve, with a small price on effort. x_{t+1} = A x_t + B u_t.
import {backward} from './l10-math.sim.js';
export const R=.02,F=[[1,1,.5],[0,1,1]],X1=[0,0];
export const target=(t,T)=>12*Math.sin(2*Math.PI*(t-1)/(T-1));
export const run=U=>{const X=[X1];for(let t=0;t<U.length-1;t++){const[y,w]=X[t];X.push([y+w+.5*U[t],w+U[t]])}return X};
export const cost=(X,U)=>X.reduce((s,x,t)=>s+.5*(x[0]-target(t+1,X.length))**2+.5*R*U[t]**2,0);
// The gradient by backpropagation through time: lam_t = dCost/dx_t.
export function grad(U){const T=U.length,X=run(U),g=Array(T);let a=0,b=0;for(let t=T-1;t>=0;t--){g[t]=R*U[t]+(t<T-1?.5*a+b:0);const e=X[t][0]-target(t+1,T);if(t<T-1)b=a+b;a=a+e}return g}
// Curvature of the cost in the actions (constant, because this problem is quadratic), and its largest and smallest eigenvalue.
export function hessian(T){const g0=grad(Array(T).fill(0));return g0.map((_,j)=>{const e=Array(T).fill(0);e[j]=1;return grad(e).map((v,i)=>v-g0[i])})}
export function eig(H){const n=H.length,mv=x=>H.map(r=>r.reduce((s,a,i)=>s+a*x[i],0));const pow=f=>{let x=H.map((_,i)=>1+.3*Math.sin(i*2.1)),l=0;for(let k=0;k<4000;k++){const y=f(x);l=Math.hypot(...y);x=y.map(v=>v/l)}return l};const hi=pow(mv);return[hi,hi-pow(x=>{const y=mv(x);return x.map((v,i)=>hi*v-y[i])})]}
export function descend(T,steps){const lr=1/eig(hessian(T))[0];let U=Array(T).fill(0);const J=[cost(run(U),U)],all=[U];for(let k=0;k<steps;k++){const g=grad(U);U=U.map((v,i)=>v-lr*g[i]);J.push(cost(run(U),U));all.push(U)}return{J,all,lr}}
export function lqr(T){const S=Array.from({length:T},(_,t)=>({F,f:[0,0],C:[[1,0,0],[0,0,0],[0,0,R]],c:[-target(t+1,T),0,0]})),B=backward(S,2),X=[X1],U=[];for(let t=0;t<T;t++){U.push(B[t].K[0][0]*X[t][0]+B[t].K[0][1]*X[t][1]+B[t].k[0]);if(t<T-1)X.push([X[t][0]+X[t][1]+.5*U[t],X[t][1]+U[t]])}return{X,U,J:cost(X,U)}}
