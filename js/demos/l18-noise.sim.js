// Lecture 18 clip 3. Two ways to estimate d/dmu E_{z ~ N(mu, sigma^2)}[ r(z) ], for the leaning peg of clip 2 with x = 1:
// r(z) = log p(x|z) + log p(z). Score: r(z) (z-mu)/sigma^2 uses only the height of r. Path: r'(z) uses its slope.
import {logJoint,grad,elbo} from './l18-bound.sim.js';
export const X=1,S=.3;
export const r=z=>logJoint(X,z,S),dr=z=>(X-z*z/2)*z/(S*S)-z;
export const score=(e,m,v,b=0)=>(r(m+v*e)-b)*e/v,path=(e,m,v)=>dr(m+v*e);
export const J=(m,v)=>elbo(X,m,v,S),truth=(m,v)=>grad(X,m,v,S)[0];
// mean and spread of one-sample estimates, by quadrature over eps
export function stats(m,v,b=0){const o={score:[0,0],path:[0,0]},h=.01;for(let e=-7;e<=7;e+=h){const w=Math.exp(-e*e/2)/Math.sqrt(2*Math.PI)*h;for(const[k,g]of[['score',score(e,m,v,b)],['path',path(e,m,v)]]){o[k][0]+=w*g;o[k][1]+=w*g*g}}
  for(const k in o)o[k][1]=Math.sqrt(Math.max(0,o[k][1]-o[k][0]**2));return o}
// n separate estimates, each the average of M samples; both estimators see the same noise
export function repeats(m,v,M,n,u){const a=new Float64Array(n),b=new Float64Array(n);for(let i=0;i<n;i++){let s=0,p=0;for(let j=0;j<M;j++){const e=u.normal();s+=score(e,m,v);p+=path(e,m,v)}a[i]=s/M;b[i]=p/M}return{score:a,path:b}}
// gradient ascent on mu with sigma fixed
export function train(kind,m,v,M,lr,n,u){const out=[m];for(let i=0;i<n;i++){let g=0;for(let j=0;j<M;j++){const e=u.normal();g+=kind==='path'?path(e,m,v):score(e,m,v)}m+=lr*g/M;m=Math.max(-2.4,Math.min(2.4,m));out.push(m)}return out}
