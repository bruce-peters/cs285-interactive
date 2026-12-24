// One number is unknown: how far a block slides per unit of push (friction). Bayesian linear regression through the origin gives a best guess and a spread.
// Push a in cm = the slide you would get if the gain were 1. Real slide = W a + noise. The table ends EDGE cm after the start.
import {cdf,pdf} from './l11-math.sim.js';
export const W=1,SIG=2,EDGE=53,FIRST=[10,14,18],PRIOR=.5; // prior: gain 1 give or take 0.5
export const slide=(a,u)=>W*a+SIG*u.normal();
export function fit(D){let p=1/PRIOR**2,b=1/PRIOR**2;for(const[a,x]of D){p+=a*a/SIG**2;b+=a*x/SIG**2}return{w:b/p,s:Math.sqrt(1/p)}}
export const predict=(m,a)=>({mean:m.w*a,std:Math.hypot(m.s*a,SIG),model:m.s*a});
export const reward=(x,L)=>x<EDGE?x:-L;                       // closer to the edge is better, over it costs L
export function expected(m,a,L){const{mean,std}=predict(m,a),z=(EDGE-mean)/std,P=cdf(z);return{r:mean*P-std*pdf(z)-L*(1-P),fall:1-P}}
export function plan(m,how,L){let b=-1e9,a=0;for(let q=1;q<=90;q+=.25){const p=predict(m,q),v=how==='mean'?(p.mean<EDGE-.5?p.mean:-1e6):how==='worst'?(p.mean+2*p.std<EDGE?p.mean:-1e6):expected(m,q,L).r;if(v>b){b=v;a=q}}return{a,...predict(m,a),...expected(m,a,L)}}
// play n rounds from the three gentle pushes; returns the rewards
export function rounds(how,L,n,u){const D=FIRST.map(a=>[a,slide(a,u)]),R=[];for(let i=0;i<n;i++){const p=plan(fit(D),how,L),x=slide(p.a,u);R.push({x,r:reward(x,L),a:p.a});D.push([p.a,x])}return R}
