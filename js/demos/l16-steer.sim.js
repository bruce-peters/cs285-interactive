// A cloned policy that turns noise into a grip: a = map(w), w from a standard normal. In 1D a perfect flow or diffusion policy is this quantile map.
// Data and critic are the tool of Lecture 15: often the thin end, sometimes the handle, and a critic that is wrong past the end of the tool.
import {xs,dx,beta,real} from './l15-kl.sim.js';
export const W=3.2,NW=161,ws=Array.from({length:NW},(_,i)=>-W+2*W*i/(NW-1));
const cdfN=w=>{const t=1/(1+.2316419*Math.abs(w)),d=.3989423*Math.exp(-w*w/2),p=d*t*(.3193815+t*(-.3565638+t*(1.781478+t*(-1.821256+t*1.330274))));return w>0?1-p:p};
const FB=(()=>{const o=[0];for(let i=1;i<xs.length;i++)o.push(o[i-1]+dx*(beta(xs[i])+beta(xs[i-1]))/2);const z=o.at(-1);return o.map(v=>v/z)})();
export const map=w=>{const u=Math.max(1e-6,Math.min(1-1e-6,cdfN(Math.max(-W,Math.min(W,w)))));let i=1;while(i<FB.length-1&&FB[i]<u)i++;const t=(u-FB[i-1])/Math.max(1e-12,FB[i]-FB[i-1]);return xs[i-1]+dx*Math.max(0,Math.min(1,t))};
// One grip by each method. Q = critic.
export const clone=u=>{const w=u.normal();return{w,a:map(w),all:[[w,map(w)]]}};
export const bestOf=(K,Q,u)=>{const all=Array.from({length:K},()=>{const w=u.normal();return[w,map(w)]});let b=all[0];for(const c of all)if(Q(c[1])>Q(b[1]))b=c;return{w:b[0],a:b[1],all}};
// Push the action itself uphill on the critic, starting from a cloned grip.
export const push=(steps,Q,u)=>{const w=u.normal();let a=map(w);for(let i=0;i<steps;i++)a=Math.max(-2,Math.min(2,a+.12*Math.max(-1,Math.min(1,(Q(a+.03)-Q(a-.03))/.06/.5))));return{w,a,all:[[w,map(w)]]}};
// Learn where to put the noise: a small Gaussian policy over w, trained by gradient ascent on E[Q(map(w))]. The cloned map stays as it is.
export function steer(steps,Q,S=.35){let m=0,s=1;const e=Array.from({length:41},(_,i)=>-2+i/10),pe=e.map(x=>Math.exp(-x*x/2)),z=pe.reduce((a,b)=>a+b),J=(m,s)=>e.reduce((v,x,i)=>v+pe[i]/z*Q(map(Math.max(-2.2,Math.min(2.2,m+s*x)))),0);for(let i=0;i<steps;i++){m+=.25*Math.max(-1,Math.min(1,(J(m+.1,s)-J(m-.1,s))/.2*3));s=Math.max(S,s-.05);m=Math.max(-2,Math.min(2,m))}return{m,s}}
export const steered=(P,u)=>{const w=Math.max(-2.2,Math.min(2.2,P.m+P.s*Math.max(-2,Math.min(2,u.normal()))));return{w,a:map(w),all:[[w,map(w)]]}};
export const average=(f,n=3000)=>{let r=0,o=0,q=0;for(let i=0;i<n;i++){const g=f();r+=real(g.a)/n;o+=(beta(g.a)<.05)/n}return{r,out:o}};
