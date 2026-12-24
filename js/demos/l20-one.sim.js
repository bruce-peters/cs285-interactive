// Carrying a cup past a laptop, with ONE unknown number: psi, how much the person dislikes being close to the laptop.
// Reward of a path = -psi * closeness - 1 for every sideways move - 1.5 per row that it misses the goal by.
import {world,soft,visits,sample,score,dot,uniform,between,lse} from './l20-lane.sim.js';
export const W=world(21,13),MID=6,SIDE=[-1,0,-1];
export const close=new Float64Array(W.n),end=new Float64Array(W.n); // the laptop covers columns 7 to 13, rows 6 to 8
for(let x=0;x<W.nx;x++)for(let z=0;z<W.nz;z++){const dx=Math.max(0,Math.abs(x-10)-3),dz=Math.max(0,Math.abs(z-7)-1.5);close[W.at(x,z)]=Math.exp(-(dx*dx+dz*dz)/4);if(x===W.nx-1)end[W.at(x,z)]=-Math.abs(z-MID)*1.5}
export const reward=psi=>close.map((c,i)=>-psi*c+end[i]),zero=new Float64Array(W.n);
export const nearness=Z=>score(W,Z,close),fixed=Z=>score(W,Z,end,SIDE); // the two parts of a path's reward
export const solve=psi=>{const S=soft(W,reward(psi),SIDE);return{psi,P:S.P,logZ:S.V[W.at(0,MID)],C:dot(visits(W,S.P,MID).mu,close)}};
// average log-likelihood of the demos, and its slope: closeness the model expects minus closeness of the demos
export function likelihood(demos,psi,s=solve(psi)){const C=demos.reduce((t,Z)=>t+nearness(Z),0)/demos.length,F=demos.reduce((t,Z)=>t+fixed(Z),0)/demos.length;return{r:F-psi*C,logZ:s.logZ,L:F-psi*C-s.logZ,g:s.C-C,C,model:s.C}}
export function bestPsi(demos,lo=-2,hi=12){for(let i=0;i<50;i++){const m=(lo+hi)/2;likelihood(demos,m).g>0?lo=m:hi=m}return(lo+hi)/2}
export const people=(rng)=>{const d=(psi,n,seed)=>{const u=rng(seed),P=solve(psi).P;return Array.from({length:n},()=>sample(W,P,MID,u).Z)};return{careful:d(5,6,2),hurried:d(.35,6,4),mixed:[...d(5,5,2),...d(-.5,1,3)]}};
export const paths=(P,n,u)=>Array.from({length:n},()=>sample(W,P,MID,u));
// Clip 3. Estimate the closeness that the reward psi asks for, from paths of ANOTHER policy: plain average and weighted average.
export function estimate(psi,S){const r=reward(psi),lw=S.map(s=>score(W,s.Z,r,SIDE)-s.lp),L=lse(lw),w=lw.map(v=>Math.exp(v-L)),C=S.map(s=>nearness(s.Z));return{w,plain:C.reduce((a,b)=>a+b)/C.length,weighted:C.reduce((a,c,i)=>a+c*w[i],0),ess:1/w.reduce((a,b)=>a+b*b,0)}}
// The loop: move the policy a share c of the way to the best one, draw M paths, take a gradient step on psi.
export function lazy(demos,u,{lr=.15}={}){const A={k:0,psi:0,P:uniform(W),S:[],e:null,C:demos.reduce((t,Z)=>t+nearness(Z),0)/demos.length,truth:0,last:0,
  look(M){A.S=paths(A.P,M,u);A.e=estimate(A.psi,A.S);A.truth=solve(A.psi).C},
  round(c,M,use){A.P=between(W,A.P,solve(A.psi).P,c);A.look(M);A.last=(use?A.e.weighted:A.e.plain)-A.C;A.psi=Math.max(-1,A.psi+lr*A.last);A.k++}};A.look(30);return A}
