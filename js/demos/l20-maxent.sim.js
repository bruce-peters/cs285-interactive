// MaxEnt IRL on the table grid. Reward: one number per cell, or two features (at the goal, close to the laptop).
import {N,NX,START,GOAL,LAP,id,gap,soft,visits,count,route,sum,sample} from './l20-grid.sim.js';
export const T=18;
export const features=L=>[Float64Array.from({length:N},(_,s)=>s===GOAL?1:0),Float64Array.from({length:N},(_,s)=>Math.exp(-(gap(s,L)**2)/1.2))];
export const via=(x,z,first=true)=>route([START,id(x,z),GOAL],T,first); // a demonstration that passes through a chosen cell
export const PRESET={behind:[route([START,id(1,1),id(9,1),GOAL],T),route([START,id(2,1),id(10,1),GOAL],T),route([START,id(0,0),id(9,0),GOAL],T)],front:[route([START,id(1,5),id(9,5),GOAL],T),route([START,id(2,6),id(8,6),GOAL],T,false)]};
PRESET.both=[PRESET.behind[0],PRESET.front[0]];
export function irl(paths,kind){const A={kind,paths,k:0,psi:new Float64Array(kind==='cell'?N:2),lap:LAP};const F=features(LAP);A.mE=count(paths);
  // reward map for the present weights; with features it can also be worked out for a laptop somewhere else
  A.reward=(L=LAP)=>{if(kind==='cell')return A.psi;const f=features(L);return Float64Array.from({length:N},(_,s)=>A.psi[0]*f[0][s]+A.psi[1]*f[1][s])};
  A.look=()=>{const S=soft(A.reward(),T);A.pi=S.pi;A.mu=visits(S.pi);A.L=paths.reduce((t,P)=>t+sum(P,A.reward()),0)/paths.length-S.V[0][START];A.gap=0;for(let s=0;s<N;s++)A.gap+=Math.abs(A.mE[s]-A.mu[s])/2};
  A.grad=()=>{const d=A.mE.map((v,s)=>v-A.mu[s]);return kind==='cell'?d:Float64Array.from(F,f=>f.reduce((t,v,s)=>t+v*d[s],0))};
  // one step uphill. If a step would make the likelihood worse it is too long: halve it and try again
  A.lr=kind==='cell'?.3:.12;A.step=()=>{const g=A.grad(),o=A.psi.slice(),L=A.L;for(let i=0;i<12;i++){A.psi=o.map((v,j)=>v+A.lr*g[j]);A.look();if(A.L>=L-1e-9)break;A.lr/=2}A.k++};A.look();return A}
