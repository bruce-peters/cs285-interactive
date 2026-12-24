// One demonstration, four reward functions. Which of them make the demonstration optimal, and what does each do when the laptop moves?
import {NX,NZ,N,START,GOAL,id,near,route,shortest,LAP} from './l20-grid.sim.js';
export const DEMO=route([START,id(0,1),id(10,1),GOAL],15); // back, across along the second row, and forward again
// reward for entering a cell
export const REWARDS={
  zero:()=>0,
  short:()=>-1,
  laptop:(s,L)=>near(s,L)?-3:-1,
  lane:s=>(s/NX|0)>1&&s%NX>0&&s%NX<10?-3:-1};
export const table=(name,L)=>Float64Array.from({length:N},(_,s)=>REWARDS[name](s,L));
export const total=(P,r)=>P.slice(1).reduce((t,s)=>t+r[s],0);
export function explain(name){const r=table(name,LAP),b=shortest(r,START,GOAL);return{demo:total(DEMO,r),best:b.V[START]}}
export function plan(name,L){const r=table(name,L);if(name==='zero')return null;return shortest(r,START,GOAL).P}
export const touches=(P,L)=>P.filter(s=>near(s,L)).length;
