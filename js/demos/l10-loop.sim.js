// Move the gripper from START to GOAL in T steps. The plan spreads what is left of the distance over the steps that are left.
// The real step differs from the model: it is turned by `bend` degrees, and random noise of size sigma is added.
export const T=36,START=[-1.7,.35],GOAL=[1.7,-.25],HIT=.32,WIN=.13,MUGS=[[-.05,.68],[.1,-.6]],CM=18.5;
export const LOOKS=[1,2,3,4,6,9,12,18,36]; // how many times the policy sees the state. 1 = open loop, 36 = every step
export function rollout(looks,sigma,bend,u){const k=T/looks,P=[START],c=Math.cos(bend*Math.PI/180),s=Math.sin(bend*Math.PI/180);let[x,z]=START,a=[0,0],hit=false;const seen=[];
  for(let t=0;t<T;t++){if(t%k===0){a=[(GOAL[0]-x)/(T-t),(GOAL[1]-z)/(T-t)];seen.push(t)}
    x+=c*a[0]-s*a[1]+sigma*u.normal();z+=s*a[0]+c*a[1]+sigma*u.normal();P.push([x,z]);if(MUGS.some(m=>Math.hypot(x-m[0],z-m[1])<HIT)){hit=true;break}}
  const miss=Math.hypot(x-GOAL[0],z-GOAL[1]);return{P,seen,hit,miss,ok:!hit&&miss<WIN}}
export function rates(looks,sigma,bend,rng,n=2000){const u=rng(5);let ok=0,hit=0,m=0,done=0;for(let i=0;i<n;i++){const r=rollout(looks,sigma,bend,u);ok+=r.ok;hit+=r.hit;if(!r.hit){done++;m+=r.miss*r.miss}}return{ok:ok/n,hit:hit/n,rms:Math.sqrt(m/Math.max(1,done))}}
