// Lecture 23 clip 2. Q-learning on pushing a box over a table, with and without a person who puts it back.
// The gripper pushes from behind, so it needs a free cell behind the box. At the table edge the box can no longer be pushed inward.
// 9 x 7 cells. A push moves the box one cell, 80% of the time straight, 10% to each side. Out in the rim cells it is stuck in that direction.
export const NX=9,NZ=7,START=[1,3],GOAL=[7,3],DIR=[[1,0],[-1,0],[0,-1],[0,1]],SLIP=.1;
const id=(i,j)=>j*NX+i,inside=(i,j)=>i>=0&&j>=0&&i<NX&&j<NZ;
export const can=(i,j,a)=>inside(i-DIR[a][0],j-DIR[a][1]);          // room for the gripper behind the box
export const move=(i,j,a,u)=>{const v=u(),d=v<SLIP?DIR[a<2?2:0]:v<2*SLIP?DIR[a<2?3:1]:DIR[a];const x=i+d[0],y=j+d[1];return inside(x,y)?[x,y]:[i,j]};
const at=(s,g)=>s[0]===g[0]&&s[1]===g[1];
// kind: 'human' = a person puts the box back at the start after every try. 'one' = nobody does, one task. 'two' = nobody does, a second task pushes the box back.
// A person also steps in when the box is stuck in a corner or the try makes no progress for 60 pushes.
export function make(kind){return{kind,Q:[0,1].map(()=>new Float64Array(NX*NZ*4)),seen:new Float64Array(NX*NZ),s:[...START],task:0,n:0,age:0,help:0,tries:0}}
export const target=(w)=>w.task?START:GOAL;
const greedy=(q,s,u)=>{let b=-1,v=-1e9;for(let a=0;a<4;a++){if(!can(...s,a))continue;const x=q[id(...s)*4+a]+1e-6*u();if(x>v){v=x;b=a}}return[b,v]};
export const stuck=s=>DIR.filter((_,a)=>can(...s,a)).length<2;
export function push(w,u,eps=.15,lr=.3,gam=.95){const q=w.Q[w.task],g=target(w),s=w.s;let a=greedy(q,s,u)[0];if(u()<eps){const c=[0,1,2,3].filter(k=>can(...s,k));a=c[Math.floor(u()*c.length)]}
  const n=move(...s,a,u),done=at(n,g),nx=done?0:greedy(q,n,u)[1],k=id(...s)*4+a;q[k]+=lr*((done?1:0)-.02+gam*nx-q[k]);w.seen[id(...n)]++;w.s=n;w.n++;w.age++;let human=false;
  const end=()=>{w.age=0;w.tries++};
  if(w.kind==='human'){if(done||w.age>=30||stuck(n)){w.s=[...START];w.help++;human=true;end()}}
  else if(stuck(n)||w.age>=60){w.s=[2+Math.floor(u()*5),2+Math.floor(u()*3)];w.help++;human=true;end()}
  else if(done){end();if(w.kind==='two')w.task=1-w.task}
  return{a,from:s,to:n,human,done}}
// Success of the greedy policy for the main task, from the usual start and from everywhere.
export function test(w,u,n=3,max=30){const q=w.Q[0],go=s=>{for(let k=0;k<max;k++){if(at(s,GOAL))return 1;if(stuck(s))return 0;s=move(...s,greedy(q,s,u)[0],u)}return at(s,GOAL)?1:0};let a=0,b=0,c=0;for(let k=0;k<60;k++)a+=go([...START])/60;for(let i=1;i<NX-1;i++)for(let j=1;j<NZ-1;j++)for(let k=0;k<n;k++){b+=go([i,j]);c++}return{usual:a,wide:b/c}}
// A whole training run with a checkpoint every STEP pushes.
export const STEP=400,TOTAL=8000;
export function history(kind,rng){const w=make(kind),u=rng(1),H=[];const snap=()=>H.push({n:w.n,help:w.help,Q:w.Q.map(q=>q.slice()),seen:w.seen.slice(),...test(w,rng(9))});snap();while(w.n<TOTAL){push(w,u);if(w.n%STEP===0)snap()}return H}
