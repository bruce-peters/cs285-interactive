// Lecture 19 clip 5. Soft value iteration on a table with a mug. 15 x 9 cells of 5 cm, 8 moves, cost = distance in cells.
// V(s) = alpha log sum_a exp((−c + V(s'))/alpha), pi = exp((Q-V)/alpha). alpha = 0 is the ordinary max. Regular backup: moves always work.
export const NX=15,NZ=9,START=[1,4],GOAL=[13,4],MOVES=[[1,0],[1,-1],[1,1],[0,-1],[0,1],[-1,0],[-1,-1],[-1,1]],COST=MOVES.map(([a,b])=>Math.hypot(a,b));
// The mug is in the middle. Cells behind it (j < 4) cost 2% more, so the way in front of it is the best one by a hair.
export const SLOW=1.02,MUG=[7,4],mugAt=(i,j)=>Math.hypot(i-MUG[0],j-MUG[1])<1.75,BOX=[[7,6],[7,7],[7,8]],boxAt=(i,j)=>BOX.some(b=>b[0]===i&&b[1]===j);
const id=(i,j)=>j*NX+i,inside=(i,j)=>i>=0&&j>=0&&i<NX&&j<NZ;
export const cost=(j,a)=>COST[a]*(j+MOVES[a][1]<4?SLOW:1);
export const free=(i,j,box)=>inside(i,j)&&!mugAt(i,j)&&!(box&&boxAt(i,j));
// No cutting of corners: a diagonal needs both side cells free.
export const can=(i,j,a,box)=>{const[dx,dz]=MOVES[a];return free(i+dx,j+dz,box)&&(!dx||!dz||free(i+dx,j,box)&&free(i,j+dz,box))};
export function solve(al,box=false){let V=new Float64Array(NX*NZ).fill(-60);const g=id(...GOAL);V[g]=0;let n=0;
  for(;n<400;n++){let d=0;const W=V.slice();for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++){const s=id(i,j);if(s===g||!free(i,j,box))continue;const q=[];for(let a=0;a<8;a++)if(can(i,j,a,box))q.push(-cost(j,a)+V[id(i+MOVES[a][0],j+MOVES[a][1])]);const m=Math.max(...q);W[s]=al<1e-6?m:m+al*Math.log(q.reduce((x,y)=>x+Math.exp((y-m)/al),0));d=Math.max(d,Math.abs(W[s]-V[s]))}V=W;if(d<1e-9)break}
  const pi=Array.from({length:NX*NZ},()=>null);for(let j=0;j<NZ;j++)for(let i=0;i<NX;i++){const s=id(i,j);if(!free(i,j,box)||s===g)continue;const q=MOVES.map((m,a)=>can(i,j,a,box)?-cost(j,a)+V[id(i+m[0],j+m[1])]:-Infinity),M=Math.max(...q);if(al<1e-6){const k=q.findIndex(x=>x>M-1e-9);pi[s]=q.map((_,a)=>+(a===k))}else{const e=q.map(x=>Math.exp((x-M)/al)),z=e.reduce((x,y)=>x+y);pi[s]=e.map(x=>x/z)}}
  return{V,pi,n}}
// One run in the real world, where the box may have appeared. A blocked move leaves the arm where it is and costs its time.
export function roll(pi,box,u,max=60){let[i,j]=START,c=0;const path=[[i,j]];let bumps=0;for(let k=0;k<max;k++){const p=pi[id(i,j)];let a=0,v=u();while(a<7&&(v-=p[a])>0)a++;c+=cost(j,a);if(can(i,j,a,box)){i+=MOVES[a][0];j+=MOVES[a][1];path.push([i,j])}else bumps++;if(i===GOAL[0]&&j===GOAL[1])return{path,ok:true,c,bumps}}return{path,ok:false,c,bumps}}
// The same thing without luck: push the whole cloud of runs forward, 60 moves long. ok: share that arrives, c: average cost of those,
// back/front: share that passes behind or in front of the mug (counted when a run first enters the middle column).
export function stats(pi,box,max=60){let f=new Float64Array(NX*NZ),g=new Float64Array(NX*NZ),B=0,F=0,ok=0,c=0;f[id(...START)]=1;const goal=id(...GOAL);let seen=[f,new Float64Array(NX*NZ)],cost=[g,new Float64Array(NX*NZ)];
  for(let k=0;k<max;k++){const n=[0,1].map(()=>new Float64Array(NX*NZ)),m=[0,1].map(()=>new Float64Array(NX*NZ));
    for(let v=0;v<2;v++)for(let s=0;s<NX*NZ;s++){const w=seen[v][s];if(!w)continue;const i=s%NX,j=(s-i)/NX;for(let a=0;a<8;a++){const p=pi[s][a];if(!p)continue;let x=i,y=j;if(can(i,j,a,box)){x+=MOVES[a][0];y+=MOVES[a][1]}const q=id(x,y),dm=w*p,dc=cost[v][s]*p+dm*COST[a]*(j+MOVES[a][1]<4?SLOW:1);let to=v;if(!v&&x===7){to=1;if(y<4)B+=dm;else F+=dm}if(q===goal){ok+=dm;c+=dc}else{n[to][q]+=dm;m[to][q]+=dc}}}seen=n;cost=m}
  return{ok,back:B,front:F,c:ok>1e-6?c/ok:null}}
