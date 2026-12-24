// Dyna with tables. Every real step is stored in a model (what followed after this tile and move) and Q is updated once.
// Every step costs 1 until the tray is reached, so -max Q is the number of steps the arm still expects. Then K remembered steps are replayed from the model and update Q in the same way.
export const NX=8,NZ=5,NS=NX*NZ,DIRS=[[0,-1],[1,0],[0,1],[-1,0]],START=32,GOAL=7,ALPHA=.5,EPS=.1;
// a wall in row 2 (0 = back). gap 'right': open at the right end, gap 'left': open at the left end
export const wall=gap=>s=>{const i=s%NX,j=s/NX|0;return j===2&&(gap==='right'?i<NX-1:i>0)};
export const next=(W,s,a)=>{const i=s%NX+DIRS[a][0],j=(s/NX|0)+DIRS[a][1],n=j*NX+i;return i<0||j<0||i>=NX||j>=NZ||W(n)?s:n};
export const maxQ=(Q,s)=>Math.max(Q[s*4],Q[s*4+1],Q[s*4+2],Q[s*4+3]);
export const greedy=(Q,s,u)=>{const m=maxQ(Q,s),B=[0,1,2,3].filter(a=>Q[s*4+a]>=m-1e-12);return B[Math.floor(u()*B.length)]};
export function agent(u,gap='right'){return{Q:new Float64Array(NS*4),M:new Map(),s:START,n:0,real:0,imagined:0,lens:[],gap,u,last:[]}}
const learn=(A,s,a,r,n)=>{A.Q[s*4+a]+=ALPHA*(r+(n===GOAL?0:maxQ(A.Q,n))-A.Q[s*4+a])};
// one real step, then K imagined ones. Returns true when the run ends.
export function step(A,K){const{u}=A,s=A.s,a=u()<EPS?Math.floor(u()*4):greedy(A.Q,s,u),n=next(wall(A.gap),s,a),r=-1;A.real++;A.n++;learn(A,s,a,r,n);const key=s*4+a;if(!A.M.has(key))(A.keys??=[]).push(key);A.M.set(key,[r,n]);A.last=[];
  for(let k=0;k<K;k++){const q=A.keys[Math.floor(u()*A.keys.length)],[R,N]=A.M.get(q);learn(A,q>>2,q&3,R,N);A.imagined++;A.last.push(q>>2)}
  A.s=n;if(n===GOAL){A.lens.push(A.n);A.n=0;A.s=START;return true}return false}
export function episode(A,K,cap=5000){for(let i=0;i<cap;i++)if(step(A,K))return A.lens.at(-1);A.lens.push(A.n);A.n=0;A.s=START;return cap}
// shortest number of steps from the start
export function shortest(gap){const W=wall(gap),d=Array(NS).fill(1e9);d[START]=0;const q=[START];while(q.length){const s=q.shift();if(s===GOAL)return d[s];for(let a=0;a<4;a++){const n=next(W,s,a);if(d[n]>d[s]+1){d[n]=d[s]+1;q.push(n)}}}return null}
// steps per run, averaged over R arms, one arm per call of step(). The gap moves before run number move.
export function averager(K,runs,R,rng,move=null){const o=Array(runs).fill(0);let r=0;return{o,get done(){return r>=R},step(){const A=agent(rng(++r));for(let e=0;e<runs;e++){if(e===move)A.gap='left';o[e]+=episode(A,K)/R}}}}
