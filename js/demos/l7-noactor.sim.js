// Q-values from a replay buffer that a random policy filled, on a 6 x 4 grid. The tray pays 1, everything else 0, gamma 0.9.
// The actor in the target is softmax(Q / T). At T = 0 it is the argmax, and the target becomes the Q-learning target.
export const NX=6,NZ=4,S=NX*NZ,TRAY=5,WALL=[8,14,16,10],G=.9,MOVES=[[1,0],[-1,0],[0,-1],[0,1]];
export const move=(s,a)=>{const i=s%NX+MOVES[a][0],j=(s/NX|0)+MOVES[a][1],n=j*NX+i;return i<0||j<0||i>=NX||j>=NZ||WALL.includes(n)?s:n};
export const open=s=>!WALL.includes(s)&&s!==TRAY;
export function buffer(n,u){const D=[];let s=18,t=0;for(let i=0;i<n;i++){const a=Math.floor(4*u()),n2=move(s,a),end=n2===TRAY;D.push([s,a,end?1:0,n2,end]);s=n2;if(end||++t>40){do s=Math.floor(S*u());while(!open(s));t=0}}return D}
export const actor=(q,T)=>{const m=Math.max(...q);if(T<=0){const k=q.indexOf(m);return q.map((_,i)=>i===k?1:0)}const w=q.map(x=>Math.exp((x-m)/T)),z=w.reduce((a,b)=>a+b);return w.map(x=>x/z)};
export const next=(q,T)=>actor(q,T).reduce((s,p,i)=>s+p*q[i],0);
export const fresh=()=>Array.from({length:S},()=>[0,0,0,0]);
// One minibatch from the buffer: y = r + gamma E_{a'~actor}[Q(s',a')], then a step of size lr toward y.
export function learn(Q,D,T,u,batch=32,lr=.3){let last;const Y=[];for(let k=0;k<batch;k++){const d=D[Math.floor(u()*D.length)],[s,a,r,n,end]=d,y=r+(end?0:G*next(Q[n],T));Y.push([s,a,y]);last={d,y}}for(const[s,a,y]of Y)Q[s][a]+=lr*(y-Q[s][a]);return last}
// The same thing solved to the end, for the claims and the target line.
export function solve(T){let Q=fresh();for(let k=0;k<400;k++)Q=Q.map((q,s)=>open(s)?q.map((_,a)=>{const n=move(s,a);return n===TRAY?1:G*next(Q[n],T)}):q);return Q}
// Average number of moves the actor needs from tile s to the tray.
export function steps(Q,T,s,cap=200){let p=new Float64Array(S),m=0;p[s]=1;for(let t=0;t<cap;t++){const n=new Float64Array(S);let left=0;for(let i=0;i<S;i++)if(p[i]>1e-12){left+=p[i];actor(Q[i],T).forEach((w,a)=>{const j=move(i,a);if(j!==TRAY)n[j]+=w*p[i]})}m+=left;p=n}return m}
