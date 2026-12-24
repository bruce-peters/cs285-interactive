// Clip 4: the N-step target for one state and action, from logged attempts that contain random moves.
// Task: hold a camera over a part. Each step pays 1 over the part and less further away. Bumping a mug costs 1. It never ends, so there is always a rest to guess.
export const NX=8,NZ=4,G=.9,START=[0,2],GOAL=[6,1],MUGS=[[3,1],[3,2],[5,3]],MOVES=[[1,0],[0,1],[0,-1],[-1,0],[0,0]],LEN=30;
const id=(i,j)=>j*NX+i,mug=new Set(MUGS.map(([i,j])=>id(i,j)));export const s0=id(...START),cell=s=>[s%NX,Math.floor(s/NX)];
const pay=s=>{const[i,j]=cell(s);return Math.max(0,1-(Math.abs(i-GOAL[0])+Math.abs(j-GOAL[1]))/7)};
export function step(s,a){const[i,j]=cell(s),x=i+MOVES[a][0],z=j+MOVES[a][1];if(x<0||x>=NX||z<0||z>=NZ)return[s,pay(s)];const n=id(x,z);return mug.has(n)?[s,pay(s)-1]:[n,pay(n)]}
export const Q=(()=>{const q=new Float64Array(NX*NZ*5);for(let t=0;t<400;t++)for(let s=0;s<NX*NZ;s++)for(let a=0;a<5;a++){const[n,r]=step(s,a);q[s*5+a]=r+G*Math.max(...q.subarray(n*5,n*5+5))}return q})();
export const V=s=>Math.max(...Q.subarray(s*5,s*5+5)),good=(s,a)=>Q[s*5+a]>V(s)-1e-9,TRUE=V(s0);const greedy=s=>[0,1,2,3,4].find(a=>good(s,a));
// one logged attempt: the first action is the good one, after that a random move with probability eps
export function attempt(u,eps){const path=[];let s=s0;for(let t=0;t<LEN;t++){const a=t&&u()<eps?Math.floor(5*u()):greedy(s),[n,r]=step(s,a);path.push({s,a,r,n});s=n}return path}
// y = m real rewards + G^m * k * V(s after them), where k is how much of the true value the network has learned. m is N, or (cut) stops at the first move the greedy policy would not make.
export function target(path,N,k,cut){let m=N;if(cut)for(let t=1;t<m;t++)if(!good(path[t].s,path[t].a)){m=t;break}
  let real=0;for(let t=0;t<m;t++)real+=G**t*path[t].r;const end=path[m-1].n,guess=G**m*k*V(end);return{y:real+guess,real,guess,m,end}}
export function stats(paths,N,k,cut){let a=0,b=0,m=0;for(const p of paths){const t=target(p,N,k,cut);a+=t.y;b+=t.y*t.y;m+=t.m}const n=paths.length;a/=n;return{mean:a,sd:Math.sqrt(Math.max(0,b/n-a*a)),err:Math.sqrt(Math.max(0,b/n-2*a*TRUE+TRUE*TRUE)),m:m/n}}
