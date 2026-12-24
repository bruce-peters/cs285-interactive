// The table top of Lecture 20: 11 by 7 cells, a cup to carry from the left to the right, a laptop in between.
// A run is T cells long: s_1 (start) ... s_T. Moves: one cell in four directions, or stay. Reward depends on the cell.
export const NX=11,NZ=7,N=NX*NZ,MOVES=[[1,0],[-1,0],[0,1],[0,-1],[0,0]],id=(x,z)=>z*NX+x,START=id(0,3),GOAL=id(10,3),LAP=[5,4]; // laptop: 3 by 2 cells, LAP is its middle front cell
export const NEXT=Array.from({length:N},(_,s)=>MOVES.map(([dx,dz])=>{const x=s%NX+dx,z=(s/NX|0)+dz;return x<0||z<0||x>=NX||z>=NZ?s:id(x,z)}));
// distance in cells to a laptop at [x,z] (it covers x-1..x+1 and z-1..z). 0 on top of it
export const gap=(s,[x,z]=LAP)=>{const a=s%NX,b=s/NX|0;return Math.max(0,x-1-a,a-x-1,z-1-b,b-z)},near=(s,L)=>gap(s,L)<=1;
export const lse=v=>{let m=-Infinity;for(const x of v)if(x>m)m=x;let z=0;for(const x of v)z+=Math.exp(x-m);return m+Math.log(z)};
// Backward messages in log form. V[t][s] = log beta_t(s) = r(s) + log sum_a exp V[t+1][s'], pi_t(a|s) = exp(V[t+1][s'] - log sum).
export function soft(r,T){const V=[Float64Array.from(r)],P=[];for(let t=T-2;t>=0;t--){const W=V[0],v=new Float64Array(N),p=new Float64Array(N*5);for(let s=0;s<N;s++){const q=NEXT[s].map(n=>W[n]),z=lse(q);for(let a=0;a<5;a++)p[s*5+a]=Math.exp(q[a]-z);v[s]=r[s]+z}V.unshift(v);P.unshift(p)}return{V,pi:P}}
// Forward pass: expected number of visits to each cell in one run
export function visits(pi,start=START){const T=pi.length+1,mu=new Float64Array(N);let p=new Float64Array(N);p[start]=1;for(let t=0;t<T;t++){for(let s=0;s<N;s++)mu[s]+=p[s];if(t<T-1){const q=new Float64Array(N);for(let s=0;s<N;s++)if(p[s])for(let a=0;a<5;a++)q[NEXT[s][a]]+=p[s]*pi[t][s*5+a];p=q}}return mu}
export function sample(pi,u,start=START){const P=[start];let lp=0;for(const p of pi){const s=P.at(-1);let a=0,x=u();while(a<4&&(x-=p[s*5+a])>=0)a++;lp+=Math.log(p[s*5+a]);P.push(NEXT[s][a])}return{P,lp}}
export const count=paths=>{const c=new Float64Array(N);for(const P of paths)for(const s of P)c[s]+=1/paths.length;return c},sum=(P,r)=>P.reduce((t,s)=>t+r[s],0);
// corner to corner path through cells, z first or x first, then wait at the end until the run is T long
export function route(stops,T,zFirst=true){const P=[stops[0]];for(const g of stops.slice(1)){let s=P.at(-1);const goZ=()=>{while((s/NX|0)!==(g/NX|0)){s+=(g>s?NX:-NX);P.push(s)}},gx=()=>{while(s%NX!==g%NX){s+=g%NX>s%NX?1:-1;P.push(s)}};
    // compare rows properly: g>s is only right once rows differ, which is the case inside goZ
    zFirst?(goZ(),gx()):(gx(),goZ())}while(P.length<T)P.push(P.at(-1));return P.slice(0,T)}
// cheapest path for a reward that is paid on entering a cell, ends at the goal. Ties: keep going the way the list of moves says
export function shortest(r,from,to,pref=[3,0,2,1]){const V=new Float64Array(N).fill(-1e9);V[to]=0;for(let k=0;k<N;k++){let ch=false;for(let s=0;s<N;s++)if(s!==to)for(let a=0;a<4;a++){const n=NEXT[s][a],q=r[n]+V[n];if(n!==s&&q>V[s]+1e-9){V[s]=q;ch=true}}if(!ch)break}
  const P=[from];let s=from;while(s!==to&&P.length<N){for(const a of pref){const n=NEXT[s][a];if(n!==s&&Math.abs(r[n]+V[n]-V[s])<1e-6){s=n;break}}P.push(s)}return{P,V}}
