// Successor representation and successor features on a small grid, computed exactly.
export const NX=8,NZ=5,NS=NX*NZ,DIRS=[[0,-1],[1,0],[0,1],[-1,0]],id=(i,j)=>j*NX+i;
export const go=(s,a)=>{const i=s%NX+DIRS[a][0],j=(s/NX|0)+DIRS[a][1];return i<0||j<0||i>=NX||j>=NZ?s:id(i,j)};
const toward=(s,g)=>{const dx=g%NX-s%NX,dz=(g/NX|0)-(s/NX|0);return Math.abs(dx)>=Math.abs(dz)?dx>0?1:3:dz>0?2:0};
// policies: chance of each of the 4 moves, null = stay. A tenth of the moves is random, spread over the four directions.
export const TRAY=id(6,1),SLIP=.1,ring=s=>{const i=s%NX,j=s/NX|0;return j<=1&&i<6?1:i>=6&&j<3?2:j>=3&&i>1?3:0};
export const POL={tray:s=>s===TRAY?null:toward(s,TRAY),patrol:ring,random:()=>-1};
export function chances(pol,s){const a=POL[pol](s),o=new Float64Array(NS);if(a===null){o[s]=1;return o}for(let b=0;b<4;b++)o[go(s,b)]+=a<0?.25:SLIP/4+(b===a?1-SLIP:0);return o}
export const matrix=pol=>Array.from({length:NS},(_,s)=>chances(pol,s));
// mu[s][i] = (1-g) sum_k g^k p(s_{t+k}=i | s_t=s), by repeating the Bellman update until it stops changing
export function successor(pol,g){const P=matrix(pol);let M=Array.from({length:NS},(_,s)=>{const r=new Float64Array(NS);r[s]=1;return r});for(let k=0;k<4000;k++){let d=0;const N=M.map((_,s)=>{const r=new Float64Array(NS);r[s]=1-g;const p=P[s];for(let n=0;n<NS;n++)if(p[n]){const w=g*p[n],m=M[n];for(let i=0;i<NS;i++)r[i]+=w*m[i]}for(let i=0;i<NS;i++)d=Math.max(d,Math.abs(r[i]-M[s][i]));return r});M=N;if(d<1e-7)break}return M}
// follow the policy and stop after each step with chance 1-g: the tile where it stops is a sample from mu
export function stop(pol,s,g,u,path=null){path?.push(s);while(u()<g){const p=chances(pol,s);let r=u(),n=0;while(n<NS-1&&(r-=p[n])>=0)n++;s=n;path?.push(s)}return s}

// ---- successor features: two trays that end the run and a spill. phi = (reached A, reached B, stepped on the spill) ----
export const A=id(0,0),B=id(7,0),SPILL=[id(3,1),id(4,1),id(3,2),id(4,2),id(3,0),id(4,0)],G=.9,ends=s=>s===A||s===B;
const phi=n=>[n===A?1:0,n===B?1:0,SPILL.includes(n)?1:0],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
export const pay=(n,w)=>dot(phi(n),w);
// best policy for a reward w, by value iteration, with fixed tie breaks
export function best(w){let V=new Float64Array(NS);const q=(s,a)=>{const n=go(s,a);return pay(n,w)+(ends(n)?0:G*V[n])};for(let k=0;k<200;k++){const N=new Float64Array(NS);for(let s=0;s<NS;s++)if(!ends(s))N[s]=Math.max(...[0,1,2,3].map(a=>q(s,a)));V=N}return{V,pi:Array.from({length:NS},(_,s)=>{const x=[0,1,2,3].map(a=>q(s,a)),m=Math.max(...x);return x.findIndex(v=>v>m-1e-9)})}}
// psi[s][a] = expected discounted sum of phi when the first move is a and pi follows
export function features(pi){const Z=Array.from({length:NS},()=>[0,1,2,3].map(()=>[0,0,0]));for(let k=0;k<200;k++)for(let s=0;s<NS;s++){if(ends(s))continue;for(let a=0;a<4;a++){const n=go(s,a),f=phi(n),t=ends(n)?[0,0,0]:Z[n][pi[n]];Z[s][a]=f.map((v,i)=>v+G*t[i])}}return Z}
export const values=(pi,w)=>{const Z=features(pi);return Z.map((z,s)=>ends(s)?0:dot(z[pi[s]],w))};
// generalized policy improvement: at each tile, the move with the highest psi.w over all known policies. who = the policy that won
export function gpi(PSI,w){return Array.from({length:NS},(_,s)=>{let m=-1e9,a=0,who=0;PSI.forEach((Z,k)=>{for(let b=0;b<4;b++){const v=dot(Z[s][b],w);if(v>m+1e-9){m=v;a=b;who=k}}});return{a,who,q:m}})}
export const mean=V=>{let s=0,n=0;V.forEach((v,i)=>{if(!ends(i)){s+=v;n++}});return s/n};
