// Carrying a cup across the table, one column per move. State = (column, row); a move keeps the row or changes it by one.
// Because there are finitely many paths, everything about p(path) = exp(reward of path)/Z can be computed exactly by dynamic programming.
export const lse=v=>{let m=-Infinity;for(const x of v)if(x>m)m=x;if(m===-Infinity)return m;let z=0;for(const x of v)z+=Math.exp(x-m);return m+Math.log(z)};
export const world=(nx,nz)=>({nx,nz,n:nx*nz,at:(x,z)=>x*nz+z,go:(z,a)=>{const q=z+a-1;return q<0||q>=nz?-1:q}}); // a: 0 back, 1 straight, 2 front
// r(x,z): reward for being in a cell, m[a]: reward of the move. Returns log Z from every cell and pi(a | cell).
export function soft(w,r,m=[0,0,0]){const V=new Float64Array(w.n),P=new Float64Array(w.n*3);for(let z=0;z<w.nz;z++)V[w.at(w.nx-1,z)]=r[w.at(w.nx-1,z)];
  for(let x=w.nx-2;x>=0;x--)for(let z=0;z<w.nz;z++){const q=[0,1,2].map(a=>{const n=w.go(z,a);return n<0?-Infinity:m[a]+V[w.at(x+1,n)]}),l=lse(q),s=w.at(x,z);V[s]=r[s]+l;for(let a=0;a<3;a++)P[s*3+a]=Math.exp(q[a]-l)}return{V,P}}
export const uniform=w=>soft(w,new Float64Array(w.n)).P; // every path equally likely
// chance of each cell and expected number of each move
export function visits(w,P,z0){const mu=new Float64Array(w.n),mv=[0,0,0];mu[w.at(0,z0)]=1;for(let x=0;x<w.nx-1;x++)for(let z=0;z<w.nz;z++){const s=w.at(x,z);if(mu[s])for(let a=0;a<3;a++){const p=mu[s]*P[s*3+a];if(p){mu[w.at(x+1,w.go(z,a))]+=p;mv[a]+=p}}}return{mu,mv}}
export function sample(w,P,z0,u){let z=z0,lp=0;const Z=[z];for(let x=0;x<w.nx-1;x++){const s=w.at(x,z)*3;let a=0,r=u();while(a<2&&(r-=P[s+a])>=0)a++;lp+=Math.log(P[s+a]);z=w.go(z,a);Z.push(z)}return{Z,lp}}
export const score=(w,Z,r,m=[0,0,0])=>Z.reduce((t,z,x)=>t+r[w.at(x,z)]+(x?m[z-Z[x-1]+1]:0),0);
export const dot=(a,b)=>{let t=0;for(let i=0;i<a.length;i++)t+=a[i]*b[i];return t};
// a policy between two others: c = 0 gives A, c = 1 gives B (mix of the log probabilities)
export function between(w,A,B,c){const P=new Float64Array(A.length);for(let s=0;s<w.n;s++){const q=[0,1,2].map(a=>A[s*3+a]>0&&B[s*3+a]>0?(1-c)*Math.log(A[s*3+a])+c*Math.log(B[s*3+a]):-Infinity),l=lse(q);if(l>-Infinity)for(let a=0;a<3;a++)P[s*3+a]=Math.exp(q[a]-l)}return P}
