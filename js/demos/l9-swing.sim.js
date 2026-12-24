// Clip 1: an arm carries a hanging load. State = how hard the load swings, 0 to 5. The policy is one chance of a fast move per swing level
// (a list p). Usually all six are the same number. Everything is exact: values and visit counts come from solving linear equations.
export const S=6,G=.95,UP=.7,DOWN=.55,FAST=1,SLOW=.5,HURT=.05;
export const same=p=>Array(S).fill(p);
export const reward=(s,a)=>(a?FAST:SLOW)-HURT*s*s;
// next(s,a): list of [state, chance]. Fast moves add swing, slow moves let it die down.
export const next=(s,a)=>a?s<S-1?[[s+1,UP],[s,1-UP]]:[[s,1]]:s?[[s-1,DOWN],[s,1-DOWN]]:[[0,1]];
export function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];
  for(let j=0;j<n;j++)if(j!==i){const f=M[j][i]/M[i][i];for(let c=i;c<=n;c++)M[j][c]-=f*M[i][c]}}return M.map((r,i)=>r[n]/r[i])}
const eye=(i,j)=>+(i===j),chain=p=>Array.from({length:S},(_,s)=>{const r=Array(S).fill(0);for(const a of[0,1])for(const[k,q]of next(s,a))r[k]+=(a?p[s]:1-p[s])*q;return r});
export const values=p=>solve(chain(p).map((r,i)=>r.map((q,j)=>eye(i,j)-G*q)),p.map((q,s)=>(1-q)*reward(s,0)+q*reward(s,1)));
// d(s) = sum over t of gamma^t times the chance to be at level s at step t, starting from a still load
export const visits=p=>{const P=chain(p);return solve(P.map((_,i)=>P.map((_,j)=>eye(i,j)-G*P[j][i])),P.map((_,s)=>+(s===0)))};
export const J=p=>values(p)[0];
export function advantage(p){const V=values(p);return V.map((v,s)=>[0,1].map(a=>reward(s,a)+G*next(s,a).reduce((m,[k,q])=>m+q*V[k],0)-v))}
// The new policy's average advantage at each level, measured with the old policy's values. Then the two sums from the lecture.
export function compare(p,q){const A=advantage(p),g=A.map((r,s)=>(1-q[s])*r[0]+q[s]*r[1]),old=visits(p),now=visits(q),dot=d=>d.reduce((m,x,s)=>m+x*g[s],0);return{A,g,old,now,true:J(q)-J(p),exact:dot(now),shortcut:dot(old)}}
// One step of policy iteration: fast only where the old policy's advantage says it pays
export const pick=(p,hi=1)=>advantage(p).map(r=>r[1]>r[0]?hi:0);
