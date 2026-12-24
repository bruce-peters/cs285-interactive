// Push a puck across a table that is not quite level. Data teaches a model, search picks the push.
export const P0=[0,-.95],VMAX=1;
// the real table: where a push v=(sideways, forward), each -1..1 and 0..1, ends up. The robot never sees this formula.
export const land=(v)=>{const[x,z]=v,k=1.9*x+.5*z*z-.35*x*z,f=1.05*z+1.0*z*z-.45*x*x*z;return[P0[0]+k,P0[1]+.15+f]};
export const cand=u=>[u()*2-1,u()];
const F=([x,z])=>[1,x,z,x*x,x*z,z*z];
// solve A w = b by elimination, with a little ridge so that a few pushes are enough to run it
function solve(A,B){const n=A.length;for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;[A[i],A[p]]=[A[p],A[i]];[B[i],B[p]]=[B[p],B[i]];for(let r=0;r<n;r++)if(r!==i){const f=A[r][i]/A[i][i];for(let c=i;c<n;c++)A[r][c]-=f*A[i][c];for(let c=0;c<2;c++)B[r][c]-=f*B[i][c]}}return B.map((b,i)=>b.map(v=>v/A[i][i]))}
export const NOISE=.05;
export const collect=(n,u)=>Array.from({length:n},()=>{const v=cand(u),q=land(v);return{v,q:[q[0]+NOISE*u.normal(),q[1]+NOISE*u.normal()]}});
export function fit(D){const n=6,A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1e-2:0)),B=Array.from({length:n},()=>[0,0]);for(const{v,q}of D){const f=F(v);for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=f[i]*f[j];B[i][0]+=f[i]*q[0];B[i][1]+=f[i]*q[1]}}const W=solve(A,B);return v=>{const f=F(v);let x=0,z=0;for(let i=0;i<n;i++){x+=f[i]*W[i][0];z+=f[i]*W[i][1]}return[x,z]}}
export const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
// search: imagine m pushes, keep the one the model likes best
export function search(model,goal,m,u){let b=null,d=1e9;const all=[];for(let i=0;i<m;i++){const v=cand(u),q=model(v),e=dist(q,goal);if(all.length<150)all.push(q);if(e<d){d=e;b=v}}return{v:b,all,hope:d}}
// no search: repeat the recorded push that landed closest
export const copy=(D,goal)=>D.reduce((b,e)=>dist(e.q,goal)<dist(b.q,goal)?e:b).v;
export const GOALS=[[-1.2,.5],[-.7,1],[-.4,.1],[.1,.7],[.6,1],[.9,.2],[1.3,.8],[.3,-.2]];
// average miss over goals and repeats
export function miss(n,m,u,reps=6){let s=0,c=0;for(let r=0;r<reps;r++){const D=collect(n,u),f=fit(D);for(const g of GOALS){s+=dist(land(m?search(f,g,m,u).v:copy(D,g)),g);c++}}return s/c}
