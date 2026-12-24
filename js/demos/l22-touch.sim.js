// Few-shot learning of a surface: touch a new panel k times, guess its whole height map.
// A learner is a function f_theta(D_tr, x). Here theta is what earlier panels taught: the average panel and how panels vary.
export const X=[-1.5,1.5],Z=[-.85,.85],NOISE=.008,MM=185.2;     // 1 scene unit is 18.5 cm, so touch noise is 1.5 mm
const PX=7,PZ=4,P=PX*PZ;                                        // smooth cosine features, coarse to fine
export function feat(x,z){const a=(x-X[0])/(X[1]-X[0]),b=(z-Z[0])/(Z[1]-Z[0]),f=new Float64Array(P);for(let i=0;i<PX;i++)for(let j=0;j<PZ;j++)f[i*PZ+j]=Math.cos(Math.PI*i*a)*Math.cos(Math.PI*j*b);return f}
// A panel is a height function. family 'press': two round bumps and a twist, in different amounts. That is 4 numbers per panel.
// 'wave': a corrugated sheet, which the learner never saw.
export function panel(kind,u){if(kind==='wave'){const a=.1+.05*u(),f=3.4+u(),p=u()*6.28,q=.22+.1*u();return(x,z)=>q+a*Math.sin(f*x+p)}
  const l=.05+.4*u(),r=.05+.4*u(),t=.09*(2*u()-1),c=.1+.08*u();return(x,z)=>c+l*Math.exp(-((x+.75)**2)/.22-z*z/.35)+r*Math.exp(-((x-.75)**2)/.22-z*z/.35)+t*x*z}
export const spots=(n,u)=>Array.from({length:n},()=>[X[0]+.1+u()*(X[1]-X[0]-.2),Z[0]+.1+u()*(Z[1]-Z[0]-.2)]);
// Well spread touch points (a Halton sequence), so the first few are not wasted next to each other.
const hal=(i,b)=>{let f=1,r=0;for(;i>0;i=Math.floor(i/b)){f/=b;r+=f*(i%b)}return r};
export const spread=(n,s=0)=>Array.from({length:n},(_,i)=>[X[0]+.15+hal(i+1+s,2)*(X[1]-X[0]-.3),Z[0]+.15+hal(i+1+s,3)*(Z[1]-Z[0]-.3)]);
export const touch=(f,S,u)=>S.map(([x,z])=>[x,z,f(x,z)+NOISE*u.normal()]);
// Bayesian linear regression: prior N(m, V) over the weights, k touches in, best guess of the weights out.
export function adapt({m,V},D){const n=D.length;if(!n)return Float64Array.from(m);const F=D.map(d=>feat(d[0],d[1])),VF=F.map(f=>V.map(r=>{let s=0;for(let i=0;i<P;i++)s+=r[i]*f[i];return s})),K=F.map((f,i)=>VF.map((v,j)=>{let s=i===j?NOISE*NOISE+1e-6:0;for(let q=0;q<P;q++)s+=f[q]*v[q];return s})),y=D.map((d,i)=>{let s=d[2];for(let q=0;q<P;q++)s-=F[i][q]*m[q];return s}),a=solve(K,y);
  return Float64Array.from(m,(v,q)=>v+a.reduce((s,c,i)=>s+c*VF[i][q],0))}
export const predict=(w,x,z)=>{const f=feat(x,z);let s=0;for(let i=0;i<P;i++)s+=w[i]*f[i];return s};
function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let c=0;c<n;c++){let p=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;[M[c],M[p]]=[M[p],M[c]];for(let r=c+1;r<n;r++){const k=M[r][c]/M[c][c];for(let j=c;j<=n;j++)M[r][j]-=k*M[c][j]}}const x=Array(n);for(let i=n-1;i>=0;i--){let s=M[i][n];for(let j=i+1;j<n;j++)s-=M[i][j]*x[j];x[i]=s/M[i][i]}return x}
// Before any panel: only "surfaces are smooth and somewhere near 20 cm x .185". Fine ripples are unlikely.
export function scratch(){const m=new Float64Array(P);m[0]=.25;return{m,V:Array.from({length:P},(_,a)=>{const r=new Float64Array(P),i=a/PZ|0,j=a%PZ;r[a]=.03/(1+(i*i+2*j*j))**1.2;return r})}}
// Meta-training: scan each earlier panel, fit its weights, then store the mean and the spread of the weights.
// With few panels the spread is still mostly the starting guess, which counts as 3 panels.
export const scan=(n,u,kind='press')=>{const t0=scratch();return Array.from({length:n},()=>adapt(t0,touch(panel(kind,u),spots(45,u),u)))};
export function metaTrain(W){const t0=scratch(),n=W.length;if(!n)return t0;const m=t0.m.map((_,q)=>W.reduce((s,w)=>s+w[q],0)/n),k0=3;
  return{m,V:t0.V.map((r,a)=>r.map((v,b)=>{let s=k0*v*.15;for(const w of W)s+=(w[a]-m[a])*(w[b]-m[b]);return s/(k0+n)}))}}
const GRID=[];for(let i=0;i<16;i++)for(let j=0;j<9;j++){const x=X[0]+(X[1]-X[0])*(i+.5)/16,z=Z[0]+(Z[1]-Z[0])*(j+.5)/9;GRID.push([x,z,feat(x,z)])}
// Root mean squared error over the whole panel, in mm
export function error(w,f){let s=0;for(const[x,z,q]of GRID){let e=-f(x,z);for(let i=0;i<P;i++)e+=w[i]*q[i];s+=e*e}return Math.sqrt(s/GRID.length)*MM}
// Average error on new panels after k touches
export function test(th,k,kind,u,runs=60){let s=0;for(let r=0;r<runs;r++){const f=panel(kind,u);s+=error(adapt(th,touch(f,spread(k,r*7),u)),f)}return s/runs}
