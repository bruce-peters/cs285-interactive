// Skew-Fit on a table top. State = where the gripper ends. The model of goals is a smoothed histogram, fitted to all states reached so far,
// each with weight w = p(state)^alpha, where p is the plain (unweighted) fit to the same states. Goals are drawn from the model, and the arm ends up near the goal it was given.
export const NX=24,NZ=16,D=.15,X0=-1.8,Z0=-1.2,N=NX*NZ,UNI=Math.log2(N);
const clampx=x=>Math.max(X0,Math.min(X0+NX*D-1e-6,x)),clampz=z=>Math.max(Z0,Math.min(Z0+NZ*D-1e-6,z));
export const cell=(x,z)=>Math.floor((clampz(z)-Z0)/D)*NX+Math.floor((clampx(x)-X0)/D),mid=i=>[X0+(i%NX+.5)*D,Z0+((i/NX|0)+.5)*D];
export const H=p=>{let h=0;for(const v of p)if(v>1e-15)h-=v*Math.log2(v);return h};
// 1-D kernel that keeps all mass on the table
const kern=(n,sd)=>Array.from({length:n},(_,i)=>{const r=Array.from({length:n},(_,j)=>Math.exp(-((i-j)**2)/(2*sd*sd))),s=r.reduce((a,b)=>a+b);return r.map(v=>v/s)});
const spread=(p,Kx,Kz)=>{const t=new Float64Array(N),q=new Float64Array(N);for(let k=0;k<N;k++)if(p[k])for(let j=0;j<NX;j++)t[(k/NX|0)*NX+j]+=p[k]*Kx[k%NX][j];for(let k=0;k<N;k++)if(t[k]>1e-14)for(let j=0;j<NZ;j++)q[j*NX+k%NX]+=t[k]*Kz[k/NX|0][j];return q};
const BX=kern(NX,.7),BZ=kern(NZ,.7);
// H(G|S) in bits: how unsure you still are about the goal after seeing where the arm ended
export function leftover(p,miss){const sd=Math.max(.05,miss/D),Kx=kern(NX,sd),Kz=kern(NZ,sd),s=spread(p,Kx,Kz);let h=0;const hk=K=>K.map(r=>H(r)),hx=hk(Kx),hz=hk(Kz);
  // H(G|S) = H(G) + H(S|G) - H(S), and H(S|G) is a sum over the two axes
  for(let k=0;k<N;k++)h+=p[k]*(hx[k%NX]+hz[k/NX|0]);return Math.max(0,H(p)+h-H(s))}
export function skewfit(u,n0=60){const start=[X0+.35,Z0+NZ*D-.35],buf=[];for(let i=0;i<n0;i++)buf.push(cell(start[0]+.13*u.normal(),start[1]+.13*u.normal()));
  const A={buf,k:0,p:null,w:null,goals:[],ends:[],start,cum:null,
    fit(alpha){const c=new Float64Array(N);let W=0;A.plain=A.raw();A.w=buf.map(s=>{const w=Math.pow(A.plain[s],alpha);W+=w;return w});buf.forEach((s,i)=>c[s]+=A.w[i]/W);A.p=spread(c,BX,BZ);A.cum=null;return A.p},
    raw(){const c=new Float64Array(N);buf.forEach(s=>c[s]+=1/buf.length);return spread(c,BX,BZ)}, // plain fit, no weights
    draw(){if(!A.cum){A.cum=[];let s=0;for(const v of A.p)A.cum.push(s+=v)}const r=u()*A.cum.at(-1);let a=0,b=N-1;while(a<b){const m=a+b>>1;A.cum[m]<r?a=m+1:b=m}const[x,z]=mid(a);return[x+(u()-.5)*D,z+(u()-.5)*D]},
    round(alpha,miss,n=60){if(!A.p)A.fit(alpha);A.goals=[];A.ends=[];for(let i=0;i<n;i++){const g=A.draw(),s=[clampx(g[0]+miss*u.normal()),clampz(g[1]+miss*u.normal())];A.goals.push(g);A.ends.push(s);buf.push(cell(...s))}A.k++;A.fit(alpha)}};
  A.fit(0);return A}
