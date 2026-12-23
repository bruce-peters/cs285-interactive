// LQR and iterative LQR as on the Lecture 10 slides. z = [x;u] stacks state and action.
// Matrices are arrays of rows. One step of the problem is {F, f, C, c}: x' = F z + f, cost = 1/2 z'Cz + z'c.
export const mul=(A,B)=>A.map(r=>B[0].map((_,j)=>r.reduce((s,a,k)=>s+a*B[k][j],0)));
export const tr=A=>A[0].map((_,j)=>A.map(r=>r[j]));
export const add=(...M)=>M[0].map((r,i)=>r.map((_,j)=>M.reduce((s,A)=>s+A[i][j],0)));
export const mv=(A,x)=>A.map(r=>r.reduce((s,a,k)=>s+a*x[k],0));
export const vadd=(...V)=>V[0].map((_,i)=>V.reduce((s,v)=>s+v[i],0));
export const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
export const zeros=(n,m)=>Array.from({length:n},()=>Array(m).fill(0));
export function inv(A){const n=A.length,M=A.map((r,i)=>[...r,...r.map((_,j)=>+(i===j))]);
  for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(M[r][i])>Math.abs(M[p][i]))p=r;[M[i],M[p]]=[M[p],M[i]];const d=M[i][i];M[i]=M[i].map(v=>v/d);for(let r=0;r<n;r++)if(r!==i){const g=M[r][i];if(g)M[r]=M[r].map((v,j)=>v-g*M[i][j])}}
  return M.map(r=>r.slice(n))}

// Backward pass. S has one entry per step t = 1..T (index 0..T-1). Nothing comes after step T, so V starts at 0.
// n = size of x. Returns K,k,V,v,Q,q per step.
export function backward(S,n,reg=0){const T=S.length,N=S[0].C.length,O=Array(T);let V=zeros(n,n),v=Array(n).fill(0);
  for(let t=T-1;t>=0;t--){const{F,f,C,c}=S[t],Ft=tr(F),FtV=mul(Ft,V),Q=add(C,mul(FtV,F)),q=vadd(c,mv(FtV,f),mv(Ft,v));
    const Qxx=Q.slice(0,n).map(r=>r.slice(0,n)),Qxu=Q.slice(0,n).map(r=>r.slice(n)),Qux=Q.slice(n).map(r=>r.slice(0,n)),Quu=Q.slice(n).map((r,i)=>r.slice(n).map((v,j)=>v+(i===j?reg:0))),qx=q.slice(0,n),qu=q.slice(n);
    const I=inv(Quu),K=mul(I,Qux).map(r=>r.map(v=>-v)),k=mv(I,qu).map(v=>-v),Kt=tr(K);
    V=add(Qxx,mul(Qxu,K),mul(Kt,Qux),mul(mul(Kt,Quu),K));v=vadd(qx,mv(Qxu,k),mv(Kt,qu),mv(mul(Kt,Quu),k));
    O[t]={K,k,V,v,Q,q}}
  return O}

// Iterative LQR. P = {n, m, f(x,u), F(x,u), cost(x,u,t), grad(x,u,t) -> {c, C}}, T actions. Final cost lives in step T (action T still costs effort).
export function rollout(P,x1,U){const X=[x1];for(let t=0;t<U.length-1;t++)X.push(P.f(X[t],U[t]));return X}
export const total=(P,X,U)=>X.reduce((s,x,t)=>s+P.cost(x,U[t],t),0);
export function approx(P,X,U){return X.map((x,t)=>({F:P.F(x,U[t]),f:Array(P.n).fill(0),...P.grad(x,U[t],t)}))}
// Forward pass with the real dynamics: u = u^ + a k + K (x - x^)
export function forward(P,X,U,B,a=1){const x=[X[0]],u=[];for(let t=0;t<U.length;t++){const d=x[t].map((v,i)=>v-X[t][i]);u.push(vadd(U[t],B[t].k.map(v=>a*v),mv(B[t].K,d)));if(t<U.length-1)x.push(P.f(x[t],u[t]))}return{X:x,U:u,J:total(P,x,u)}}
// Cost change the quadratic model promises for a step of size a: sum of a*qu'k + a^2/2 k'Quu k.
export const promised=(B,n,a)=>B.reduce((s,{k,Q,q})=>{const Quu=Q.slice(n).map(r=>r.slice(n));return s+a*dot(q.slice(n),k)+a*a/2*dot(k,mv(Quu,k))},0);
// One iteration. search=false always takes the full step.
export function ilqrStep(P,X,U,{search=true,reg=0,tries=12}={}){const J=total(P,X,U),B=backward(approx(P,X,U),P.n,reg);let a=1,r=forward(P,X,U,B,a);
  if(search){let i=0;while(!(r.J<J)&&i++<tries){a/=2;r=forward(P,X,U,B,a)}if(!(r.J<J))r={X,U,J},a=0}
  return{...r,a,B,J0:J}}
