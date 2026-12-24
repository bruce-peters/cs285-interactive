// Lecture 17: a 6 x 6 tray. Four moves, and one move in SLIP goes in a random direction instead. Reaching the box pays 1, and then the next part
// appears on a random cell. We know everything here, so we can compare estimates with the exact answer.
export const M=6,S=M*M,A=4,SLIP=.3,BOX=4*M+4,MOVE=[[1,0],[0,-1],[-1,0],[0,1]],RMAX=1;
export const reward=s=>s===BOX?1:0;
export const go=(s,a)=>{const i=s%M+MOVE[a][0],j=Math.floor(s/M)+MOVE[a][1];return i<0||j<0||i>=M||j>=M?s:j*M+i};
export const P=Array.from({length:S},(_,s)=>Array.from({length:A},(_,a)=>{const p=new Float64Array(S);if(s===BOX)for(let n=0;n<S;n++)p[n]=1/S;else{p[go(s,a)]+=1-SLIP;for(let b=0;b<A;b++)p[go(s,b)]+=SLIP/A}return p}));
// P-hat: visit every (s,a) N times and count where you land
export const model=(u,N)=>P.map(row=>row.map(p=>{const q=new Float64Array(S);for(let k=0;k<N;k++){let x=u(),n=0;while(n<S-1&&(x-=p[n])>0)n++;q[n]+=1/N}return q}));
export const dot=(p,V)=>{let t=0;for(let i=0;i<p.length;i++)t+=p[i]*V[i];return t};
// the policy we judge: go right until the column of the box, then up or down
export const PI=Array.from({length:S},(_,s)=>{const i=s%M,j=Math.floor(s/M),x=BOX%M,z=Math.floor(BOX/M);return i<x?0:i>x?2:j<z?3:1});
export function solve(B,b){const n=b.length,W=B.map((r,i)=>Float64Array.from([...r,b[i]]));for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(W[j][i])>Math.abs(W[k][i]))k=j;[W[i],W[k]]=[W[k],W[i]];for(let j=i+1;j<n;j++){const f=W[j][i]/W[i][i];if(f)for(let c=i;c<=n;c++)W[j][c]-=f*W[i][c]}}
  const x=new Float64Array(n);for(let i=n-1;i>=0;i--){let t=W[i][n];for(let c=i+1;c<n;c++)t-=W[i][c]*x[c];x[i]=t/W[i][i]}return x}
export const evaluate=(T,g)=>solve(T.map((row,s)=>Array.from(row[PI[s]],(p,n)=>(s===n)-g*p)),T.map((_,s)=>reward(s)));
export const qOf=(T,V,g)=>T.map((row,s)=>row.map(p=>reward(s)+g*dot(p,V)));
export const l1=(p,q)=>p.reduce((t,x,i)=>t+Math.abs(x-q[i]),0);
export const most=T=>{let m=0;for(const r of T)for(const v of r)m=Math.max(m,Math.abs(v));return m};
// everything about one learned model: errors after one step, errors of the values, and three bounds on the largest one
export function compare(T,g,V=evaluate(P,g)){const Vh=evaluate(T,g),Q=qOf(P,V,g),Qh=qOf(T,Vh,g),one=P.map((r,s)=>r.map((p,a)=>dot(p,V)-dot(T[s][a],V))),err=Q.map((r,s)=>r.map((v,a)=>v-Qh[s][a])),L=P.map((r,s)=>r.map((p,a)=>l1(p,T[s][a])));
  return{V,Vh,Q,Qh,one,err,worst:most(err),step:most(one),L1:most(L),b1:g/(1-g)*most(one),b2:g/(1-g)**2*RMAX*most(L)}}
// before you have any data: with chance 1 - DELTA, all S A rows are at most this far off in L1 (the inequality for discrete distributions, with a union bound)
export const DELTA=.05,before=N=>Math.min(2,Math.sqrt(S)*(1/Math.sqrt(N)+Math.sqrt(Math.log(S*A/DELTA)/N)));
export const b3=(N,g)=>g/(1-g)**2*RMAX*before(N);
// ---- fitted Q-iteration: Q is a table with one number per block of cells and action ----
export const backup=(T,Q,g)=>{const V=Q.map(r=>Math.max(...r));return T.map((row,s)=>row.map(p=>reward(s)+g*dot(p,V)))};
export const block=(s,b)=>Math.floor(Math.floor(s/M)/b)*M+Math.floor((s%M)/b);
// closest function with one value per block, in the max norm: halfway between the smallest and the largest target
export function fit(Y,b){if(b===1)return Y.map(r=>r.slice());const lo={},hi={};Y.forEach((r,s)=>r.forEach((y,a)=>{const k=block(s,b)*A+a;lo[k]=Math.min(lo[k]??1e9,y);hi[k]=Math.max(hi[k]??-1e9,y)}));return Y.map((r,s)=>r.map((_,a)=>(lo[block(s,b)*A+a]+hi[block(s,b)*A+a])/2))}
export const gap=(X,Y)=>{let m=0;X.forEach((r,s)=>r.forEach((v,a)=>m=Math.max(m,Math.abs(v-Y[s][a]))));return m};
export function star(g){let Q=P.map(r=>r.map(()=>0));for(let i=0;i<4000;i++){const N=backup(P,Q,g),d=gap(N,Q);Q=N;if(d<1e-11)break}return Q}
// T: the model that the samples stand for (P itself if there are endless samples). eps[k] is the error of one round.
export function iterate(T,b,g,K,Qs=star(g)){let Q=P.map(r=>r.map(()=>0));const R=[{Q,err:gap(Q,Qs),bound:gap(Q,Qs)}];for(let k=0;k<K;k++){const target=backup(T,Q,g),right=backup(P,Q,g),N=fit(target,b),eps=gap(N,right),samp=gap(target,right);R.push({Q:N,err:gap(N,Qs),eps,samp,approx:gap(N,target),bound:eps+g*R[k].bound});Q=N}return R}
