// Lecture 21 clip 2. Answers to one question, described by two numbers: u = length, v = how sure they sound (both 0 to 1).
// People compare two answers. A reward model is fitted to the comparisons (Bradley-Terry), then the policy is pushed towards it.
export const NX=25,NZ=25,U=i=>i/(NX-1),CELLS=NX*NZ;
export const at=k=>[U(k%NX),U(Math.floor(k/NX))];
// what people really like: medium length, fairly sure. Longer and surer than that gets worse.
export const truth=(u,v)=>3.2*Math.exp(-(((u-.52)/.24)**2+((v-.5)/.26)**2)/2)-1.2*Math.max(0,u-.6)-1.2*Math.max(0,v-.62);
// the supervised model before RL: short, careful answers
export const base=(()=>{const p=Float64Array.from({length:CELLS},(_,k)=>{const[u,v]=at(k);return Math.exp(-(((u-.27)/.11)**2+((v-.27)/.11)**2)/2)});const s=p.reduce((a,b)=>a+b);return p.map(x=>x/s)})();
const phi=(u,v)=>{const a=2*u-1,b=2*v-1;return[a,b,a*a,a*b,b*b]};
export const PHI=Array.from({length:CELLS},(_,k)=>phi(...at(k)));
export const sample=(p,u)=>{let r=u();for(let k=0;k<p.length;k++){r-=p[k];if(r<=0)return k}return p.length-1};
export const sig=x=>1/(1+Math.exp(-x));
// n comparisons between two answers of policy p. The person prefers i over j with chance exp(r_i)/(exp(r_i)+exp(r_j)).
// The second answer comes from policy q if you give one.
export function ask(p,n,u,q=p){const out=[];for(let i=0;i<n;i++){const a=sample(p,u),b=sample(q,u);out.push(u()<sig(truth(...at(a))-truth(...at(b)))?[a,b]:[b,a])}return out}
// fit r_psi = w . phi by maximum likelihood with a little ridge (Newton steps). Returns w.
export function fit(D,ridge=.05){const n=5,w=new Float64Array(n);for(let it=0;it<12;it++){const g=Array(n).fill(0),A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?ridge:0));for(let i=0;i<n;i++)g[i]=-ridge*w[i];
    for(const[a,b]of D){const d=PHI[a].map((v,i)=>v-PHI[b][i]),p=sig(d.reduce((s,v,i)=>s+v*w[i],0));for(let i=0;i<n;i++){g[i]+=(1-p)*d[i];for(let j=0;j<n;j++)A[i][j]+=p*(1-p)*d[i]*d[j]}}
    const M=A.map((r,i)=>[...r,g[i]]);for(let i=0;i<n;i++){let q=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[q][i]))q=j;[M[i],M[q]]=[M[q],M[i]];for(let j=0;j<n;j++)if(j!==i){const f=M[j][i]/M[i][i];for(let k=i;k<=n;k++)M[j][k]-=f*M[i][k]}}
    let m=0;for(let i=0;i<n;i++){const s=M[i][n]/M[i][i];w[i]+=s;m=Math.max(m,Math.abs(s))}if(m<1e-8)break}return w}
// reward on the grid, shifted so that the supervised model scores 0 on average (only differences matter)
export function reward(w){const r=Float64Array.from({length:CELLS},(_,k)=>PHI[k].reduce((s,v,i)=>s+v*w[i],0));const m=r.reduce((s,v,k)=>s+v*base[k],0);return r.map(v=>v-m)}
export const TRUE=(()=>{const r=Float64Array.from({length:CELLS},(_,k)=>truth(...at(k)));const m=r.reduce((s,v,k)=>s+v*base[k],0);return r.map(v=>v-m)})();
// The policy that maximises E[r] - beta KL(pi || base), exactly: pi = base * exp(r / beta) / Z
export function optimise(r,beta){let m=-1e9;const l=r.map((v,k)=>{const x=v/beta+Math.log(base[k]);m=Math.max(m,x);return x});let Z=0;const p=l.map(x=>{const e=Math.exp(x-m);Z+=e;return e}).map(e=>e/Z);let kl=0,R=0,G=0;for(let k=0;k<CELLS;k++){if(p[k]>1e-300)kl+=p[k]*Math.log(p[k]/base[k]);R+=p[k]*r[k];G+=p[k]*TRUE[k]}return{p,kl,learned:R,true:G}}
