// Clip 4: 100 old runs, reused for a new policy. One step's action is a number with noise 1, and the new policy's mean
// is shifted by d (in units of that noise). Ratio for one step: pi_new(a)/pi_old(a) = exp(d e - d^2/2), with a = old mean + e.
export const RUNS=100;
export const logRatios=(d,T,u)=>Array.from({length:T},()=>d*u.normal()-d*d/2);
// Weight that the run's step t gets: all = product over the whole run, upto = product up to t, one = this step only.
export function weights(L,mode){let c=0;const cum=L.map(l=>c+=l);return L.map((l,t)=>Math.exp(mode==='all'?c:mode==='upto'?cum[t]:l))}
// Share of the total weight each run holds, and how many equally weighted runs that is worth, averaged over steps.
export function batch(d,T,mode,u,n=RUNS){const W=Array.from({length:n},()=>weights(logRatios(d,T,u),mode)),share=new Array(n).fill(0);let ess=0;
  for(let t=0;t<T;t++){let s=0,q=0;for(const w of W){s+=w[t];q+=w[t]*w[t]}ess+=s*s/q/T;W.forEach((w,i)=>share[i]+=w[t]/s/T)}return{share,ess,W}}
// Average of that number over k batches, for products of 1, 2, ... T ratios.
export function curve(d,u,T=40,k=48,n=RUNS){const E=new Array(T).fill(0);for(let b=0;b<k;b++){const c=new Float64Array(n);for(let t=0;t<T;t++){let s=0,q=0;for(let i=0;i<n;i++){c[i]+=d*u.normal()-d*d/2;const w=Math.exp(c[i]);s+=w;q+=w*w}E[t]+=s*s/q/k}}return E}
export const useful=(E,T,mode)=>mode==='all'?E[T-1]:mode==='one'?E[0]:E.slice(0,T).reduce((a,b)=>a+b)/T;
// For huge batches: E[w^2] = exp(T d^2), so the useful fraction is exp(-T d^2).
export const fraction=(d,T)=>Math.exp(-T*d*d);
