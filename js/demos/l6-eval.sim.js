// A part slides along a rail: positions 0 to 12. Each step it moves right with chance UP, else left. Leaving at the right end pays 10, at the left end 0.
export const N=13,UP=.52,PAY=10;
export const truth=(()=>{const V=new Float64Array(N);for(let k=0;k<20000;k++)for(let s=0;s<N;s++)V[s]=UP*(s===N-1?PAY:V[s+1])+(1-UP)*(s?V[s-1]:0);return V})();
// One run: visited positions and the reward at the end.
export function run(u){let s=Math.floor(u()*N);const S=[];for(;;){S.push(s);if(u()<UP){if(++s===N)return{S,R:PAY}}else if(--s<0)return{S,R:0}}}
export const batch=(n,u)=>Array.from({length:n},()=>run(u));
// Monte Carlo targets: every visited position gets the total reward that followed it.
export const mcTargets=B=>B.flatMap(({S,R})=>S.map(s=>[s,R]));
// Bootstrapped targets: one real reward plus the current guess for the next position.
export const tdTargets=(B,V)=>B.flatMap(({S,R})=>S.map((s,i)=>[s,i+1<S.length?0+V[S[i+1]]:R]));
// Least squares fit of one number per position is the average of its targets.
export function fit(T,old){const a=new Float64Array(N),c=new Uint32Array(N);for(const[s,y]of T){a[s]+=y;c[s]++}return Array.from(a,(x,s)=>c[s]?x/c[s]:old?.[s]??0)}
export const mc=B=>fit(mcTargets(B));
export function td(B,K){let V=new Array(N).fill(0);const c=B.reduce((k,b)=>k+b.S.length,0);if(K>60||c>4000){ // same result from counts, faster
    const R=new Float64Array(N),C=Array.from({length:N},()=>[0,0]),n=new Uint32Array(N);for(const{S,R:r}of B)S.forEach((s,i)=>{n[s]++;if(i+1<S.length)C[s][S[i+1]>s?1:0]++;else R[s]+=r});
    for(let k=0;k<K;k++)V=V.map((v,s)=>n[s]?(R[s]+C[s][1]*(V[s+1]??0)+C[s][0]*(V[s-1]??0))/n[s]:v);return V}
  for(let k=0;k<K;k++)V=fit(tdTargets(B,V),V);return V}
export const rms=V=>Math.sqrt(V.reduce((s,v,i)=>s+(v-truth[i])**2,0)/N);
export function spread(T,V){let e=0;for(const[s,y]of T)e+=(y-V[s])**2;return Math.sqrt(e/T.length)}
