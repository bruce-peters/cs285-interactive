// A robot cell as a Markov chain over (state, action) pairs. States: ok, jammed. Actions: fast, careful.
export const PAIRS=['ok, fast','ok, careful','jam, push on','jam, clear it'],R=[2,1,0,0];
// chance that the next state is ok, for each pair
export const OKP={real:[.7,.95,.2,.8],flip:[0,0,1,1]};
// T[i][j] = p(next pair i | pair j) = p(s'|s,a) pi(a'|s'). f: chance of "fast" when ok, g: chance of "push on" when jammed
export function matrix(world,f,g){const pi=[f,1-f,g,1-g];return[0,1,2,3].map(i=>[0,1,2,3].map(j=>(i<2?OKP[world][j]:1-OKP[world][j])*pi[i]))}
export const start=(s,f,g)=>s==='ok'?[f,1-f,0,0]:[0,0,g,1-g];
export const mul=(T,m)=>T.map(r=>r.reduce((x,v,j)=>x+v*m[j],0));
export function series(T,m,n){const o=[m];for(let t=1;t<n;t++)o.push(m=mul(T,m));return o}
export const dot=(m,r=R)=>m.reduce((x,v,i)=>x+v*r[i],0);
// the stationary distribution: average the chain over a long time. That works even when it keeps flipping.
export function stationary(T){let m=[.25,.25,.25,.25];const s=[0,0,0,0];const n=4000;for(let t=0;t<n;t++){m=mul(T,m);if(t>=n/2)m.forEach((v,i)=>s[i]+=v/(n/2))}return s}
