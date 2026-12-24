// Lecture 19 clip 2. A 7-row world over 9 time steps, small enough to do every sum exactly.
// State s = 0..6 (sideways position), action a in {-1,0,1}, s' = s + a (moves always work). Uniform action prior.
// p(O_t|s,a) = exp(r): r = -w*.2*|a| before the end (staying is free, moving costs), and r = -w*1.2*(s-g)^2 at t = T.
export const T=9,S=7,ACT=[-1,0,1],START=3;
export const r=(t,s,a,g,w)=>t===T?-w*1.2*(s-g)**2:-w*.2*Math.abs(a)||0;
const ok=s=>s>=0&&s<S;
// beta[t][s][k] and beta[t][s], for t = 1..T (index 0 is unused). At t = T the action changes nothing.
export function backward(g,w){const B=[],V=[];for(let t=T;t>=1;t--){B[t]=[];V[t]=[];for(let s=0;s<S;s++){B[t][s]=ACT.map(a=>t===T?Math.exp(r(t,s,a,g,w)):ok(s+a)?Math.exp(r(t,s,a,g,w))*V[t+1][s+a]:0);V[t][s]=B[t][s].reduce((x,y)=>x+y)/ACT.length}}return{B,V}}
export const policy=({B,V})=>B.map((x,t)=>x&&x.map((q,s)=>q.map(v=>v/ACT.length/(V[t][s]||1))));
// alpha[t][s] = p(s_t = s | O_1..O_{t-1})
export function forward(g,w){const al=[null,Array.from({length:S},(_,s)=>+(s===START))];for(let t=2;t<=T;t++){const f=Array(S).fill(0);for(let s=0;s<S;s++)for(const a of ACT)if(ok(s+a))f[s+a]+=al[t-1][s]*Math.exp(r(t-1,s,a,g,w))/ACT.length;const z=f.reduce((x,y)=>x+y);al[t]=f.map(v=>v/z)}return al}
export function marginal(al,V){return al.map((x,t)=>{if(!x)return x;const m=x.map((v,s)=>v*V[t][s]),z=m.reduce((a,b)=>a+b);return m.map(v=>v/z)})}
// Check by brute force: walk through every one of the 3^(T-1) action sequences and weight it by exp(sum of rewards).
export function brute(g,w){const m=Array.from({length:T+1},()=>Array(S).fill(0)),path=[0,START];let Z=0;const go=(t,s,p)=>{if(t===T){p*=Math.exp(r(T,s,0,g,w));Z+=p;for(let i=1;i<=T;i++)m[i][path[i]]+=p;return}for(const a of ACT)if(ok(s+a)){path[t+1]=s+a;go(t+1,s+a,p*Math.exp(r(t,s,a,g,w))/3)}};go(1,START,1);return{m:m.map(x=>x.map(v=>v/Z)),Z}}
