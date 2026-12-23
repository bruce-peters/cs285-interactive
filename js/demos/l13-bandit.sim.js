// Bernoulli bandits: every grasp works with a fixed hidden chance. Beta(1,1) prior on each chance.
export const draw=(p,u)=>u()<p?1:0;
export const start=K=>({win:new Uint32Array(K),n:new Uint32Array(K),t:0});
export const feed=(b,a,r)=>{b.win[a]+=r;b.n[a]++;b.t++};
// Gamma(k) for whole k by summing exponentials when small, Marsaglia-Tsang when large
const gamma=(k,u)=>{if(k<6){let p=1;for(let i=0;i<k;i++)p*=1-u();return-Math.log(p)}const d=k-1/3,c=1/Math.sqrt(9*d);for(;;){const x=u.normal(),v=(1+c*x)**3;if(v>0&&Math.log(1-u())<.5*x*x+d-d*v+d*Math.log(v))return d*v}};
export const beta=(a,b,u)=>{const x=gamma(a,u);return x/(x+gamma(b,u))};
const LG=[0,0];const lgam=n=>{while(LG.length<=n)LG.push(LG.at(-1)+Math.log(LG.length-1));return LG[n]}; // log Gamma(n) for whole n
export const logpdf=(x,a,b)=>lgam(a+b)-lgam(a)-lgam(b)+(a-1)*Math.log(x)+(b-1)*Math.log(1-x);
const H=[0];const harm=n=>{while(H.length<=n)H.push(H.at(-1)+1/H.length);return H[n]}; // digamma(n)=H(n-1)-euler
const ent=p=>-(p*Math.log(p)+(1-p)*Math.log(1-p));
// Expected drop in entropy about theta after one more try, for a Beta(a,b) belief: H(E[theta]) - E[H(theta)]
export const gain=(a,b)=>{const m=a/(a+b);return ent(m)-(harm(a+b)-m*harm(a)-(1-m)*harm(b))};
const G=80,X=Array.from({length:G},(_,i)=>(i+.5)/G),seen=new Map();
const cdf=(a,q)=>{const id=a*65536+q;let c=seen.get(id);if(!c){let t=0;c=X.map(x=>t+=Math.exp(logpdf(x,a,q))/G);if(seen.size>20000)seen.clear();seen.set(id,c)}return c};
// E[max theta] from the product of the CDFs, on a grid
export function emax(b){let prev=0,s=0;const c=Array.from(b.n,(n,k)=>cdf(1+b.win[k],1+n-b.win[k]));
  for(let i=0;i<G;i++){let p=1;for(const q of c)p*=Math.min(1,q[i]/q[G-1]);s+=(p-prev)*X[i];prev=p}return s}
// The number each rule gives to each grasp. The rule takes the highest.
export function scores(rule,b,knob,u){const K=b.n.length,t=Math.max(1,b.t),out=new Array(K);
  if(rule==='info'){const m=emax(b);for(let k=0;k<K;k++){const a=1+b.win[k],q=1+b.n[k]-b.win[k],d=Math.max(1e-4,m-a/(a+q));out[k]=gain(a,q)/(d*d)}return out}
  for(let k=0;k<K;k++){const mu=b.n[k]?b.win[k]/b.n[k]:0;out[k]=rule==='ts'?beta(1+b.win[k],1+b.n[k]-b.win[k],u):rule==='ucb'?b.n[k]?mu+knob*Math.sqrt(2*Math.log(t)/b.n[k]):1e6:b.n[k]?mu:1e6}return out}
const top=(s,u)=>{let m=-1e9,c=0,b=0;for(let k=0;k<s.length;k++)if(s[k]>m+1e-12){m=s[k];c=1;b=k}else if(s[k]>=m-1e-12&&u()<1/++c)b=k;return b};
// rules: greedy, eps, ucb, ts, info. knob: epsilon for eps, C for ucb.
export function pick(rule,b,knob,u){const s=scores(rule,b,knob,u);let a=top(s,u),dice=false;if(rule==='eps'&&b.n[a]&&u()<knob){a=Math.floor(u()*s.length);dice=true}return{a,s,dice}}
// Adds the regret curve of one whole run (gap to the best grasp, summed) to `sum`
export function run(rule,knob,P,T,u,sum){const b=start(P.length),best=Math.max(...P);let g=0;for(let t=1;t<=T;t++){const{a}=pick(rule,b,knob,u);feed(b,a,draw(P[a],u));g+=best-P[a];sum[t]+=g}return g}
export function curve(rule,knob,P,T,runs,u){const s=new Float64Array(T+1);for(let i=0;i<runs;i++)run(rule,knob,P,T,u,s);return s.map(v=>v/runs)}
// Try each grasp m times, then stay with the best average. Average regret after T tries.
export function commit(m,P,T,runs,u){const best=Math.max(...P),K=P.length;let sum=0,wrong=0;for(let i=0;i<runs;i++){const w=P.map(p=>{let c=0;for(let j=0;j<m;j++)c+=draw(p,u);return c}),a=top(w,u);const ex=Math.min(m*K,T);for(let k=0;k<K;k++)sum+=Math.min(m,Math.max(0,T-k*m))*(best-P[k]);sum+=(T-ex)*(best-P[a]);wrong+=P[a]<best}return{regret:sum/runs,wrong:wrong/runs}}
