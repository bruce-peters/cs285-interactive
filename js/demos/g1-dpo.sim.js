// Guest talk 1. Direct preference optimisation on one decision: how fast to hand over a part. 15 speeds, 0.1 to 1.5 m/s.
// The policy is a softmax over the speeds. It is trained on "I liked this one better" answers only: no reward model, no RL.
export const K=15,SPEED=i=>(i+1)/10,sig=x=>1/(1+Math.exp(-x)),logsig=x=>-Math.log1p(Math.exp(-x));
export const softmax=t=>{const m=Math.max(...t),e=t.map(v=>Math.exp(v-m)),z=e.reduce((a,b)=>a+b);return e.map(v=>v/z)};
// the policy before training: slow and a bit unsure
export const REF=softmax(Array.from({length:K},(_,i)=>-(((SPEED(i)-.45)/.3)**2)/2));
// what the person likes (never shown to the algorithm): about 0.8 m/s
export const LIKE=(()=>{const r=Array.from({length:K},(_,i)=>4*Math.exp(-(((SPEED(i)-.8)/.3)**2)/2)),m=r.reduce((s,v,i)=>s+v*REF[i],0);return r.map(v=>v-m)})();
const draw=(p,u)=>{let r=u();for(let i=0;i<K;i++)if((r-=p[i])<=0)return i;return K-1};
// n comparisons of two handovers drawn from the policy before training. The person picks a over b with chance sigma(like(a) - like(b)).
export function ask(n,u){const D=[];while(D.length<n){const a=draw(REF,u),b=draw(REF,u);if(a===b)continue;D.push(u()<sig(LIKE[a]-LIKE[b])?[a,b]:[b,a])}return D}
export const table=D=>{const c=Array.from({length:K},()=>new Float64Array(K));for(const[w,l]of D)c[w][l]+=1/D.length;return c};
export const LREF=REF.map(Math.log);
// reward that the policy carries inside: beta * log( pi / pi_ref )
export const implicit=(th,beta)=>softmax(th).map((p,i)=>beta*(Math.log(Math.max(p,1e-300))-LREF[i]));
export const loss=(th,c,beta)=>{const r=implicit(th,beta);let s=0;for(let w=0;w<K;w++)for(let l=0;l<K;l++)if(c[w][l])s-=c[w][l]*logsig(r[w]-r[l]);return s};
// One gradient step on the DPO loss. For a softmax policy, grad log pi(w) - grad log pi(l) is +1 at w and -1 at l.
// weighted=false leaves out the factor sigma(r_l - r_w), the naive version the paper warns about.
export function step(th,c,beta,lr,weighted=true){const r=implicit(th,beta),g=new Float64Array(K);for(let w=0;w<K;w++)for(let l=0;l<K;l++){if(!c[w][l])continue;const k=c[w][l]*beta*(weighted?sig(r[l]-r[w]):.5);g[w]+=k;g[l]-=k}return th.map((v,i)=>v+lr*g[i])}
// What reward modelling plus KL-penalised RL would give with the true likes: pi* = pi_ref exp(r/beta) / Z
export const best=beta=>softmax(LIKE.map((r,i)=>r/beta+LREF[i]));
export const stats=p=>({like:p.reduce((s,v,i)=>s+v*LIKE[i],0),kl:p.reduce((s,v,i)=>s+(v>1e-300?v*(Math.log(v)-LREF[i]):0),0),speed:p.reduce((s,v,i)=>s+v*SPEED(i),0)});
// step size scaled so that every beta needs about the same number of steps
export const LR=beta=>6/(beta*beta),STEPS=1200;
export function train(D,beta,steps=STEPS,weighted=true){const c=table(D);let th=LREF.slice();for(let i=0;i<steps;i++)th=step(th,c,beta,LR(beta),weighted);return th}
