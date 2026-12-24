// Meta-RL with a recurrent policy. A task: the part is in one of N bins. A meta-episode: K tries on the same task.
// The network gets its last action and reward, and its hidden state is carried from try to try. Trained with an actor-critic.
export const N=4,K=6,H=20,IN=2*N+1;         // input: which bin it tried last, the same again if that paid 1, and a "first try" flag
const Pn=H*IN+H*H+H+N*H+N+H+1;               // W, U, b, policy, its bias, value, its bias
const oU=H*IN,ob=oU+H*H,oP=ob+H,oc=oP+N*H,ov=oc+N,od=ov+H;
export function net(mode,u,seedScale=.35){const p=new Float64Array(Pn);for(let i=0;i<Pn;i++)p[i]=i<ob?seedScale*u.normal()/Math.sqrt(i<oU?1:H)*2:0;return{mode,p,m:new Float64Array(Pn),v:new Float64Array(Pn),t:0,it:0,avg:[]}}
// mode: 'keep' carries the hidden state, 'wipe' resets it before every try, 'blind' carries it but never sees the reward
export function input(mode,k,a,r){const x=new Float64Array(IN);if(!k||mode==='wipe'){x[2*N]=1;return x}x[a]=1;if(mode!=='blind')x[N+a]=r;return x}
export function forward(p,x,h){const g=new Float64Array(H);for(let i=0;i<H;i++){let s=p[ob+i];for(let j=0;j<IN;j++)if(x[j])s+=p[i*IN+j]*x[j];for(let j=0;j<H;j++)s+=p[oU+i*H+j]*h[j];g[i]=Math.tanh(s)}
  const l=new Float64Array(N);let mx=-1e9;for(let a=0;a<N;a++){let s=p[oc+a];for(let j=0;j<H;j++)s+=p[oP+a*H+j]*g[j];l[a]=s;if(s>mx)mx=s}let z=0;for(let a=0;a<N;a++)z+=l[a]=Math.exp(l[a]-mx);for(let a=0;a<N;a++)l[a]/=z;
  let V=p[od];for(let j=0;j<H;j++)V+=p[ov+j]*g[j];return{h:g,pi:l,V}}
const draw=(pi,u)=>{let r=u();for(let a=0;a<pi.length;a++)if((r-=pi[a])<0)return a;return pi.length-1};
// One meta-episode. where(k) gives the bin that holds the part on try k.
export function roll(n,where,u,{greedy=false,tries=K}={}){let h=new Float64Array(H),a=0,r=0;const S=[];for(let k=0;k<tries;k++){if(n.mode==='wipe')h=new Float64Array(H);const x=input(n.mode,k,a,r),f=forward(n.p,x,h);a=greedy?f.pi.indexOf(Math.max(...f.pi)):draw(f.pi,u);r=a===where(k)?1:0;S.push({x,h0:h,f,a,r});h=f.h}return S}
// One training step: 40 meta-episodes, policy gradient on the total reward left in the meta-episode, a learned value as baseline, Adam.
export function trainStep(n,u,B=40){const g=new Float64Array(Pn),p=n.p,ent=.03*Math.max(0,1-n.it/500);let tot=0;
  for(let b=0;b<B;b++){const task=u()*N|0,S=roll(n,()=>task,u);let G=0,dh=new Float64Array(H);for(let k=S.length-1;k>=0;k--){const s=S[k],{h,pi,V}=s.f;G+=s.r;tot+=s.r;const adv=G-V;let Hp=0;for(const q of pi)Hp-=q*Math.log(q+1e-9);
      const d=new Float64Array(H);if(n.mode!=='wipe')d.set(dh);
      for(let a=0;a<N;a++){const e=-adv*((a===s.a?1:0)-pi[a])+ent*pi[a]*(Math.log(pi[a]+1e-9)+Hp);g[oc+a]+=e;for(let j=0;j<H;j++){g[oP+a*H+j]+=e*h[j];d[j]+=e*p[oP+a*H+j]}}
      const ev=.5*(V-G);g[od]+=ev;for(let j=0;j<H;j++){g[ov+j]+=ev*h[j];d[j]+=ev*p[ov+j]}
      const back=new Float64Array(H);for(let i=0;i<H;i++){const q=d[i]*(1-h[i]*h[i]);g[ob+i]+=q;for(let j=0;j<IN;j++)if(s.x[j])g[i*IN+j]+=q*s.x[j];for(let j=0;j<H;j++){g[oU+i*H+j]+=q*s.h0[j];back[j]+=q*p[oU+i*H+j]}}dh=back}}
  n.t++;n.it++;let nn=0;for(let i=0;i<Pn;i++){g[i]/=B;nn+=g[i]*g[i]}const c=Math.min(1,1/Math.sqrt(nn)),lr=.01;for(let i=0;i<Pn;i++){const q=g[i]*c;n.m[i]=.9*n.m[i]+.1*q;n.v[i]=.999*n.v[i]+.001*q*q;p[i]-=lr*n.m[i]/(1-.9**n.t)/(Math.sqrt(n.v[i]/(1-.999**n.t))+1e-8)}
  n.avg.push(tot/B);return tot/B}
// Average total reward of a meta-episode, exactly over the N tasks and many draws
export function value(n,u,runs=200){let s=0;for(let r=0;r<runs;r++)for(let w=0;w<N;w++)for(const q of roll(n,()=>w,u))s+=q.r;return s/runs/N}
