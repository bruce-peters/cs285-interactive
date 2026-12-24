// Guest talk 3. Offline learning with a conservative penalty, then practice on the robot. 17 kinds of part, 41 places to grip each one. One pick = one episode.
// Q is a table whose entries share what they learn with their neighbours (a small stand-in for a neural network).
export const S=17,K=41,X=i=>-1.5+3*i/(K-1),Y=s=>-1+2*s/(S-1),id=(s,a)=>s*K+a,N0=400,OFFLINE=100,UPD=4,LR=.5,MAX=450;
export const good=s=>.55*Math.sin(2.2*Y(s))+.1;            // the best place to grip each part
export const truth=(s,a)=>.05+.85*Math.exp(-(((X(a)-good(s))/.32)**2)/2); // chance that a pick works
const kern=h=>{const n=Math.ceil(3*h),k=[];for(let i=-n;i<=n;i++)k.push(Math.exp(-i*i/(2*h*h)));return{n,k}},KN=kern(.8);
// one gradient step moves an entry and, a bit less, the entries around it
const share=g=>{const t=new Float64Array(S*K),o=new Float64Array(S*K),{n,k}=KN;for(let s=0;s<S;s++)for(let a=0;a<K;a++){const v=g[id(s,a)];if(v)for(let j=-n;j<=n;j++)if(a+j>=0&&a+j<K)t[id(s,a+j)]+=v*k[j+n]}for(let s=0;s<S;s++)for(let j=-n;j<=n;j++){const q=s+j;if(q<0||q>=S)continue;const c=k[j+n];for(let a=0;a<K;a++)o[id(q,a)]+=c*t[id(s,a)]}return o};
// alpha: weight of the penalty. cal: use max(Q, V) in it. sig: how widely the policy spreads its grips around its favourite place.
export function start({alpha=.5,cal=false,sig=.15,seed=1},rng){
  const u=rng(seed),Q=new Float64Array(S*K),n=new Float64Array(S*K),R=new Float64Array(S*K),n2=new Float64Array(S*K),R2=new Float64Array(S*K),log=[];
  // the log: an old picker that always grips about 0.15 to the right of the best place, within a narrow band
  for(let i=0;i<N0;i++){const s=Math.floor(u()*S),x=good(s)+.15+.06*u.normal(),a=Math.max(0,Math.min(K-1,Math.round((x+1.5)/3*(K-1)))),r=u()<truth(s,a)?1:0;n[id(s,a)]++;R[id(s,a)]+=r;log.push([s,a,r])}
  const B=Math.ceil(3*sig/(3/(K-1))),V=R.reduce((a,b)=>a+b)/N0,G=Array.from({length:K},(_,m)=>{const r=Array.from({length:K},(_,a)=>Math.abs(a-m)<=B?Math.exp(-(((X(a)-X(m))/sig)**2)/2):0),z=r.reduce((a,b)=>a+b);return r.map(v=>v/z)}),mean=new Int32Array(S);let t2=0;
  const avg=f=>{let t=0;for(let s=0;s<S;s++)for(let a=0;a<K;a++)t+=G[mean[s]][a]*f(s,a)/S;return t};
  // the actor: for each part, the centre with the highest average Q
  const act=()=>{for(let s=0;s<S;s++){let b=-1e9;for(let m=0;m<K;m++){let v=0;for(let a=Math.max(0,m-B);a<=Math.min(K-1,m+B);a++)v+=G[m][a]*Q[id(s,a)];if(v>b){b=v;mean[s]=m}}}};
  // one step on  al * ( E_pi[ Q or max(Q,V) ] - E_log[Q] ) + 1/2 E (Q - r)^2, with a share f of the batch from the new picks
  const step=(al,f)=>{const g=new Float64Array(S*K);for(let s=0;s<S;s++)for(let a=0;a<K;a++){const i=id(s,a),b=n[i]/N0*(1-f)+(t2?n2[i]/t2*f:0);g[i]=al*((!cal||Q[i]>V?G[mean[s]][a]/S:0)-b)+(1-f)*(n[i]*Q[i]-R[i])/N0+(f?f*(n2[i]*Q[i]-R2[i])/t2:0)}const d=share(g);for(let i=0;i<S*K;i++)Q[i]-=LR*S*d[i];act()};
  act();for(let i=0;i<OFFLINE;i++)step(alpha,0);
  const o={Q,V,mean,log,fresh:[],hist:[avg(truth)],value:()=>avg((s,a)=>Q[id(s,a)]),real:()=>avg(truth),
    // one pick on the robot, then four updates with the same objective. The share of new picks in a batch grows to one half over the first 10 picks
    pick(){const s=Math.floor(u()*S);let r=u(),a=0;for(;a<K-1&&(r-=G[mean[s]][a])>0;a++);const y=u()<truth(s,a)?1:0;n2[id(s,a)]++;R2[id(s,a)]+=y;t2++;o.fresh.push([s,a,y]);for(let j=0;j<UPD;j++)step(alpha,Math.min(.5,t2/20));o.hist.push(avg(truth))}};
  o.v0=o.value();return o}
export const smooth=(h,w=10)=>h.map((_,i)=>{const z=h.slice(Math.max(0,i-w+1),i+1);return z.reduce((a,b)=>a+b)/z.length});
