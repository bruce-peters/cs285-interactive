// Checks the numbers and claims in the Lecture 4 demos and page.
import {readFileSync} from 'fs';
const R=readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','');const rng=new Function(R+'return rng')();
const B='../../js/demos/l4-',M=await import(B+'mdp.sim.js'),S=await import(B+'cliff.sim.js'),L=await import(B+'loop.sim.js'),G=await import(B+'grid.sim.js'),K=await import(B+'race.sim.js'),F=await import(B+'fit.sim.js'),A=await import(B+'argmax.sim.js'),H=await import(B+'chain.sim.js');
let ok=true;const t=(n,v,b)=>{ok&&=b;console.log(b?'ok  ':'FAIL',n,v)},near=(a,b,e=.005)=>Math.abs(a-b)<e,med=a=>a.slice().sort((x,y)=>x-y)[a.length>>1];
// ---- clip 1 ----
{const r=M.runs([.5,.5],.5,-3),J=r.reduce((x,q)=>x+q.p*q.R,0);t('mug: 46 runs, chances add up to 1, J from runs = J from steps',[r.length,J.toFixed(3)],r.length===46&&near(r.reduce((x,q)=>x+q.p,0),1,1e-9)&&near(J,M.J([.5,.5],.5,-3),1e-9));
 const j=(a,b,c=-3)=>M.J([a,b],.5,c);t('mug: always fast 4.25, always slow 4.00',[j(1,1),j(0,0)],near(j(1,1),4.25)&&near(j(0,0),4));
 let best=[-9];for(let a=0;a<=20;a++)for(let b=0;b<=20;b++){const v=j(a/20,b/20);if(v>best[0]+1e-9)best=[v,a/20,b/20]}t('mug: best is fast when steady, slow when wobbling',best,best[1]===1&&best[2]===0);
 t('mug: with spill reward 1, always fast (spilling) is best',[j(1,1,1),j(1,0,1)],j(1,1,1)>j(1,0,1)&&j(1,1,0)<j(1,0,0));
 t('mug question: 0.3 x 0.5 x 0.9',.3*.5*.9,near(M.prob([[0,1],[1,0],[0,0]],[.3,.1],.5).f.slice(0,4).reduce((a,b)=>a*b,1),.135,1e-9))}
t('shelf: formula for dJ matches a numeric slope',S.dJ(-.8,.3).toFixed(3),near(S.dJ(-.8,.3),(S.J(-.79,.3)-S.J(-.81,.3))/.02,.01));
{const D=S.drops(-1.2,.15,40,rng(3));t('shelf: spread .15 at -1.2: all miss, slope 0',S.slope(D,-1.2,.15),D.every(d=>d[1]<0)&&S.slope(D,-1.2,.15)===0);
 const climb=(m,plan,sd)=>{for(const[s,k]of plan)for(let i=0;i<k;i++)m=Math.max(-1.6,Math.min(1.6,m+S.stepSize(s)*S.slope(S.drops(m,s,40,rng(sd++)),m,s)));return S.J(m,plan.at(-1)[0])};
 const a=climb(-.8,[[.3,12]],3),b=climb(-1.4,[[.2,30]],3),c=climb(-1.4,[[.8,12],[.4,8],[.15,1]],3);t('shelf: steps climb from -.8',a.toFixed(2),a>.4);t('shelf: challenge fails with the spread it starts with',b.toFixed(2),b<-.9);t('shelf: challenge works: wide first, then narrow',c.toFixed(2),c>.85);
 t('shelf: best J at spread .15 and .3',[S.J(0,.15),S.J(0,.3)].map(v=>v.toFixed(2)),S.J(0,.15)>.9&&S.J(0,.3)<.85)}
// ---- clip 2 ----
const loop=(how,n,sp,sd)=>{const s=L.start(),u=rng(sd),c=L.COST[how];let T=0,r=0;while(L.miss(s.aim)*18.5>3&&r<200){L.generate(s,n,u);L.estimate(s,how);L.improve(s,how);T+=n*c[0]/10**sp+c[1]+c[2];r++}return[r,T]};
{const p=[1,2,3,4,5].map(k=>loop('pg',20,0,k)),m=[1,2,3,4,5].map(k=>loop('model',20,0,k));t('loop: rounds to 3 cm, policy gradient / model',[p.map(x=>x[0]).join(' '),m.map(x=>x[0]).join(' ')],p.every(x=>x[0]>=10)&&m.every(x=>x[0]<=2));
 const w=[0,4].map(sp=>['pg','model'].map(h=>Math.min(...[5,10,15,20,30,50].map(n=>loop(h,n,sp,2)[1]))));t('loop: least time at 1x (pg, model) and at 10,000x',w.map(v=>v.map(x=>x.toFixed(1)).join(' / ')),w[0][1]<w[0][0]&&w[1][0]<w[1][1]);
 t('loop: at 10,000x fitting is nearly all of the time',20*10/1e4,20/(20+2+.02)>.9)}
// ---- clip 3 ----
const I=(slip,k,T=30,Mp=G.MAP,from)=>{let pi=from??(()=>G.random());for(let i=0;i<k;i++)pi=G.greedy(G.evaluate(Mp,slip,30,pi).Q);const E=G.evaluate(Mp,slip,30,pi);return{pi,E,v:E.V[30-T][G.START]}};
{const a=I(.1,0),b=I(.1,1),c=I(.1,2);t('grid: random -1.32, one improvement 0.64, then no change',[a.v,b.v,c.v].map(v=>v.toFixed(3)),near(a.v,-1.32)&&near(b.v,.635,.001)&&near(b.v,c.v,.002));t('grid: random policy reaches the goal 4%',G.success(G.MAP,.1,30,a.pi).toFixed(3),near(G.success(G.MAP,.1,30,a.pi),.04));
 const q=a.E.Q[0].subarray(16,20);t('grid: Q in the cell left of the goal: right is best, V is the average',[...q].map(v=>v.toFixed(2)),q[1]===Math.max(...q)&&near(a.E.V[0][4],q.reduce((x,y)=>x+y)/4,1e-9));
 const o=I(.1,3).pi,v=[I(.4,0,30,G.MAP,o),I(.4,1,30,G.MAP,o),I(.4,2,30,G.MAP,o),I(.4,3,30,G.MAP,o)].map(x=>x.v);t('grid: slip 40%: never goes down',v.map(x=>x.toFixed(4)),v.every((x,i)=>!i||x>=v[i-1]-1e-12));t('grid: slip 40%: from random, a second round still helps',[I(.4,1).v,I(.4,2).v,I(.4,3).v,I(.4,4).v].map(x=>x.toFixed(3)),near(I(.4,1).v,.207,.002)&&I(.4,2).v>I(.4,1).v+.02);
 t('grid: T = 5 is worth 5 step costs',I(.1,3,5).v.toFixed(3),near(I(.1,3,5).v,-.2,1e-6));
 const W=[];for(let s=0;s<24;s++)if(G.MAP[s]==='.'&&s!==G.START){const m=G.MAP.slice();m[s]='#';W.push([I(.1,4,30,m).v,s])}W.sort((a,b)=>a[0]-b[0]);t('grid: the worst wall is next to the goal',W.slice(0,3).map(x=>x[1]+': '+x[0].toFixed(2)),W[0][1]===4&&W[0][0]<-1)}
// ---- clip 4 ----
{const mk=()=>Object.fromEntries(['pg','q','ac','mb'].map(k=>[k,G.FAMILIES[k](rng({pg:3,q:7,ac:3,mb:9}[k]))])),tr=(f,n,m=G.MAP)=>{const e=f.n+n;while(f.n<e)f.round(m,.1)},s=(f,m=G.MAP)=>G.success(m,.1,30,f.policy());
 let f=mk();tr(f.pg,10);const p0=s(f.pg);tr(f.pg,250);tr(f.q,40);tr(f.ac,100);tr(f.mb,20);t('families: pg after 10 and 260, q 40, ac 100, mb 20 episodes',[p0,s(f.pg),s(f.q),s(f.ac),s(f.mb)].map(v=>v.toFixed(2)),p0<.1&&[f.pg,f.q,f.ac,f.mb].every(x=>s(x)>.85));
 f=mk();tr(f.mb,60);tr(f.q,60);tr(f.ac,300);tr(f.pg,300);const N={};for(const k in f){f[k].moved?.(G.MOVED);const a=s(f[k],G.MOVED),n=f[k].n;let ok=a>.85?0:null;while(ok==null&&f[k].n-n<6000){f[k].round(G.MOVED,.1);if(s(f[k],G.MOVED)>.85)ok=f[k].n-n}N[k]=[+a.toFixed(2),ok]}
 t('families: goal moved: success at once, new episodes to get back',JSON.stringify(N),N.mb[0]>.9&&N.mb[1]===0&&['q','ac','pg'].every(k=>N[k][0]<.05)&&N.pg[1]>500&&N.ac[1]>500&&N.q[1]<200)}
// ---- clip 5: measure the race again (61 runs each) ----
for(const k of K.ORDER){const n=[],u=[];for(let i=0;i<61;i++){const f=G.FAMILIES[k](rng(1000+i));let c=0;while(c<3&&f.n<6000){f.round(G.MAP,.1);c=G.success(G.MAP,.1,30,f.policy())>=.85?c+1:0}n.push(f.n);u.push(f.ups)}const w=K.COUNT[k];t(`race: ${k}: median episodes and updates`,[med(n),med(u),'page says',w.episodes,w.updates],Math.abs(med(n)/w.episodes-1)<.25&&Math.abs(med(u)/w.updates-1)<.25)}
{const m=K.ORDER.map(k=>{const n=[];for(let i=0;i<31;i++){const f=G.FAMILIES[k](rng(7000+i));let c=0;while(c<3&&f.n<6000){f.round(G.MAP,.1);c=G.success(G.MAP,.1,30,f.policy())>=.85?c+1:0}n.push(f.n)}return med(n)});t('race: other seeds, other counts, same order',m,m.every((v,i)=>!i||v>m[i-1]))}
{const w=(...a)=>K.winner(...a);t('race: winners in steps 1 to 4',[w(10,1,1),w(.01,1,1),w(.01,40,1),w(10,1,10)],w(10,1,1)==='mb'&&w(.01,1,1)==='q'&&w(.01,40,1)==='es'&&w(10,1,10)==='q');t('race: step 2, model-based is last',1,K.ORDER.every(k=>K.total(k,.01,1,1)<=K.total('mb',.01,1,1)));
 t('race: pg beats q at 10 s from 10 robots on, not at 5, and 40 is no better',[5,10,40].map(c=>[K.total('pg',10,c,1).toFixed(0),K.total('q',10,c,1).toFixed(0)].join('<>')),K.total('pg',10,5,1)>K.total('q',10,5,1)&&K.total('pg',10,10,1)<K.total('q',10,10,1)&&K.total('pg',10,40,1)===K.total('pg',10,10,1))}
{const f=F.factor;t('fit: factors 1.14, .84, 1.08',[f(2,.95),f(2,.7),f(2,.9)],near(f(2,.95),1.14,1e-9)&&near(f(2,.7),.84,1e-9)&&near(f(2,.9),1.08,1e-9));t('fit: smallest k on the slider that grows at .95',[1.1,1.2].map(k=>f(k,.95).toFixed(3)),f(1.1,.95)<1&&f(1.2,.95)>1);t('fit: 8 rounds give 2.85, 20 rounds at .9 give 4.66',[F.rounds(2,.95,8).at(-1),F.rounds(2,.9,20).at(-1)].map(v=>v.toFixed(2)),near(F.rounds(2,.95,8).at(-1),2.85)&&near(F.rounds(2,.9,20).at(-1),4.66))}
// ---- clip 6 ----
{const g=b=>A.Q(A.bestOf(A.grid(b)));t('argmax: 2, 3 and 8 bins',[2,3,8].map(b=>g(b).toFixed(2)),g(3)<g(2)&&g(2)<.65&&g(8)>.9);const w=(n,k)=>A.wrong(n,k,rng(5));t('argmax: wrong object with 64x2, 8x2, 16x1',[w(64,2),w(8,2),w(16,1)],w(64,2)<=.05&&w(8,2)>.4&&w(16,1)>.4);
 const all=[];for(let n=8;n<=128;n+=8)for(let k=1;k<=4;k++)if(w(n,k)<=.05)all.push([n*k,n,k]);all.sort((a,b)=>a[0]-b[0]);t('argmax: challenge: fewest calls with 5% or less',all.slice(0,3).map(x=>x.join('=')),all.length>0&&all[0][2]<=2)}
// ---- 2026 page ----
{const lr=(f,g,w='real')=>H.dot(H.stationary(H.matrix(w,f,g)));t('chain: long run rewards .8, .8, 1.455, .941, 1.111',[lr(1,1),lr(0,1),lr(1,0),lr(0,0),lr(.5,.5)].map(v=>v.toFixed(3)),near(lr(1,1),.8,1e-6)&&near(lr(0,1),.8,1e-6)&&near(lr(1,0),1.4545,1e-3)&&near(lr(0,0),.941,1e-3)&&near(lr(.5,.5),1.111,1e-3));
 t('chain: when the robot always pushes on, going fast changes nothing',[.2,.5,.8].map(f=>lr(f,1).toFixed(3)),[.2,.5,.8].every(f=>near(lr(f,1),.8,1e-6)));let b=[-1];for(let f=0;f<=1.001;f+=.05)for(let g=0;g<=1.001;g+=.05)if(lr(f,g)>b[0])b=[lr(f,g),f,g];t('chain: best policy: fast, clear jams',b,near(b[1],1)&&b[2]===0);
 const T=H.matrix('real',.5,.5),x=H.series(T,H.start('ok',.5,.5),12).at(-1),y=H.series(T,H.start('jam',.5,.5),12).at(-1);t('chain: at t = 12 both starts agree',x.map((v,i)=>Math.abs(v-y[i]).toExponential(0)),x.every((v,i)=>Math.abs(v-y[i])<.005));t('chain: columns add up to 1',1,[0,1,2,3].every(j=>near(T.reduce((s,r)=>s+r[j],0),1,1e-9)));
 const Z=H.matrix('flip',1,0),z=H.series(Z,H.start('ok',1,0),40);t('chain: the flipping world never settles, its average does',[H.dot(z[38]),H.dot(z[39]),lr(1,0,'flip')],Math.abs(H.dot(z[38])-H.dot(z[39]))>1.9&&near(lr(1,0,'flip'),1,1e-6))}
// ---- what the page says about Markov chains, on random worlds ----
{const u=rng(11),dist=n=>{const a=Array.from({length:n},()=>.03+u()**3);const s=a.reduce((x,y)=>x+y);return a.map(v=>v/s)},P=[0,1,2].map(()=>[0,1].map(()=>dist(3))),O=[0,1,2].map(()=>dist(2)),pi=[0,1].map(()=>dist(2)),p1=dist(3);
 // every run of 3 steps of a POMDP (3 states, 2 observations, 2 actions), policy on the current observation
 let R3=[[[],1]];for(let k=0;k<3;k++)R3=R3.flatMap(([h,p])=>[0,1,2].flatMap(s=>[0,1].flatMap(o=>[0,1].map(a=>[[...h,[s,o,a]],p*(k?P[h[k-1][0]][h[k-1][2]][s]:p1[s])*O[s][o]*pi[o][a]]))));
 const gap=key=>{const A={},Bk={},Ck={},D={};for(const[h,p]of R3){const[x,y,z]=h.map(key);for(const[M,q]of[[A,[x,y,z]],[Bk,[x,y]],[Ck,[y,z]],[D,[y]]])M[q]=(M[q]??0)+p}let g=0;for(const q in A){const[x,y,z]=q.split(',');g=Math.max(g,Math.abs(A[q]/Bk[[x,y]]-Ck[[y,z]]/D[y]))}return g};
 t('POMDP: (state, action) is a Markov chain, (observation, action) is not',[gap(([s,o,a])=>s+'|'+a).toExponential(0),gap(([s,o,a])=>o+'|'+a).toFixed(3)],gap(([s,o,a])=>s+'|'+a)<1e-12&&gap(([s,o,a])=>o+'|'+a)>.005);
 let e=0;for(let s=0;s<3;s++)for(let a=0;a<2;a++)for(let z=0;z<3;z++)for(let b=0;b<2;b++){const num=R3.reduce((x,[h,p])=>x+(h[1][0]===s&&h[1][2]===a&&h[2][0]===z&&h[2][2]===b?p:0),0),den=R3.reduce((x,[h,p])=>x+(h[1][0]===s&&h[1][2]===a?p:0),0);e=Math.max(e,Math.abs(num/den-P[s][a][z]*(O[z][0]*pi[0][b]+O[z][1]*pi[1][b])))}t('POMDP: the transition formula on the page',e.toExponential(0),e<1e-12);
 // slide 7 of 2023: mu' = sum T mu xi is right for an action picked blindly, and wrong for a policy that looks
 const look=[0,1,2].map(()=>dist(2)),mu=p1,xi=[0,1].map(k=>mu.reduce((x,m,j)=>x+m*look[j][k],0)),sum=f=>[0,1,2].map(i=>[0,1,2].reduce((x,j)=>x+[0,1].reduce((y,k)=>y+P[j][k][i]*mu[j]*f(j,k),0),0)),blind=sum((j,k)=>xi[k]),real=sum((j,k)=>look[j][k]);t('MDP: xi formula differs from the policy version when the policy looks at the state',blind.map((v,i)=>(v-real[i]).toFixed(4)),blind.some((v,i)=>Math.abs(v-real[i])>.002)&&near(real.reduce((a,b)=>a+b),1,1e-9))}
process.exit(ok?0:1);
