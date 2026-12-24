// Checks every number that the Lecture 6 demos and pages state.
import {readFileSync} from 'fs';
import {spawnSync} from 'child_process';
import {labs} from '../../js/content/labs6.js';
import * as v from '../../js/demos/l6-values.sim.js';
import * as e from '../../js/demos/l6-eval.sim.js';
import * as l from '../../js/demos/l6-loop.sim.js';
import * as d from '../../js/demos/l6-discount.sim.js';
import * as c from '../../js/demos/l6-replay.sim.js';
import * as g from '../../js/demos/l6-gae.sim.js';
import * as b from '../../js/demos/l6-build.sim.js';
import * as p from '../../js/demos/l6-reparam.sim.js';
const R=readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','');
const rng=new Function(R+';return rng')();
let ok=true;const t=(n,x,y)=>{ok&&=!!y;console.log(y?'ok  ':'FAIL',n,Array.isArray(x)?x.map(a=>typeof a==='number'?+a.toFixed(3):a).join(' '):typeof x==='number'?+x.toFixed(3):x)};
const near=(a,b,q)=>Math.abs(a-b)<=q;
// ---- clip 1 ----
const look=(eps,i,j)=>{const V=v.solve(eps),q=v.qs(V,i,j),x=v.at(V,i,j),pr=v.probs(i,j,eps);return{V:x,A:q.map(y=>y-x),avg:q.reduce((s,y,a)=>s+pr[a]*(y-x),0)}};
{const a=look(.2,3,2),z=look(0,3,2),s=look(.4,3,2);t('values: moving to the front falls into the gap, very negative',a.A[3],a.A[3]<-10);t('values: advantages average to 0 under the policy',a.avg,near(a.avg,0,1e-5));
t('values: no random moves, best advantage is 0',z.A,near(Math.max(...z.A),0,1e-6)&&z.A.filter(x=>x<-.01).length===3);t('values: V drops from 7 to almost 0',[z.V,s.V],near(z.V,7,.01)&&s.V<.6&&s.V>0);
const h=[.3,.4,.5,.6].map(x=>look(x,1,3).A[0]);t('values: falling on purpose turns positive later on',h,h[0]<0&&h.at(-1)>0)}
{const B=e.batch(20,rng(2)),m=e.mcTargets(B),E=e.rms(e.mc(B)),q=k=>e.rms(e.td(B,k));t('eval: MC targets are only 0 or 10',m.length,m.every(x=>x[1]===0||x[1]===10));
const V1=e.td(B,1);t('eval: round 1 teaches only the last position',V1,V1.slice(0,12).every(x=>x===0)&&V1[12]>0);
t('eval: after 200 rounds well below MC',[E,q(200)],q(200)<E*.5);t('eval: 30 rounds still worse',q(30),q(30)>E);
const T1=e.spread(m,e.mc(B)),V=e.td(B,200),T2=e.spread(e.tdTargets(B,V),V);t('eval: bootstrapped targets sit close together',[T1,T2],T2<T1/3);
let M=0,D=0,w=0;for(let s=0;s<60;s++){const X=e.batch(20,rng(500+s)),a=e.rms(e.mc(X)),z=e.rms(e.td(X,200));M+=a/60;D+=z/60;w+=z<a}t('eval: bootstrapping wins on average, not always',[M,D,w+'/60'],D<M&&w<60)}
// ---- clip 2 ----
const loop=(o,n)=>{let s=0;for(let k=0;k<12;k++){const L=new l.Learner(rng(300+k));for(let i=0;i<n;i++)L.go({av:.3,ap:1,...o});s+=l.mean(L.runs)/12}return s};
t('loop: shortest way is 14',l.best,l.best===14);{const a=loop({g:.95},16000),z=loop({g:.95,frozen:true},16000),q=loop({g:.5},16000),seed1=o=>{const L=new l.Learner(rng(1));for(let i=0;i<16000;i++)L.go({av:.3,ap:1,...o});return l.mean(L.runs)},k=seed1({g:.8}),j=seed1({g:.7});
t('loop: close to 14 after 16,000 steps',a,a<18);t('loop: without a critic it stays random',z,z>150);t('loop: gamma .5 fails',q,q>100);t('loop: challenge, .7 is too low and .8 works on the first try',[j,k],j>30&&k<20)}
t('loop: .5^13 is about .0001',.5**13,near(.5**13,.0001,.00003));
{const w=d.train(.95,'two',100),o=d.train(.95,'one',100),h=d.train(.99,'two',100),m=d.train(.95,'two',400);t('discount: weights .36 and .14',[.95**20,.95**39],near(.95**20,.36,.005)&&near(.95**39,.14,.006));
t('discount: option 1 the same at every step',[o[0],o[59]],near(o[0],o[59],1e-9));t('discount: option 2 late steps barely learn',[w[0],w[39],w[59]],w[0]>.85&&w[59]<.55&&w[39]<.6);
const A=d.alive(.95,500,rng(1));t('discount: breaking robots follow gamma',[A[20],.95**20],near(A[20],.95**20,.06));
const two=[.99,.995,1].map(x=>d.train(x,'two',100)[59]),more=[400,800,2000].map(n=>d.train(.95,'two',n)[59]);t('discount: challenge, higher gamma works',two,Math.max(...two)>.8);t('discount: challenge, more updates',more,Math.max(...more)>.8)}
t('page 2: value of 1 per step',1/(1-.99),near(1/(1-.99),100,1e-6));t('page 2: numbers in the questions',[.9**10,.9**50,.95**200,.995**200,.99**1000],near(.9**10,.349,.001)&&near(.9**50,.005,.0005)&&near(.95**200,.00004,.00001)&&near(.995**200,.37,.005)&&near(.99**1000,.00004,.00001));
// ---- clip 3 ----
{const P=.9,T1=c.truth(P),fit=(m,sh,o)=>{const F=c.fit(c.buffer(4000,sh,o,P,rng(3)),m,P);return c.rms(F.V,T1)},a=fit('V',0,.5),x=fit('V',1,.5),q=fit('Qbuf',1,.5),y=fit('Q',1,.5),h=fit('V',.5,.5),z=[.8,.85,.9].map(o=>fit('V',1,o));
t('critic: own data is fine for V',a,a<.4);t('critic: old data breaks V',x,x>2);t('critic: Q with the stored next action is still wrong',q,q>2);t('critic: Q with a fresh next action is right',y,y<.3);t('critic: a mix is in between',h,h>1&&h<x);t('critic: challenge, a close old policy is harmless',z,z.at(-1)<.35);
const Told=c.truth(.5),F=c.fit(c.buffer(4000,1,.5,P,rng(3)),'V',P);t('critic: that fit is the value of the old policy',c.rms(F.V,Told),c.rms(F.V,Told)<.5)}
const actor=(own,m)=>{const u=rng(4);let mu=8,s=0,n=0;const old=c.olds(m,200,u);for(let k=0;k<600;k++){const B=Array.from({length:32},()=>old[Math.floor(u()*200)]);mu=c.step(mu,B,own,u).mu;if(k>=300){s+=mu;n++}}return s/n};
t('actor: old actions near 2 leave it near 8, near 3.5 leave it near 6.5',[actor(false,2),actor(false,3.5)],near(actor(false,2),8,.35)&&near(actor(false,3.5),6.5,.35));t('actor: own actions reach 5',actor(true,2),near(actor(true,2),5,.2));t('actor: a buffer around 5 also works',actor(false,5),near(actor(false,5),5,.4));
// ---- clip 4 ----
{const S=g.rollouts(24000,rng(9)),n=(i,k,B)=>g.stats(S.n[i],k,B),L=(i,k,B)=>g.stats(S.l[i],k,B),best=(f,k,B)=>g.NS.map((_,i)=>f(i,k,B).rms).reduce((a,x,i,A)=>x<A[a]?i:a,0);
t('gae: perfect critic, n = 1 best',g.NS[best(n,0,32)],best(n,0,32)===0);const o=n(0,.5,32),m=n(4,.5,32),a=n(8,.5,32);t('gae: n = 1 tight but biased',[o.bias,o.sd],Math.abs(o.bias)>.1&&o.sd<.05);t('gae: all rewards, no bias, wide',[a.bias,a.sd],Math.abs(a.bias)<.02&&a.sd>.1);
t('gae: n = 8 near the best',[m.rms,n(best(n,.5,32),.5,32).rms],m.rms<1.05*n(best(n,.5,32),.5,32).rms&&m.rms<o.rms*.75&&m.rms<a.rms*.8);
t('gae: best lambda near .9 and as good as the best n',[g.LS[best(L,.5,32)],L(best(L,.5,32),.5,32).rms],[.8,.9].includes(g.LS[best(L,.5,32)])&&near(L(5,.5,32).rms,m.rms,.012));
t('gae: 4 runs want a smaller n, 128 a larger one',[g.NS[best(n,.5,4)],g.NS[best(n,.5,128)]],best(n,.5,4)<best(n,.5,32)&&best(n,.5,128)>best(n,.5,32));t('page 4: 8 runs, best lambda',g.LS[best(L,.5,8)],[.7,.8,.9].includes(g.LS[best(L,.5,8)]))
console.log('   lambda, 8 runs:',g.LS.map((x,i)=>x+':'+L(i,.5,8).rms.toFixed(3)).join('  '))}
{const G=.5,A=1+G*1+G*G*4-2;t('page 4: numeric answers',[A,1+.9*.5*2],near(A,.5,1e-9))
// Weighted average of n-step advantages equals the sum of one-step errors.
const u=rng(1),T=30,r=Array.from({length:T},()=>u()),V=Array.from({length:T+1},(_,i)=>i===T?0:u()*3),gm=.9,la=.7;let gae=0,mix=0,w=0;for(let k=0;k<T;k++)gae+=(gm*la)**k*(r[k]+gm*V[k+1]-V[0+k]);
for(let n=1;n<=T;n++){let a=-V[0];for(let k=0;k<n;k++)a+=gm**k*r[k];a+=gm**n*V[n];const wn=n<T?(1-la)*la**(n-1):la**(T-1);mix+=wn*a;w+=wn}t('page 4: GAE is the weighted average of all n',[gae,mix,w],near(gae,mix,1e-9)&&near(w,1,1e-9));
let mc=-V[0],s=0;for(let k=0;k<T;k++){mc+=gm**k*r[k];s+=gm**k*(r[k]+gm*V[k+1]-V[k])}t('page 4: lambda = 1 is reward to go minus V',[mc,s],near(mc,s,1e-9))}
// ---- clip 5 ----
{const cur=(est,n)=>b.curve({est},n,600,8,rng),need=x=>x.pts.find(q=>q[1]>-10)?.[0]??999;const r=cur('rtg',4),B=cur('base',4),G4=cur('gae',4),a16=cur('ac',16),g16=cur('gae',16);
t('build: reward to go is stuck near -60',r.last,r.last<-50&&r.last>-70);t('build: baseline and GAE learn',[B.last,G4.last],B.last>-15&&G4.last>-5);t('build: GAE gets going faster than the baseline',[need(G4),need(B)],need(G4)<need(B));t('build: 600 runs with 16 workers are 38 updates',Math.ceil(600/16),Math.ceil(600/16)===38);t('build: one step with 16 workers is too slow, GAE with 16 is not',[a16.last,g16.last],a16.last<-40&&g16.last>-6);
console.log('   runs needed to pass -10:',['base','ac','gae'].map(e=>[1,4,16].map(n=>e+'-'+n+':'+need(cur(e,n))).join(' ')).join('  '))}
{const A=new b.Agent(rng(1)),S=b.NX*b.NZ,D=new Array(S).fill(-1e9);const V=new Array(S).fill(0);for(let k=0;k<100;k++)for(let s=0;s<S;s++)V[s]=Math.max(...[0,1,2,3].map(a=>{const[n,r,end]=b.env(s,a);return r+(end?0:V[n])}));const s0=b.START[1]*b.NX+b.START[0];t('build: best possible is -1',V[s0],V[s0]===-1)}
t('page 5: 16 x 4 x 1000',[16*4*1000,64000/20/60],near(64000/20/60,53,.5));
// ---- 2026 ----
{const s=p.spreads(0,.4,0),z=p.spreads(0,.1,0),r=p.spreads(0,.8,1),q=k=>(k.sf/k.rp)**2;t('reparam: 24 times as many actions',q(s),near(q(s),24,1));t('reparam: less noise makes scoring worse',[q(z),z.sf,s.sf],q(z)>200&&z.sf>s.sf);t('reparam: with ripples scoring wins',q(r),q(r)<.5);
const H=[.3,.4,.5,.6,.7,.8,.9].map(x=>q(p.spreads(0,x,.5)));t('reparam: challenge has a crossing',H,H[0]>1&&H.at(-1)<1);
const eps=1e-4;t('reparam: the slope is the derivative of the average',[s.g,(p.value(eps,.4,0)-p.value(-eps,.4,0))/2/eps],near(s.g,(p.value(eps,.4,0)-p.value(-eps,.4,0))/2/eps,1e-3))}
{const a=[1,2,6],m=3,sd=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/3);t('page x: normalized 6 and 2',[(6-m)/sd,(2-m)/sd,sd],near((6-m)/sd,1.39,.01)&&near((2-m)/sd,-.46,.01)&&near(sd,2.16,.005))}
// ---- clip 2 exercise: the order on the slide (critic first, then the advantage) also learns, and the check accepts it ----
{const L=labs.online;let s=L.starter;for(const[f,q]of L.solution)s=s.replace(f,()=>q);const o=s.replace('    V[s] += lr_v * adv\n','    V[s] += lr_v * adv\n    adv = r + gamma * V[s2] * (not done) - V[s]\n'),b=spawnSync('python3',['-c',o+'\n'+L.check],{encoding:'utf8',env:{...process.env,OPENBLAS_NUM_THREADS:'1'}}),m=+(b.stdout.match(/last 10: ([\d.]+)/)?.[1]??99);
t('page 2: the order on the slide passes the exercise and gets close to 8 moves',m,o!==s&&b.status===0&&m<9.5)}
process.exit(ok?0:1);
