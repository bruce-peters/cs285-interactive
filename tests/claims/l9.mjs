// Checks that the numbers in the Lecture 9 demos, quizzes and text are what the simulations give.
import {readFileSync} from 'fs';
import * as W from '../../js/demos/l9-swing.sim.js';import * as D from '../../js/demos/l9-drift.sim.js';import * as L from '../../js/demos/l9-dual.sim.js';
import * as U from '../../js/demos/l9-units.sim.js';import * as P from '../../js/demos/l9-ppo.sim.js';import * as R from '../../js/demos/l9-race.sim.js';
const read=f=>readFileSync(new URL('../../js/'+f,import.meta.url),'utf8');
const rng=new Function(read('stage.js').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+';return rng')();
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,v)},near=(a,b,e)=>Math.abs(a-b)<=e,f=(v,d=2)=>[v].flat().map(x=>x.toFixed(d)).join(' ');

// ---- clip 1: l9-swing ----
{const s=W.same,c=W.compare(s(.1),s(.2)),d=W.compare(s(.1),s(.5));let worst=0;for(let p=0;p<=1;p+=.1)for(let q=0;q<=1;q+=.1){const k=W.compare(s(p),s(q));worst=Math.max(worst,Math.abs(k.true-k.exact))}
 t('1: exact sum equals the true change for every pair',worst.toExponential(1),worst<1e-9);
 const r=rng(5);let w2=0;for(let i=0;i<20;i++){const k=W.compare(s(0).map(()=>r()),s(0).map(()=>r()));w2=Math.max(w2,Math.abs(k.true-k.exact))}t('1: also when the chance differs per level',w2.toExponential(1),w2<1e-9);
 t('1: 0.1 to 0.2: truth 0.54, shortcut 0.72',f([c.true,c.shortcut]),near(c.true,.54,.005)&&near(c.shortcut,.72,.005));t('1: fast looks good when still, bad when swinging',f(c.g,3),c.g[0]>0&&c.g.slice(2).every(x=>x<0));
 t('1: 0.1 to 0.5: shortcut +2.88, truth -2.81',f([d.shortcut,d.true]),near(d.shortcut,2.88,.005)&&near(d.true,-2.81,.005));t('1: at 0.5 mostly swinging',f(d.now),d.now[0]<d.now.reduce((a,b)=>a+b)*.35&&d.old[0]>17);
 const G=Array.from({length:21},(_,i)=>i/20),best=G.reduce((a,q)=>W.compare(s(.1),s(q)).true>W.compare(s(.1),s(a)).true?q:a),sh=G.reduce((a,q)=>W.compare(s(.1),s(q)).shortcut>W.compare(s(.1),s(a)).shortcut?q:a);t('1: best true change at 0.25, shortcut picks 1',f([best,sh]),near(best,.25,.001)&&sh===1);
 // simulate runs, to make sure the exact numbers are about the real process
 const J=(p,N,u)=>{let a=0;for(let i=0;i<N;i++){let st=0,g=1;for(let k=0;k<200;k++){const x=u()<p?1:0;a+=g*W.reward(st,x)/N;g*=W.G;let z=u();for(const[n,q]of W.next(st,x))if((z-=q)<0){st=n;break}}}return a};t('1: simulated runs agree with the solved return',f([J(.2,6000,rng(3)),W.J(s(.2))]),near(J(.2,6000,rng(3)),W.J(s(.2)),.12))}
// ---- clip 2: l9-drift ----
{const g=(e,s,n)=>{const a=D.forward(0,s,n),b=D.forward(e,s,n);return a.map((x,i)=>D.tv(x,b[i]))},a=g(.05,0,0),b=g(.05,.7,0),c=g(.01,0,0);
 let bad=0;for(const[s,n]of[[0,0],[.7,0],[0,.3]])for(const e of[.005,.05,.1,.2])g(e,s,n).forEach((x,i)=>{if(x>D.exactBound(e,i)+1e-9||D.exactBound(e,i)>e*i+1e-9)bad++});t('2: measured <= 1-(1-e)^t <= e t everywhere',bad,bad===0);
 let pol=0;for(const[s,n]of[[0,0],[.7,0],[0,.3]])for(let i=0;i<D.L;i++)pol=Math.max(pol,Math.abs(D.tv(D.policy(i,s,n),D.shift(D.policy(i,s,n),.1))-.1));t('2: the policies differ by exactly eps in every lane',pol.toExponential(1),pol<1e-12);
 t('2: step 10 gives 0.40, and it meets the bound',f([a[10],D.exactBound(.05,10)],3),near(a[10],.401,.001)&&near(a[10],D.exactBound(.05,10),1e-9));t('2: steering back stops at about 0.07',f([b[20],b[40]],3),near(b[40],.07,.005)&&near(b[20],b[40],.002));
 t('2: eps 0.005 is the largest step below 0.1 at t=20',f([g(.005,0,0)[20],g(.01,0,0)[20]],3),g(.005,0,0)[20]<.1&&g(.01,0,0)[20]>.1);t('2: quiz 0.98^50, bound 0.87 at t=40',f([.98**50,1-.95**40],3),near(.98**50,.364,.001)&&near(1-.95**40,.87,.005));
 t('2: sum of 2 eps t C is 1248',Array.from({length:40},(_,i)=>2*.02*i*40).reduce((x,y)=>x+y).toFixed(0),near(Array.from({length:40},(_,i)=>2*.02*i*40).reduce((x,y)=>x+y),1248,1e-6))}
// ---- clip 3: l9-dual ----
{const T=s=>L.tries(rng(s)),J0=L.J(L.OLD),d=T(4),free=L.descend(d,.1,60,0,true).at(-1).m,h=L.descend(d,.1,60),e=h.at(-1).m;
 t('3: free climb promises 0.32, truth -0.19',f([L.surrogate(d,free),L.J(free)-J0,L.kl(free)]),near(L.surrogate(d,free),.32,.005)&&near(L.J(free)-J0,-.19,.005)&&L.kl(free)>1);
 t('3: with the rule it ends on the ring, truth +0.06',f([L.kl(e),L.J(e)-J0,h.at(-1).lam],3),near(L.kl(e),.1,.002)&&near(L.J(e)-J0,.06,.005));
 const near1=d.map(q=>Math.hypot(q[0]-.45,q[1]+.3));t('3: no try landed in the hole',f(Math.min(...near1)),Math.min(...near1)>.3);
 const g=(l,s)=>L.kl(L.descend(T(s),.1,60,l,true).at(-1).m),good=Array.from({length:41},(_,i)=>i/20).filter(l=>Math.abs(g(l,4)-.1)<=.01);t('3: a fixed price solves it, and fails for the next tries',f(good)+' then '+f(g(good[0],2),3),good.length>0&&Math.abs(g(good[0],2)-.1)>.02);
 const m=[-.3,.1],n=1e-4,G=L.grad(d,m,.4),F=j=>{const a=[...m],b=[...m];a[j]+=n;b[j]-=n;return(L.lagrangian(d,a,.4,.1)-L.lagrangian(d,b,.4,.1))/2/n};t('3: gradient of L is right',f(G,4)+' vs '+f([F(0),F(1)],4),near(G[0],F(0),1e-4)&&near(G[1],F(1),1e-4));
 const u=rng(8);let a=0;for(let i=0;i<60000;i++)a+=L.reward(m[0]+L.SD*u.normal(),m[1]+L.SD*u.normal())/60000;t('3: closed form of J agrees with samples',f([a,L.J(m)],3),near(a,L.J(m),.02));
 t('3: quiz numbers',f([.03**2/2/.01,Math.sqrt(.04),25/8/.02]),near(.03**2/2/.01,.045,1e-9)&&near(25/8/.02,156,1))}
// ---- clip 4: l9-units ----
{const s=U.START,one=c=>U.aim(c,U.natural(c,s,.05)),a=one(.2),ok1=[.4,1,3,6].every(c=>one(c).every((v,i)=>near(v,a[i],1e-9)));t('4: the natural step lands on the same spot for any units',f(a),ok1);t('4: its KL is eps',f(U.kl(5,U.natural(5,s,.05)),4),near(U.kl(5,U.natural(5,s,.05)),.05,1e-9));
 t('4: plain step at factor 5 has KL 0.89',f(U.kl(5,U.plain(5,s))),near(U.kl(5,U.plain(5,s)),.89,.005));
 const end=(c,m)=>U.J(U.aim(c,U.walk(c,.05,m,10).at(-1))),fine=Array.from({length:30},(_,i)=>(i+1)/5).filter(c=>end(c,'nat')-end(c,'plain')<.03);t('4: natural 0.68 after 10 steps, plain close only for some units',f(end(1,'nat'))+' | '+f(fine,1),near(end(1,'nat'),.68,.005)&&fine.length>3&&!fine.includes(.6)&&!fine.includes(5));
 const g=[2,1],x=U.inv([[4,0],[0,1]],g),q=g[0]*x[0]+g[1]*x[1],al=Math.sqrt(.04/q);// Peters and Schaal's example: center k s, width sigma. The slope for k and the Fisher entry for k both carry s^2, so the natural step does not depend on the size of s.
 const PS=(s,k=-1.8,w=.3)=>{const J=(k,w)=>-s*s-k*k*s*s-w*w,h=1e-5,g=[(J(k+h,w)-J(k-h,w))/2/h,(J(k,w+h)-J(k,w-h))/2/h];return{g,n:[g[0]*w*w/s/s,g[1]*w*w/2]}},p1=PS(.1),p2=PS(1);t('4: small states: plain step nearly all in sigma, natural step the same for any s',f([...p1.g,...p1.n,...p2.n],3),Math.abs(p1.g[0])<.1*Math.abs(p1.g[1])&&p1.n.every((v,i)=>near(v,p2.n[i],1e-6))&&Math.abs(p1.n[0])>Math.abs(p1.n[1]));
 t('4: quiz step size 0.141, gain 0.283',f([al,al*q],4),near(al,.1414,.0001)&&near(al*q,.2828,.0001));
 // the step with F^-1 in alpha has the right KL, the one printed on the slide (F) does not
 const F=U.fisher(3),G=U.grad(3,s),X=U.inv(F,G),kl=k=>U.kl(3,X.map(v=>v*k)),bad=Math.sqrt(.1/(G[0]*(F[0][0]*G[0]+F[0][1]*G[1])+G[1]*(F[1][0]*G[0]+F[1][1]*G[1])));t('4: alpha needs the inverse of F',f([kl(Math.sqrt(.1/(G[0]*X[0]+G[1]*X[1]))),kl(bad)],5),near(kl(Math.sqrt(.1/(G[0]*X[0]+G[1]*X[1]))),.05,1e-9)&&!near(kl(bad),.05,.005))}
// ---- 2026 recording 9: l9-ppo ----
{const d=P.tries(rng(9),20),end=(K,m)=>P.train(d,K,.2,m).at(-1),w=(K,m)=>P.worth(d,end(K,m)),mx=(K,m)=>Math.max(...d.map(q=>P.ratio(end(K,m),q.a)));
 t('x: tries that count after 10, 20, 40 plain steps',f([w(10,'none'),w(20,'none'),w(40,'none')],1),near(w(10,'none'),9,.6)&&w(20,'none')<2&&w(40,'none')<1.1);t('x: 40 plain steps promise 14 standard deviations',f(P.objective(d,end(40,'none'),.2,'none')),near(P.objective(d,end(40,'none'),.2,'none'),14,.5));t('x: the clip keeps most tries after 40 steps',f([w(40,'ppo'),mx(40,'ppo')],1),w(40,'ppo')>17&&mx(40,'ppo')<2);
 const C=(K,m,e=.2)=>Array.from({length:200},(_,i)=>P.career(rng(i+1),15,20,K,e,m)),A=C(40,'none'),B=C(40,'ppo'),end2=c=>c.at(-1),mean=c=>c.reduce((a,x)=>a+end2(x),0)/200,low=c=>c.filter(x=>end2(x)<.5).length;t('x: over 200 runs, no clip vs clip: end, and runs that end below 0.5',f([mean(A),mean(B)])+' | '+low(A)+' '+low(B),mean(B)>mean(A)+.1&&low(A)===65&&low(B)===1);
 // the last digit of Math.exp differs between browsers: a change of 1e-13 per try must not change the curves
 const wob=(s,m)=>{const u=rng(s),z=rng(999);let p=P.START;for(let i=0;i<15;i++){const T=P.tries(u,20,p).map(q=>({...q,A:q.A*(1+1e-13*(z()-.5))}));p=P.train(T,40,.2,m,p).at(-1)}return P.J(p)};let wo=0;for(let s=1;s<=40;s++)wo+=Math.abs(wob(s,'none')-end2(A[s-1]))>1e-9;t('x: runs that change when the last digit does',wo,wo===0);
 const n9=P.career(rng(9),15,20,40,.2,'none'),p9=P.career(rng(9),15,20,40,.2,'ppo');t('x: the run shown jumps up and falls back, the clipped one climbs',f([n9[1],n9.at(-1),p9[1],p9.at(-1)]),n9[1]>.8&&n9.at(-1)<.1&&p9.at(-1)>.6&&p9.every((y,i)=>!i||y>p9[i-1]-.05));
 const sol=Array.from({length:16},(_,i)=>(i+1)/20).filter(e=>P.career(rng(9),15,20,40,e,'ppo').at(-1)>.8);t('x: the challenge can be solved, but no value works for all six runs',f(sol)+' | '+[9,3,12,6,2,8].map(s=>Array.from({length:16},(_,i)=>(i+1)/20).filter(e=>P.career(rng(s),15,20,40,e,'ppo').at(-1)>.8).length).join(' '),sol.length>3&&!sol.includes(.2)&&Array.from({length:16},(_,i)=>(i+1)/20).every(e=>[9,3,12,6,2,8].some(s=>P.career(rng(s),15,20,40,e,'ppo').at(-1)<=.8)));
 t('x: products of 100 weights: 1.1 and 0.9',f([1.1**100,.9**100*1e5]),near(1.1**100,13800,25)&&near(.9**100*1e5,3,.4));t('x: quiz: effective sample size 1.71',f(16/9.375),near(16/9.375,1.71,.005));t('x: quiz: clipped terms',f([P.term(1.5,2,.2,'ppo'),P.term(1.5,-2,.2,'ppo')]),near(P.term(1.5,2,.2,'ppo'),2.4,1e-9)&&near(P.term(1.5,-2,.2,'ppo'),-3,1e-9));
 let w3=0;for(const e of[.1,.3])for(let r=.3;r<2;r+=.077)for(const a of[1,-1]){const g=Math.abs(P.term(r+1e-6,a,e,'ppo')-P.term(r-1e-6,a,e,'ppo'))>1e-9;w3+=g!==P.pushes(r,a,e,'ppo')}t('x: "still pushes" matches the slope of the clipped term',w3,w3===0)}
// ---- 2026 recording 10: l9-race ----
{const one=(s,method,K,eps=.2)=>[...R.learn(rng(s),{method,K,eps})],S=16,all=(m,K,e)=>Array.from({length:S},(_,i)=>one(i+1,m,K,e)),end=C=>C.reduce((a,c)=>a+c.at(-1).J/S,0),stuck=C=>C.filter(c=>c.at(-1).J<0).length;
 const a=all('plain',1),b=all('plain',20),b4=all('plain',40),c=all('clip',20),c4=all('clip',40),k=all('kl',20),h=all('trpo',1),h1=all('trpo',1,1);
 t('x2: end after 480 runs: PG1, PG20, clip, KL, TRPO',f([a,b,c,k,h].map(end)),end(a)<0&&[c,k,h].every(z=>end(z)>.5)&&end(b)<end(c));t('x2: stuck runs of 16: PG20, PG40, clip20, clip40, KL, TRPO, TRPO eps 1',[b,b4,c,c4,k,h,h1].map(stuck).join(' '),stuck(b)>=1&&stuck(b4)>=5&&stuck(c)+stuck(c4)+stuck(k)+stuck(h)===0&&stuck(h1)>=4);
 const q=(m,K,e)=>one(10,m,K,e),p=q('plain',20);t('x2: the run shown: K steps stuck for about 25 batches',f([p[1].J,p[23].J,p.at(-1).J]),p.slice(1,24).every(x=>x.J<-.6)&&p.at(-1).J<0);t('x2: same luck: PG1, clip, KL, TRPO',f([q('plain',1),q('clip',20),q('kl',20),q('trpo',1)].map(x=>x.at(-1).J)),q('plain',1).at(-1).J<0&&q('clip',20).at(-1).J>.4&&q('kl',20).at(-1).J>.5&&q('trpo',1).at(-1).J>.5);
 const lim=Array.from({length:20},(_,i)=>(i+5)/20).filter(e=>q('trpo',1,e).at(-1).J<.3);t('x2: TRPO breaks when eps is too large',f(lim),lim.length>0&&Math.min(...lim)>.5);const cs=[.3,.5].map(e=>q('clip',20,e).at(-1).J);t('x2: with this luck the clip gets stuck at 0.3 and 0.5',f(cs),cs.every(x=>x<0));
 t('x2: small limits keep the KL near eps^2/2',f([Math.max(...h.flat().map(x=>x.kl)),.02],3),Math.max(...h.flat().map(x=>x.kl))<.04)}
process.exit(ok?0:1);
