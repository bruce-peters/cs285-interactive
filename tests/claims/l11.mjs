// Checks the numbers and statements of the Lecture 11 demos and text by running the same algorithms the demos run.
import {readFileSync} from 'fs';
const rng=new Function(readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+';return rng')();
const D='../../js/demos/',[L,X,E,N,P,Z,W]=await Promise.all(['loop','exploit','edge','ens','plan','latent','step'].map(n=>import(D+`l11-${n}.sim.js`)));
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,Array.isArray(v)?v.join(' '):v)},f=(v,d=2)=>+v.toFixed(d),near=(a,b,e)=>Math.abs(a-b)<=e,CM=18.5;
// ---- clip 1 ----
{const go=(v,mpc,wide)=>{let D=L.collect(wide?400:80,wide?1.85:-.45,v/CM,rng(3));const o=[];for(let i=0;i<=6;i++){const m=L.fit(D),r=L.run(m,v/CM,{mpc});o.push({miss:r.miss,inside:L.err(m,D),along:L.err(m,r.D)});D=D.concat(L.run(m,v/CM,{mpc,u:rng(i+9)}).D)}return o},a=go(2.2,false,false),m=go(2.2,true,false),w=go(2.2,false,true),h=go(3,false,false),hm=go(3,true,false);
t('loop: first plan misses by 8.4 cm',f(a[0].miss,1),near(a[0].miss,8.4,.05));t('loop: model is good on its data and over 5 times worse along the plan',[f(a[0].inside),f(a[0].along)],a[0].along>5*a[0].inside);
t('loop: three added runs bring it below 0.2 cm, with the miss falling each time',a.slice(0,4).map(q=>f(q.miss)),a[3].miss<.2&&a[0].miss>a[1].miss&&a[1].miss>a[2].miss&&a[2].miss>a[3].miss);
t('loop: replanning works with the first model',f(m[0].miss),m[0].miss<.5);t('loop: 400 moves over the table give 2.4 cm',f(w[0].miss),near(w[0].miss,2.4,.05));
t('loop: challenge at 3 cm drag needs three runs',h.slice(0,4).map(q=>f(q.miss)),h[2].miss>1&&h[3].miss<1);t('loop: challenge, replanning needs none',f(hm[0].miss),hm[0].miss<1);
const d=L.collect(80,-.45,2.2/CM,rng(3));t('loop: random data never reaches the belt',f(Math.max(...d.map(q=>q[2][0]))),Math.max(...d.map(q=>q[2][0]))<-.4)}
// ---- clip 2 ----
{const NS=[12,16,20,30,50,100,200],av=d=>NS.map(n=>X.average(n,d,150,1,rng).got),s=av(4),b=av(12);
t('exploit: 12 tries, 5 numbers 0.62, 13 numbers 0.49',[f(s[0]),f(b[0])],near(s[0],.62,.006)&&near(b[0],.49,.006));t('exploit: 5 numbers stay flat',s.map(v=>f(v)),Math.max(...s)-Math.min(...s)<.04);
t('exploit: 13 numbers win with 200 tries',[f(b[6]),f(X.R(X.BEST))],b[6]>s[6]+.15&&b[6]>.8);t('exploit: lines cross between 20 and 50 tries',[f(b[2]-s[2]),f(b[4]-s[4])],b[2]<s[2]&&b[4]>s[4]);
const p=X.plan(X.fit(X.tries(12,rng(38)),12));t('exploit: the first example promises much and gets little',[f(p.a),f(p.said),f(p.got)],p.said>1.2&&p.got<.4);
const all=[2,3,4,5,6,7,8,9,10,11,12,13,14].map(d=>X.average(30,d,150,1,rng).got),k=all.indexOf(Math.max(...all))+3;t('exploit: challenge, best size at 30 tries lies between the two',[k,...all.map(v=>f(v))],k>5&&k<13);
const big=X.plan(X.fit(X.tries(200,rng(44)),12));t('exploit: 200 tries, 13 numbers find the peak',[f(big.a),f(big.got)],near(big.a,.45,.03))}
{const start=(s)=>{const u=rng(s);return[u,E.FIRST.map(a=>[a,E.slide(a,u)])]},run=(how,C,n)=>{const[u,D]=start(1),o=[];for(let i=0;i<=n;i++){const p=E.plan(E.fit(D),how,C),x=E.slide(p.a,u);o.push({gap:E.EDGE-p.mean,fall:p.fall,std:p.std,fell:x>=E.EDGE});D.push([p.a,x])}return o};
const m=run('mean',100,4),e=run('expected',100,5),z=run('expected',0,0),h=run('expected',300,8);t('edge: best guess: nearly half of the curve hangs over',f(m[0].fall),m[0].fall>.4&&m[0].fall<.5);t('edge: best guess: some of five pushes fall',m.filter(q=>q.fell).length,m.filter(q=>q.fell).length>=2);
t('edge: first shoves are under 20 cm',start(1)[1].map(q=>f(q[1],1)),start(1)[1].every(q=>q[1]<20));t('edge: expected reward backs off, then moves closer',e.map(q=>f(q.gap,1)),e[0].gap>8&&e[5].gap<e[0].gap-2.5&&e[5].std<e[0].std);t('edge: expected: no falls in five',e.slice(0,5).filter(q=>q.fell).length,!e.slice(0,5).some(q=>q.fell));
t('edge: price 0 aims closer than price 100, still short of the edge',[f(z[0].gap,1),f(e[0].gap,1)],z[0].gap<e[0].gap-1&&z[0].gap>3);t('edge: challenge at 300',[f(h[0].gap,1),f(h[8].gap,1)],h[0].gap>9&&h[8].gap<7&&h[8].gap>5);
let fm=0,fe=0;for(let s=1;s<=400;s++){fm+=E.rounds('mean',100,8,rng(s)).filter(q=>q.x>=E.EDGE).length/3200;fe+=E.rounds('expected',100,8,rng(s)).filter(q=>q.x>=E.EDGE).length/3200}t('edge: falls over 400 repeats, best guess against expected',[f(fm),f(fe,3)],fm>.35&&fe<.02);
const cdf=(await import(D+'l11-math.sim.js')).cdf;t('text: 3 spreads is 0.1%, 0.6 spreads is 27%',[f(1-cdf(3),4),f(1-cdf(.6),3)],near(1-cdf(3),.0013,.0002)&&near(1-cdf(.6),.274,.002));t('text: .08*45 and 2 cm give 4.12',f(Math.hypot(3.6,2)),near(Math.hypot(3.6,2),4.12,.01))}
// ---- clip 3 ----
{const make=(mode,n,sig=.1)=>{const u=rng(5),T=N.team(N.data(n,sig,rng(12)),mode,u);for(let k=0;k<600;k+=8)T.forEach(m=>N.train(m,8,u));return T},q=(T,x)=>{const s=N.split(T,x);return{...s,e:Math.abs(s.mean-N.TRUE(x))}},one=make('same',40).slice(0,1),b40=make('boot',40),b200=make('boot',200),b12=make('boot',12),s12=make('same',12),s200=make('same',200),show=s=>`${f(s.noise)}/${f(s.model)}/${f(s.e)}`;
t('ens: one network at the data: noise close to 0.10, small error',show(q(one,-.7)),near(q(one,-.7).noise,.1,.03)&&q(one,-.7).e<.08);t('ens: one network far right: small noise, large error',show(q(one,1)),q(one,1).noise<.12&&q(one,1).e>.3);
t('ens: eight agree at the data, split in the gap and on the right',[-.7,.35,-.15,1].map(x=>f(q(b40,x).model)),q(b40,-.7).model<.06&&q(b40,.35).model<.07&&q(b40,-.15).model>.2&&q(b40,1).model>.2);
t('ens: 200 pushes: at the data doubt small and noise stays',show(q(b200,-.7)),q(b200,-.7).model<=q(b40,-.7).model+.01&&near(q(b200,-.7).noise,.1,.02));t('ens: 200 pushes: far right still more wrong than the spread',show(q(b200,1)),q(b200,1).e>1.5*q(b200,1).model);
t('ens: 12 pushes: resampling spreads more in the gap and on the right',[-.15,1].map(x=>f(q(b12,x).model)+'>'+f(q(s12,x).model)),q(b12,-.15).model>1.3*q(s12,-.15).model&&q(b12,1).model>q(s12,1).model);
t('ens: 200 pushes: hardly any difference',[-.15,1].map(x=>f(q(b200,x).model)+' '+f(q(s200,x).model)),[-.15,1].every(x=>near(q(b200,x).model,q(s200,x).model,.08)))}
// ---- clip 4 ----
{const first=P.first(20,rng(4)),go=(k,s,c=8,D=first)=>{const M=P.team(D,k,rng,s),p=P.plan(M,rng,c),x=P.roll(P.truth,p.A);return{p,x,z:x.P.find(q=>q[0]>.8)?.[1],said:M.filter(m=>P.roll(m.at,p.A).hit).length}},a=go(1,3),b=go(8,3),c=go(8,3,1);
t('plan: data only at the left end',f(Math.max(...first.map(d=>d[0]))),Math.max(...first.map(d=>d[0]))<-.8);t('plan: one model goes for the gap and hits',[f(a.z),a.x.hit],a.x.hit&&Math.abs(a.z)<.5);t('plan: eight models go around and do not hit',[f(b.z),b.x.hit,b.said],!b.x.hit&&Math.abs(b.z)>.75&&b.said===0);
const n=go(8,3,8,P.learn(first,b.p.A,rng(21)));t('plan: after one added run the plan takes the gap, clear',[f(n.z),n.x.hit,f(n.x.miss*CM)],!n.x.hit&&Math.abs(n.z)<.2);t('plan: price 1 goes through the gap although three of eight say hit',[f(c.z),c.said],Math.abs(c.z)<.3&&c.said===3);
const h=[1,3,5,8,12].map(k=>{let q=0;for(let s=1;s<=30;s++)q+=go(k,s).x.hit;return q/30});t('plan: share of first runs that hit, for 1 3 5 8 12 models',h.map(v=>f(v)),h[0]>.7&&h[2]>.25&&h[3]<.25&&h[4]<.25)}
// ---- clip 5 ----
{const mk=mode=>{const u=rng(2),M=Z.make(mode,u);while(M.t<2600)Z.train(M,2,u,M.t<1800?.006:.002);const C=[];const v=rng(5);for(let i=0;i<200;i++)C.push(Z.code(M,Z.image([1.8*v()-.9,1.8*v()-.9])));const sd=j=>{const m=C.reduce((a,c)=>a+c[j],0)/200;return Math.sqrt(C.reduce((a,c)=>a+(c[j]-m)**2,0)/200)};return{M,e:k=>CM*Z.measure(M,k,rng),sd:Math.max(sd(0),sd(1))}},a=mk('all'),p=mk('pic'),d=mk('dyn');
t('latent: picture errors: both, pictures only, dynamics only',[a,p,d].map(q=>f(q.M.pic)),a.M.pic<.2&&p.M.pic<.2&&d.M.pic>3*a.M.pic);t('latent: six moves, error in cm',[a,p,d].map(q=>f(q.e(6))),a.e(6)<p.e(6)/1.5&&p.e(6)<d.e(6));t('latent: pictures only: errors grow over the moves',[f(p.e(1)),f(p.e(6))],p.e(6)>1.5*p.e(1));
t('latent: eight moves: both terms is best, 2 to 3 times the error at one move',[a.e(1),a.e(8),p.e(8),d.e(8)].map(v=>f(v)),a.e(8)<p.e(8)&&a.e(8)<d.e(8)&&a.e(8)/a.e(1)>2&&a.e(8)/a.e(1)<3);t('latent: dynamics only: codes shrink and dynamics error is near zero',[f(a.sd),f(d.sd),d.M.dyn.toFixed(6)],d.sd<a.sd/2&&d.M.dyn<1e-4)}
// ---- 2026 ----
{const av=(o,n=20)=>{const r=Array(W.ROUNDS+1).fill(0);let c=0;for(let s=1;s<=n;s++)W.rounds(o,W.ROUNDS,rng(s)).forEach((q,j)=>{r[j]+=q.real/n;if(j&&q.real<.3)c+=1/n});return{r,c,m:r.slice(1).reduce((a,b)=>a+b,0)/W.ROUNDS}},best=Math.max(...W.GRID.map(W.real)),free=av({rule:'free'}),one=W.rounds({rule:'free'},1,rng(1))[1];
t('step: without a limit, the first round tips the part',[f(one.at),f(one.real),f(one.said)],one.real<.3&&one.at>.7);const s=av({rule:'trust',eps:.25}),b=av({rule:'trust',eps:4}),m=av({rule:'trust',eps:1}),q=av({rule:'doubt',lam:1});
t('step: eps .25 is far from the top after 12 rounds',[f(s.r[12]),f(best)],s.r[12]<best-.08);t('step: eps 4 climbs in four rounds and tips more often',[f(b.r[4]),f(b.c),f(s.c),f(m.c)],b.r[4]>.63&&b.c>s.c&&b.c>m.c);
const R=W.rounds({rule:'trust',eps:1},8,rng(1));t('step: eps 1 climbs for eight rounds without tipping',R.map(v=>f(v.real)),R[8].real>.65&&R.every((v,i)=>!i||v.real>.3));
const good=[];for(let e=.25;e<=8;e+=.25){const a=av({rule:'trust',eps:e});if(a.m>=.6&&a.c<.2)good.push(e)}t('step: challenge has solutions, the start value .5 is none',good,good.length>0&&!good.includes(.5));t('step: pay for doubt reaches the top region',[f(q.r[12]),f(q.c)],q.r[12]>.65&&q.c<free.c)}
process.exit(ok?0:1);
