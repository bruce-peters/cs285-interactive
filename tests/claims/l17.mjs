// Checks that the numbers in the Lecture 17 demos, quizzes and text are what the simulations give.
import {readFileSync} from 'fs';
import * as L from '../../js/demos/l17-luck.sim.js';import * as G from '../../js/demos/l17-grid.sim.js';import * as C from '../../js/demos/l17-shrink.sim.js';
const read=f=>readFileSync(new URL('../../js/'+f,import.meta.url),'utf8');
const rng=new Function(read('stage.js').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+';return rng')();
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,v)},near=(a,b,e)=>Math.abs(a-b)<=e,f=(v,d=2)=>[v].flat().map(x=>x.toFixed(d)).join(' ');

// ---- clip 1: l17-luck ----
{const m=L.miss,h=L.hoeffding;t('1: 20 picks miss 47%, 100 picks 4%, bound 27%',f([m(20,.1,.7),m(100,.1,.7),h(100,.1)],3),near(m(20,.1,.7),.47,.006)&&near(m(100,.1,.7),.04,.005)&&near(h(100,.1),.27,.005));
 t('1: bound is about 7 times the real share',f(h(100,.1)/m(100,.1,.7)),near(h(100,.1)/m(100,.1,.7),7,.6));t('1: eps 0.05: 33% miss, bound 121%',f([m(100,.05,.7),h(100,.05)],3),near(m(100,.05,.7),.33,.005)&&near(h(100,.05),1.21,.005));
 t('1: four times the picks for half the error: same bound',f([h(100,.1),h(400,.05)],4),near(h(100,.1),h(400,.05),1e-12));t('1: rate 95% almost never misses',f(m(100,.1,.95),4),m(100,.1,.95)<.003);
 let bad=0;for(const n of[10,50,200,500])for(const e of[.02,.05,.1,.2])for(let p=.05;p<1;p+=.1)if(m(n,e,p)>h(n,e))bad++;t('1: the bound always holds',bad,bad===0);
 const n=Array.from({length:100},(_,i)=>(i+1)*10).find(n=>m(n,.05,.5)<=.05);t('1: smallest n for the challenge, and the bound',n+' '+L.needed(.05,.05),n>=380&&n<=460&&L.needed(.05,.05)===738);
 const u=rng(2);let k=0;for(let i=0;i<20000;i++)k+=Math.abs(L.measure(u,20,.7)-.7)>=.1-1e-12;t('1: simulated tests agree',f(k/20000,3),near(k/20000,m(20,.1,.7),.015));
 {const row=(S,N,d)=>Math.sqrt(S)*(1/Math.sqrt(N)+Math.sqrt(Math.log(1/d)/N)),c=d=>(1+Math.sqrt(Math.log(1/d)))/Math.sqrt(Math.log(1/d));t('1: 400 tries miss at most 0.07%; 5% to 1% risk costs 1.4 times',f([100*h(400,.1),Math.log(200)/Math.log(40)],3),near(100*h(400,.1),.07,.005)&&near(Math.log(200)/Math.log(40),1.4,.05));
 t('1: counts: 1.64 with 100 tries, 0.16 with 10,000; c below 2 for risk under 36%',f([row(36,100,.05),row(36,1e4,.05),c(.36),c(.38)]),near(row(36,100,.05),1.64,.005)&&near(row(36,1e4,.05),.16,.005)&&c(.36)<2&&c(.05)<2&&c(.38)>2);
 const a=Math.log(20),b=Math.log(144/.05);t('1: union bound over 144 rows: log 3.0 to 8.0, error 1.6 times',f([a,b,Math.sqrt(b/a),row(36,100,.05/144)/row(36,100,.05)]),near(a,3,.01)&&near(b,8,.05)&&near(Math.sqrt(b/a),1.6,.05)&&near(row(36,100,.05/144)/row(36,100,.05),1.4,.15));
 t('1: bound 14.4 for a count error of 0.16; 2: reward off by 0.27; new error 0.05 settles at 1',f([.9/.01*.16,2*Math.sqrt(Math.log(40)/200),.05/.05]),near(.9/.01*.16,14.4,1e-9)&&near(2*Math.sqrt(Math.log(40)/200),.27,.005))}
 t('1: quiz: 185 picks, 738 readings',[L.needed(.1,.05),Math.ceil(200*Math.log(40))].join(' '),L.needed(.1,.05)===185&&Math.ceil(200*Math.log(40))===738);
 let tail=0;for(const k of[19,20])tail+=L.pmf(20,k,.8);t('1: a gripper with 80% gets 19 or more of 20 in about 7% of demos',f(tail,3),near(tail,.07,.005));t('1: 0.02 per step becomes 0.38',f(.95/.05*.02),near(.95/.05*.02,.38,1e-9))}
// ---- clip 1: l17-model ----
{const NS=[1,3,10,30,100,300,1000],SEEDS=[11,1,2,27,24,18],mod=s=>{const u=rng(s*7+1);return NS.map(N=>G.model(u,N))},M=mod(11);let bad=0,worst=0;const ratio=[];
 for(const s of SEEDS){const Ms=mod(s);for(const g of[.5,.9,.95,.98])Ms.forEach((T,i)=>{const r=G.compare(T,g);if(r.worst>r.b1+1e-9||r.b1>r.b2+1e-9)bad++;ratio.push(r.b1/r.worst);
  const Pp=T.map((row,a)=>row.map(p=>p)),e=r.err;/* the lemma: err = gamma * (I - gamma Phat^pi)^-1 (P - Phat) V */const n=G.S,one=r.one,B=T.map((row,x)=>Array.from(row[G.PI[x]],(p,y)=>(x===y)-g*p)),w=G.solve(B,one.map((o,x)=>o[G.PI[x]]));for(let x=0;x<n;x++)for(let a=0;a<G.A;a++)worst=Math.max(worst,Math.abs(e[x][a]-g*(one[x][a]+g*G.dot(T[x][a],w))))})}
 t('1b: simulation lemma holds exactly',worst.toExponential(1),worst<1e-9);t('1b: error <= first bound <= second bound, for every data set',bad,bad===0);
 const a=G.compare(M[1],.9),b=G.compare(M[1],.97),c=G.compare(M[5],.9);t('1b: N=3: one step and values, gamma 0.9 then 0.97',f([a.step,a.worst,b.step,b.worst]),near(b.worst/a.worst,4,.5)&&near(b.step/a.step,1,.1));t('1b: N=300: about a tenth',f([c.step/a.step,c.worst/a.worst]),near(c.step/a.step,.1,.06)&&near(c.worst/a.worst,.1,.06)&&near(a.worst,1.02,.005)&&near(c.worst,.11,.005));
 t('1b: bound before data is 119, above the largest possible 10',f(G.b3(300,.9),1),near(G.b3(300,.9),119.2,.1));
 const R=M.map(T=>G.compare(T,.95)),i=R.findIndex(r=>r.b1<1);t('1b: challenge: first N with bound below 1, real error, first N with real error below 1',[NS[i],f(R[i].worst),NS[R.findIndex((r,j)=>R.slice(j).every(q=>q.worst<1))]].join(' '),i>1&&R.slice(i).every(r=>r.b1<1)&&R[i-1].worst<1);
 const V=G.evaluate(G.P,.9);let res=0;V.forEach((v,s)=>res=Math.max(res,Math.abs(v-G.reward(s)-.9*G.dot(G.P[s][G.PI[s]],V))));t('1b: values solve the Bellman equation',res.toExponential(1),res<1e-12);
 // the count inequality with a union bound: how often is any row off by more than promised?
 let over=0;for(let s=1;s<=200;s++){const T=G.model(rng(s+50),200);if(Math.max(...G.P.flatMap((r,x)=>r.map((p,a)=>G.l1(p,T[x][a]))))>G.before(200))over++}t('1b: count bound broken in 200 data sets',over,over<=10)}
// ---- clip 2: l17-fqi ----
{const it=(T,b,g)=>G.iterate(T,b,g,60),a=it(G.P,1,.9),s10=it(G.model(rng(11),10),1,.9),b2=it(G.P,2,.9),b95=it(G.P,2,.95),s300=it(G.model(rng(11),300),1,.9),b2s=it(G.model(rng(11),300),2,.9);
 let bad=0;for(const R of[a,s10,b2,b95,s300,b2s])R.forEach(r=>{if(r.err>r.bound+1e-9)bad++});t('2: measured error never above the bound',bad,bad===0);t('2: exact table after 40 rounds',f(a[40].err,3),near(a[40].err,.02,.01));
 t('2: 10 samples: new error, final error, bound',f([s10[60].eps,s10[60].err,s10[60].bound]),near(s10[60].eps,.17,.005)&&near(s10[60].err,.47,.005)&&near(s10[60].bound,1.7,.05));t('2: 2 x 2 blocks: error, bound, at 0.9 and 0.95',f([b2[60].err,b2[60].bound,b95[60].err,b95[60].bound]),b95[60].bound>1.7*b2[60].bound&&b95[60].err>1.6*b2[60].err&&b95[60].bound>4*b95[60].err);
 t('2: challenge: only table with 300 samples is below 0.1',f([s300[60].err,b2s[60].err,s10[60].err]),s300[60].err<.1&&b2s[60].err>.5&&s10[60].err>.1);
 const Y=G.backup(G.P,G.star(.9),.9),F=G.fit(Y,2),u=rng(1);let better=0;for(let i=0;i<300;i++){const Z=F.map((r,s)=>r.map((v,x)=>v));const k=G.block(Math.floor(u()*36),2),x=Math.floor(u()*4),d=.2*(u()-.5);Z.forEach((r,s)=>{if(G.block(s,2)===k)r[x]+=d});if(G.gap(Z,Y)<G.gap(F,Y)-1e-12)better++}t('2: the block fit is the closest one in the max norm',better,better===0);
 t('2: quiz: 2.5, 4.24',f([.05/.02,.1+.9*(.1+.9*5)]),near(.05/.02,2.5,1e-9)&&near(.1+.9*(.1+.9*5),4.24,1e-9))}
// ---- 2026 recording 20: l17-shrink ----
{const u=rng(1),R=C.roll(C.guess(u,.9),C.guess(u,.9),.9,60);t('x: first gap 7.21, then 5.20',f([R[0].max,R[1].max]),near(R[0].max,7.21,.005)&&near(R[1].max,5.2,.005));t('x: after 40 backups almost equal',f(R[40].max),R[40].max<.05);
 let bad=0;for(let s=1;s<=50;s++)for(const g of[.5,.9,.95]){const v=rng(s),Q=C.roll(C.guess(v,g),C.guess(v,g),g,30);for(let k=1;k<=30;k++)if(Q[k].max>g*Q[k-1].max+1e-12)bad++}t('x: the largest gap always shrinks by gamma or more',bad,bad===0);
 const Z=C.roll(Array(10).fill(0),C.star(.9),.9,60);t('x: from zeros it shrinks by exactly 0.9',f([1,5,20].map(k=>Z[k].max/Z[k-1].max),4),[1,5,20,40].every(k=>near(Z[k].max/Z[k-1].max,.9,1e-6)));
 const V=C.star(.9),W=V.slice();W[4]+=3;const O=C.roll(W,V,.9,3),off=O[1].V.filter((v,i)=>Math.abs(v-O[1].U[i])>1e-9).length;t('x: one wrong cell: gap 2.70, 3 cells off, squares 3.00 to 3.54',f([O[1].max,O[0].l2,O[1].l2])+' '+off,near(O[1].max,2.7,1e-9)&&off===3&&near(O[1].l2,3.54,.005));
 const E=C.roll(Array(10).fill(0),C.star(.8),.8,60),k1=E.findIndex(r=>r.max<.01*E[0].max);t('x: 21 backups at 0.8; 44, 90, 459 at 0.9, 0.95, 0.99',[k1,...[.9,.95,.99].map(g=>Math.ceil(Math.log(.01)/Math.log(g)))].join(' '),k1===21&&Math.ceil(Math.log(.01)/Math.log(.9))===44&&Math.ceil(Math.log(.01)/Math.log(.95))===90&&Math.ceil(Math.log(.01)/Math.log(.99))===459);
 t('x: last change 0.002 leaves at most 0.198',f(.002*.99/.01,3),near(.002*.99/.01,.198,1e-9))}
process.exit(ok?0:1);
