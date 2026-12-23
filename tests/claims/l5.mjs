// Checks that the numbers in the Lecture 5 demos, quizzes and text are what the simulations give.
import {readFileSync} from 'fs';
import * as P from '../../js/demos/l5-place.sim.js';import * as O from '../../js/demos/l5-offset.sim.js';import * as R from '../../js/demos/l5-reach.sim.js';
import * as W from '../../js/demos/l5-weights.sim.js';import * as B from '../../js/demos/l5-bins.sim.js';import * as G from '../../js/demos/l5-ridge.sim.js';import * as L from '../../js/demos/l5-luck.sim.js';
const read=f=>readFileSync(new URL('../../js/'+f,import.meta.url),'utf8');
const rng=new Function(read('stage.js').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+';return rng')();
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,v)},near=(a,b,e)=>Math.abs(a-b)<=e,f=(v,d=2)=>[v].flat().map(x=>x.toFixed(d)).join(' ');
const med=a=>a.sort((x,y)=>x-y)[a.length>>1],ang=(a,b)=>Math.acos(Math.max(-1,Math.min(1,(a[0]*b[0]+a[1]*b[1])/Math.hypot(...a)/Math.hypot(...b))))*180/Math.PI;

// ---- clip 1: l5-place ----
{const T=P.truth(P.START,.5,'near'),err=N=>med(Array.from({length:600},(_,i)=>ang(P.gradient(P.batch(P.START,.5,N,rng(i+1),'near'),P.START,.5),T.g)));
 const h=1e-3,J=m=>P.truth(m,.5,'near').J,m=P.START,fd=[(J([m[0]+h,m[1]])-J([m[0]-h,m[1]]))/2/h,(J([m[0],m[1]+h])-J([m[0],m[1]-h]))/2/h];
 t('1: exact gradient is the slope of J',f(T.g,4)+' vs '+f(fd,4),near(T.g[0],fd[0],1e-3)&&near(T.g[1],fd[1],1e-3));
 const e5=err(5),e200=err(200);t('1: 5 runs, typically about 30 degrees off',f(e5,0),near(e5,31,4));t('1: 200 runs agree',f(e200,1),e200<7);
 const at=(m,s,N,kind,sd,n)=>P.gradient(P.batch(m,s,N,rng(sd*97+n),kind),m,s),c=(v,a)=>Math.max(-a,Math.min(a,v)),go=(m,s,N,kind,sd,K)=>{const X=[[...m]];for(let n=0;n<K;n++){const g=at(X.at(-1),s,N,kind,sd,n);X.push([c(X.at(-1)[0]+g[0],1.7),c(X.at(-1)[1]+g[1],1.1)])}return X};
 const a=go(P.START,.5,20,'near',3,20),j=a.map(m=>P.truth(m,.5,'near').J);t('1: 20 steps climb',f([j[0],j.at(-1)]),j.at(-1)>.65&&j[0]<.2);
 const d=m=>Math.hypot(m[0]-P.TRAY[0],m[1]-P.TRAY[1]),b=go([.35,.15],.5,60,'hit',5,20);t('1: 0 or 1 reward still points to the tray',f(b.map(d).filter((_,i)=>i%10==0)),d(b.at(-1))<d(b[0])*.6&&ang(at([.35,.15],.5,60,'hit',5,0),P.truth([.35,.15],.5,'hit').g)<45);
 let z=0;for(let i=0;i<300;i++)z+=P.average(P.batch(P.START,.3,20,rng(i+9),'hit'))===0;t('1: far start, narrow policy: every run scores 0',z+' of 300',z>=299);
 let s=0;for(let i=1;i<=20;i++)for(const w of[.7])s+=go(P.START,w,100,'hit',i,60).some(m=>d(m)<P.HIT*.6);t('1: the challenge can be solved',s+' of 20 with width .7',s>=16);
 const g=a=>(a-1)/.25;t('1: worked example',f((g(1.5)*2+g(.75)*1)/2),near((g(1.5)*2+g(.75))/2,1.5,1e-9))}

// ---- clip 2: l5-offset ----
{const st=c=>O.step(O.gradient(O.TRIO,c,false)),a=st(0),b=st(3),c=st(-.9),w=k=>O.TRIO.map(x=>O.weight(x,k,false));
 t('2: trio at c=0, bad run negative, good runs positive, mean moves right',f(w(0))+' | '+f([a.m,a.s]),w(0)[0]<0&&w(0)[1]>0&&w(0)[2]>0&&a.m>.1);
 t('2: +3 makes all weights positive and widens the policy',f(w(3))+' | '+f([b.m,b.s]),w(3).every(v=>v>0)&&b.s>O.START.s*1.3&&b.s>a.s*1.3);
 t('2: c=-.9, best run about 0, bad run decides, policy moves away from it',f(w(-.9))+' | '+f([c.m,c.s]),near(w(-.9)[2],0,.05)&&w(-.9)[0]<-1.5&&c.m>0);
 const wrong=(N,k,n=6000)=>{const u=rng(5);let q=0;for(let i=0;i<n;i++)q+=O.gradient(O.draw(N,u),k,false)[0]<0;return q/n};
 t('2: same average for every c',f([0,3,-.9].map(k=>O.exact(k,false).mean),3),near(O.exact(0,false).mean,O.exact(3,false).mean,1e-3)&&near(O.exact(0,false).mean,O.exact(-.9,false).mean,1e-3));
 const w0=wrong(10,0),w3=wrong(10,3);t('2: 10 runs, c=0 nearly always right, c=3 about 1 in 4 wrong',f([w0,w3],3),w0<.02&&near(w3,.26,.04));
 t('2: weight 1 gives no direction',f(O.exact(0,true).mean,3),near(O.exact(0,true).mean,0,1e-3));
 const n=[40,50,60,70,80].find(N=>wrong(N,3)<.05);t('2: c=3 needs about 20 times the runs of c=0 (3 runs)',[n,f(wrong(3,0),3)],n>=50&&n<=75&&wrong(3,0)<.05)}

// ---- clip 3: l5-reach ----
{const src=read('demos/l5-reach.js'),take=(a,b)=>src.slice(src.indexOf(a),src.indexOf(b)),{pool,inside,add}=new Function('rng','S','const{S0,GOAL,W0,rollout,credit,grad,meanCredit}=S;const T=20,RUNS=5000;'+take('const add=','// Two gradients')+take('function pool','let first=null')+'return{pool,inside,add}')(rng,R);
 const q=pool(R.W0,1),v=q.all.var(0),L=Math.hypot(...q.true),nz=(k,b,N)=>Math.sqrt(q[k].var(b)/N)/L;
 t('3: reward-to-go leaves 30% of the variance, with a baseline 0.2%',f([q.go.var(0)/v,q.go.var(1)/v],4),near(q.go.var(0)/v,.3,.015)&&near(q.go.var(1)/v,.002,.0006));
 t('3: same average gradient',f(q.all.mean(1),1)+' | '+f(q.go.mean(1),1)+' | '+f(q.go.mean(0),1),Math.hypot(q.all.mean(1)[0]-q.true[0],q.all.mean(1)[1]-q.true[1])<2);
 t('3: twice the average is as bad as none',f([q.go.var(2)/q.go.var(0),q.all.var(2)/v]),near(q.go.var(2)/q.go.var(0),1,.05)&&near(q.all.var(2)/v,1,.05));
 let bb=0;for(let b=0;b<=2;b+=.01)if(q.go.var(b)<q.go.var(bb))bb=b;t('3: the best baseline is almost the average',f(bb),near(bb,1,.03));
 t('3: dots land all over the table with 20 runs, no tricks',f(nz('all',0,20),1),nz('all',0,20)>5);
 const need=Math.ceil((nz('all',0,1))**2);t('3: no tricks needs this many runs for noise under the gradient, within the slider; 5 are enough with both',[need,f(nz('go',1,5))],need>500&&need<1000&&nz('go',1,5)<1);
 const AL=.02,run=(k,b,s0,s1)=>{let w=[...R.W0],Q=q,len=0;for(let n=0;n<15;n++){const u=rng(s0+n);let g=[0,0];for(let i=0;i<20;i++){const j=Math.floor(u()*5000);g[0]+=(Q[k].A[j][0]-b*Q[k].B[j][0])/20;g[1]+=(Q[k].A[j][1]-b*Q[k].B[j][1])/20}const o=w;w=inside(add(w,g,AL));len+=Math.hypot(w[0]-o[0],w[1]-o[1]);Q=pool(w,s1+n)}return{w,J:Q.J,len}};
 const A=run('go',1,900,3),Z=run('all',0,701,61);t('3: with both tricks w ends a bit past the goal, by a short path',f(A.w)+' J '+f(A.J,1)+' path '+f(A.len,1),A.w[0]>R.GOAL[0]&&A.J>-11.8);t('3: with none it jumps around and ends worse',f(Z.w)+' J '+f(Z.J,1)+' path '+f(Z.len,1),Z.J<A.J-1&&Z.len>2*A.len);
 // quiz: two outcomes
 const O2=[[.75,1,4],[.25,-3,0]],E=h=>O2.reduce((a,[p,g,r])=>a+p*h(g,r),0),bs=E((g,r)=>g*g*r)/E(g=>g*g);t('3: quiz, best baseline 1, average reward 3, no noise left',[bs,E((g,r)=>r),E(g=>g)],bs===1&&E((g,r)=>r)===3&&E(g=>g)===0&&O2.every(([,g,r])=>g*(r-bs)===3))}

// ---- clip 4: l5-weights ----
{const C=d=>W.curve(d,rng(12)),u=(d,T,m)=>W.useful(C(d),T,m),b=W.batch(.5,20,'all',rng(8)),one=W.batch(.5,1,'all',rng(8)),many=W.curve(.5,rng(5),40,600);
 t('4: one step, all runs still count',f([u(.5,1,'all'),100*Math.max(...one.share)],0),u(.5,1,'all')>75&&Math.max(...one.share)<.05);
 t('4: 20 steps, one run holds about a third, worth about 10 (shown, and over many batches)',f([100*Math.max(...b.share),u(.5,20,'all'),many[19]],1),near(Math.max(...b.share),.34,.05)&&near(u(.5,20,'all'),10,1)&&near(many[19],10,1));
 t('4: up to step t about 25 instead of 10; one step 78',f([u(.5,20,'upto'),W.useful(many,20,'upto'),u(.5,20,'one')],1),near(u(.5,20,'upto'),25,2)&&near(W.useful(many,20,'upto'),25,1)&&near(u(.5,20,'one'),78,1.5));
 const x=rng(3);let m1=0,m2=0;for(let i=0;i<4e5;i++){let s=0;for(let k=0;k<10;k++)s+=.2*x.normal()-.02;m1+=Math.exp(s)/4e5;m2+=Math.exp(2*s)/4e5}t('4: weights average 1, and E[w^2]=exp(T d^2)',f([m1,m2,Math.exp(.4)],3),near(m1,1,.01)&&near(m2,Math.exp(.4),.03));
 t('4: challenge, 40 steps: a shift of 0.10 works, 0.15 does not',f([u(.1,40,'all'),u(.15,40,'all')],0),u(.1,40,'all')>=50&&u(.15,40,'all')<50);
 t('4: text, d=.3: 41% at T=10, about 1% at T=50',f([100*W.fraction(.3,10),100*W.fraction(.3,50)],1),near(W.fraction(.3,10),.41,.005)&&near(W.fraction(.3,50),.011,.002));
 t('4: quiz numbers',f([1.1**20,1000*W.fraction(.2,25)]),near(1.1**20,6.73,.01)&&near(1000*W.fraction(.2,25),368,1))}

// ---- clip 5: l5-bins ----
{const set=(N,e,nrm)=>Array.from({length:12},(_,s)=>B.train(N,10**e,nrm,rng(1+s*31))),cnt=S=>{const k=S.map(B.settled);return[k.filter(v=>v===B.BEST).length,k.filter(v=>v>=0&&v!==B.BEST).length]};
 const a=set(30,.3,false),b=set(4,1,false),c=set(30,-.5,false),d=set(30,-.5,true);
 t('5: 30 picks, rate 2: all 12 settle on the best bin',cnt(a),cnt(a)[0]===12);t('5: 4 picks, rate 10: some lock onto a worse bin',cnt(b),cnt(b)[1]>=3);
 const bad=b.find(r=>{const k=B.settled(r);return k>=0&&k!==B.BEST});t('5: and the loss of such a run still goes to 0',f([bad[0].L,bad.at(-1).L],3)+' success '+f(bad.at(-1).J),bad.at(-1).L<.02&&bad.at(-1).J<.65);
 t('5: rate 0.32 raw: none settled',cnt(c),cnt(c).join()==='0,0');t('5: rate 0.32 normalised: all 12',cnt(d),cnt(d)[0]===12);
 const s=[-.2,-.1,0,.1,.2,.3].filter(e=>cnt(set(4,e,true))[0]===12);t('5: the challenge can be solved with 4 picks, at these rates',s.map(e=>(10**e).toFixed(2)),s.length>=2);
 const u=rng(2),th=[.3,-.2,.5,0,.1],q=B.batch(B.softmax(th),50,u),w=B.weights(q,true),h=1e-5,num=th.map((_,k)=>{const n=x=>{const y=[...th];y[k]+=x;return B.loss(q,w,B.softmax(y))};return(n(h)-n(-h))/2/h}),st=B.descend(th,q,w,1);t('5: the step is minus the slope of the loss',f(num,4),num.every((v,k)=>near(th[k]-st[k],v,1e-6)));
 t('5: spread of 10 tries 16 points, of 50 tries 7',f([100*Math.sqrt(.25/10),100*Math.sqrt(.25/50),Math.sqrt(4000/50)],1),true)}

// ---- clip 6: l5-ridge ----
{const run=(k,s,n)=>G.climb(k,s,n,n?G.KL:G.PLAIN,60),kls=T=>T.slice(1).map((q,i)=>G.kl(...T[i],...q)),p=run(-1.7,.45,false),n=run(-1.7,.45,true);
 const wall=p.findIndex(q=>q[1]<=.0201);t('6: plain hits the back wall with k near -1.5',[wall,f(p[wall])],near(p[wall][0],-1.5,.06)&&near(p.at(-1)[0],-1.46,.02));
 t('6: natural reaches the best gain',f(n.at(-1),3)+' best '+f(G.BESTK,3),near(n.at(-1)[0],G.BESTK,.005));t('6: largest KL, plain and natural',f([Math.max(...kls(p)),Math.max(...kls(n))],3),Math.max(...kls(p))>.2&&Math.max(...kls(n))<.0106);
 const P2=run(-.25,.45,false),N2=run(-.25,.45,true);t('6: other side: same',f([P2.at(-1)[0],N2.at(-1)[0]]),Math.abs(P2.at(-1)[0]-G.BESTK)>.2&&near(N2.at(-1)[0],G.BESTK,.005));
 let far=0;for(let k=-1.8;k<-.19;k+=.05)for(const s of[.1,.3,.45,.6]){const e=run(k,s,false).at(-1)[0];if(Math.abs(e-G.BESTK)<.05)far=Math.max(far,Math.abs(k-G.BESTK))}t('6: plain only succeeds from a gain that was almost right (largest start error)',f(far),far>0&&far<.3);
 t('6: a step of .02 in sigma: small at .5, large at .04',f([G.kl(-1.7,.5,-1.7,.48),G.kl(-1.7,.04,-1.7,.02)],4),G.kl(-1.7,.04,-1.7,.02)>100*G.kl(-1.7,.5,-1.7,.48));
 const h=1e-5;t('6: exact gradient is the slope of J',f(G.grad(-1.2,.3),4),near(G.grad(-1.2,.3)[0],(G.J(-1.2+h,.3)-G.J(-1.2-h,.3))/2/h,1e-4)&&near(G.grad(-1.2,.3)[1],(G.J(-1.2,.3+h)-G.J(-1.2,.3-h))/2/h,1e-4));
 let inside=true;for(let k=-1.7;k<-.2;k+=.1)for(const s of[.05,.17,.29,.41,.53]){const m=G.move(k,s,true,G.KL);inside&&=m[0]*(G.BESTK-k)>-1e-9}t('6: natural arrows lead toward the best gain everywhere','',inside);
 const u=rng(4);let x=0,j=0;for(let i=0;i<4e5;i++){const a=-1.2*x+.3*u.normal();j-=(x*x+a*a)/4e5;x+=a+G.PUSH*u.normal()}t('6: J matches a simulation',f([j,G.J(-1.2,.3)],3),near(j,G.J(-1.2,.3),.004))}

// ---- 2026 page: l5-luck ----
{const avg=(s,m,k)=>2*L.WIN[s][m]-1-L.base(k,s);t('x: bad choice, easy start +0.60; good choice, hard start -0.60',f([avg('easy','bad','none'),avg('hard','good','none')]),near(avg('easy','bad','none'),.6,1e-9)&&near(avg('hard','good','none'),-.6,1e-9));
 t('x: averages 0.31, 0.78, -0.78',f([L.MEAN,L.VALUE.easy,L.VALUE.hard]),near(L.MEAN,.31,.005)&&near(L.VALUE.easy,.78,1e-9)&&near(L.VALUE.hard,-.78,1e-9));
 t('x: per start, good +0.18 and bad -0.18 in both groups',f(['easy','hard'].flatMap(s=>['good','bad'].map(m=>avg(s,m,'start')))),['easy','hard'].every(s=>near(avg(s,'good','start'),.18,1e-9)&&near(avg(s,'bad','start'),-.18,1e-9)));
 const w=(k,N)=>L.wrongWay(k,N,rng(5),1500);t('x: one average helps a little, per start helps a lot (20 runs)',f(['none','one','start'].map(k=>w(k,20)),3),w('one',20)<=w('none',20)&&w('start',20)<.5*w('one',20));
 const need=k=>{for(let N=10;N<=200;N+=5)if(w(k,N)<.02)return N};t('x: runs needed for under 2% wrong, none and per start',[need('none'),need('start')],need('none')>100&&need('none')<=170&&need('start')<=50);
 const s=L.stats('start',2e5,rng(3));t('x: exact noise formula matches',f([s.sd,L.noise('start',1)],3),near(s.sd,L.noise('start',1),.004))}
process.exit(ok?0:1);
