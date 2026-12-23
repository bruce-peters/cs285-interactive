// Checks the numbers and statements of the Lecture 10 demos and text by running the same algorithms the demos run.
import {readFileSync} from 'fs';
const rng=new Function(readFileSync(new URL('../../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+';return rng')();
const D='../../js/demos/',[L,CE,M,S,Q,H,W,P,X]=await Promise.all(['loop','cem','mcts','shoot','lqr','hold','swing','mpc','math'].map(n=>import(D+`l10-${n}.sim.js`)));
let ok=true;const t=(n,v,b)=>{ok&&=!!b;console.log(b?'ok  ':'FAIL',n,Array.isArray(v)?v.join(' '):v)},near=(a,b,e)=>Math.abs(a-b)<=e,f=(v,d=2)=>+v.toFixed(d);
// ---- clip 1 ----
{const R=(k,s,b,n=1500)=>L.rates(k,s,b,rng,n),r=L.LOOKS.map(k=>R(k,.03,0));
t('loop: perfect world, one look arrives',R(1,0,0,5).ok,R(1,0,0,5).ok===1);
t('loop: with noise most open-loop runs miss',f(r[0].ok),r[0].ok<.5);t('loop: look every move, nearly all arrive',f(r[8].ok),r[8].ok>.97);t('loop: 6 looks is in between',f(r[4].ok),r[4].ok>r[0].ok+.2&&r[4].ok<r[8].ok-.05);
t('loop: bend 4 deg, open loop misses, 3 looks (two extra) arrive',[1,2,3].map(k=>R(k,0,4,3).ok),R(1,0,4,3).ok===0&&R(3,0,4,3).ok===1);
const c=L.LOOKS.map(k=>R(k,.04,0,4000).ok);t('loop: challenge answer is 18 looks',c.map(v=>f(v)),c[7]>=.9&&c[6]<.86);
t('loop: noise .03 is about half a centimeter',f(.03*L.CM),near(.03*L.CM,.55,.02))}
// ---- clip 2: CEM ----
{const go=(T,N,Me,k=12,seed=3)=>CE.cem({T,N,M:Me,rounds:12,rng,seed})[k-1],sh=(T,N,k=12)=>CE.shoot({T,N,rounds:12,rng,seed:53})[k-1].best;
t('cem: 1 via point, round 3 is near the best cost 12',f(go(1,100,10,3).c),go(1,100,10,3).c<12.5);
t('cem: 8 via points, CEM beats random shooting',[f(go(8,100,10).c),f(sh(8,100))],go(8,100,10).c<18&&sh(8,100)>30);
const a=go(8,100,2,5),b=go(8,100,2,12);t('cem: 2 elites collapse, more rounds do not help',[f(a.c),f(b.c),f(Math.max(...b.sd),4)],b.c>40&&a.c-b.c<4&&Math.max(...b.sd)<.01);
t('cem: raising M helps',[4,10,20].map(m=>f(go(8,100,m).c)),[4,10,20].every(m=>go(8,100,m).c<25));
t('cem: challenge solvable, start value is not a solution',[f(go(12,60,4).c),f(go(12,200,20).c)],go(12,60,4).c>40&&go(12,200,20).c<25);
t('cem: after round 1 the mean path touches a mug',CE.touches(go(1,100,10,1).mu),CE.touches(go(1,100,10,1).mu));
const free=(Math.hypot(CE.GOAL[0]-CE.START[0],CE.GOAL[1]-CE.START[1]))**2;t('cem: best cost without mugs is about 12',f(free),near(free,12,.5));
const straight=Math.hypot(CE.GOAL[0]-CE.START[0],CE.GOAL[1]-CE.START[1]),line=Array.from({length:12},(_,i)=>[0,1].map(j=>CE.START[j]+(CE.GOAL[j]-CE.START[j])*(i+1)/13)).flat();console.log('     straight path length',f(straight),'cost of a straight plan with mugs in the way',f(CE.cost(line)));
let w=0;for(let s=1;s<=30;s++)w+=go(8,100,10,12,s).c<CE.shoot({T:8,N:100,rounds:12,rng,seed:s+100})[11].best;t('cem: beats random shooting for nearly every seed',w+'/30',w>=27)}
// ---- clip 2: tree search ----
{const F=M.parts(rng,237),E=M.endings(F),top=Math.max(...E),g=(C,n,s=1)=>M.search(E,C,n,rng,s);
t('mcts: 256 endings, best 41, exactly 3 of them',[E.length,top,E.filter(e=>e===41).length],E.length===256&&top===41&&E.filter(e=>e===41).length===3);
t('mcts: first two simulations score 25 (left) and 24 (right)',g(2,2).log.map(l=>l.R+':'+l.path[1]),g(2,2).log[0].R===25&&g(2,2).log[1].R===24&&g(2,2).log[0].path[1]===2);
const a=g(2,60);t('mcts: C=2, 60 sims: right branch, finds 41 with few endings',[a.N[2],a.N[3],a.best],a.N[3]>45&&a.N[2]>=3&&a.best===41&&new Set(a.log.map(l=>l.end)).size<60);
t('mcts: C=0 drops the right branch after 2 visits, stuck at 25',[g(0,60).N[3],g(0,60).best,g(0,150).best],g(0,60).N[3]===2&&g(0,150).best===25);
{const l=g(0,4).log;t('mcts: C=0, the second run of the right branch scores 18 and its average falls below',l.map(q=>(q.path[1]===3?'right ':'left ')+q.R),l.filter(q=>q.path[1]===3).map(q=>q.R).join()==='24,18'&&g(0,60).Q[3]/2<g(0,60).Q[2]/g(0,60).N[2])}
t('mcts: C=20 visits almost evenly',[g(20,60).N[2],g(20,60).N[3]],Math.abs(g(20,60).N[2]-g(20,60).N[3])<=12);
const rate=C=>{let h=0;for(let s=1;s<=200;s++)h+=g(C,60,s+40).best===41;return h/200};t('mcts: challenge needs C near 4 to 6',[.5,2,3,4,5,6,8,20].map(c=>c+':'+rate(c)),rate(4)>=.9&&rate(5)>=.9&&rate(.5)<.9&&rate(20)<.9);
const u=(q,n,C)=>M.uct(q,n,3,C);t('mcts: slide numbers, switch at C=1.15',[u(10,1,1),u(22,2,1),u(10,1,1.5),u(22,2,1.5)].map(v=>f(v)),near(u(10,1,1),12.96,.01)&&near(u(22,2,1),13.1,.01)&&near(u(10,1,1.5),14.45,.01)&&near(u(22,2,1.5),14.14,.01)&&u(10,1,1.14)<u(22,2,1.14)&&u(10,1,1.16)>u(22,2,1.16));
t('mcts: practice question',f(M.uct(30,3,7,1)),near(M.uct(30,3,7,1),12.28,.01))}
// ---- clip 3: shooting ----
{const T=20,b=S.lqr(T),h=S.hessian(T),[hi,lo]=S.eig(h),d=S.descend(T,5000),ch=(t,v)=>{const U=b.U.slice();U[t-1]+=v;const x=S.run(U);return{end:x[T-1][0]-b.X[T-1][0],moved:x.filter((q,i)=>Math.abs(q[0]-b.X[i][0])>1e-9).length}};
t('shoot: LQR reaches 0.99',f(b.J),near(b.J,.99,.005));t('shoot: action 1 off by .6 shifts the end 11.1 cm, all 19 later points move',[f(ch(1,.6).end),ch(1,.6).moved],near(ch(1,.6).end,11.1,.01)&&ch(1,.6).moved===19);
t('shoot: action 18 moves only two points, by .9 cm at the end',[f(ch(18,.6).end),ch(18,.6).moved],near(ch(18,.6).end,.9,.01)&&ch(18,.6).moved===2);
t('shoot: curvature in action 1 against action 18',[f(h[0][0]),f(h[17][17])],h[0][0]>500*h[17][17]);t('shoot: condition number about 75,000',Math.round(hi/lo),Math.round(hi/lo/1000)===75);
t('shoot: 100 steps far off, below 5 only at 5,000 on the slider',[100,3000,4000,5000].map(i=>f(d.J[i])),d.J[100]>200&&d.J[4000]>5&&d.J[5000]<5);t('text: 1.1^40 is about 45',f(1.1**40,1),near(1.1**40,45,.5))}
// ---- clip 3: LQR ----
{const g=.2,info=r=>{const B=Q.solve(r,g),R=Q.forward(B),peak=Math.max(...R.U.map(Math.abs)),set=R.X.findIndex((_,i)=>R.X.slice(i).every(x=>Math.abs(x[0]-g)<.01))*Q.DT;return{B,R,peak,set,J:Q.cost(R,r,g)}},a=info(.01),b=info(.001),c=info(.003),e=info(.0001);
t('lqr: last gains are zero',a.B[Q.T-1].K[0].map(v=>f(v)),a.B[Q.T-1].K[0].every(v=>Math.abs(v)<1e-9));t('lqr: gains grow backward, then settle',[39,30,20,10,1].map(i=>f(-a.B[i-1].K[0][0])),-a.B[0].K[0][0]>8&&near(a.B[0].K[0][0],a.B[9].K[0][0],.3));
t('lqr: effort 10x cheaper: faster and harder',[f(a.set),f(b.set),f(a.peak,1),f(b.peak,1)],b.set<a.set&&b.peak>a.peak);t('lqr: V1 at the start equals the cost of the run',[f(a.J,4),f(Q.value(a.B,0,.01,g)(Q.P0,0),4)],near(a.J,Q.value(a.B,0,.01,g)(Q.P0,0),1e-9));
const m=Q.solve(.01,-.1);t('lqr: goal changes k, not K',[f(m[0].k[0]),f(a.B[0].k[0])],m.every((s,i)=>near(s.K[0][0],a.B[i].K[0][0],1e-12)&&near(s.K[0][1],a.B[i].K[0][1],1e-12))&&Math.abs(m[0].k[0]-a.B[0].k[0])>.5);
t('lqr: challenge: r=.003 is the first below 8 m/s², settles in 1.4 s, .001 needs 12.8',[f(c.peak,1),f(c.set),f(b.peak,1),f(b.set)],c.peak<8&&b.peak>8&&near(c.set,1.4,.01)&&near(b.set,1.05,.01));
t('lqr: a shorter horizon hardly changes the first push (r=.001)',[f(b.B[0].K[0][0]),f(b.B[24].K[0][0])],near(b.B[0].K[0][0]/b.B[24].K[0][0],1,.05));
// the formulas of steps A to C on a random problem: no small change of any action may lower the cost, and the short form of V agrees
const u=rng(5),n=3,k=2,T=6,rm=(a,b)=>Array.from({length:a},()=>Array.from({length:b},()=>u.normal())),St=Array.from({length:T},()=>{const A=rm(5,5);return{F:rm(n,n+k),f:rm(1,n)[0],C:A.map((r,i)=>A.map((q,j)=>r.reduce((s,v,l)=>s+v*q[l],0)+(i===j?1:0))),c:rm(1,5)[0]}}),B=X.backward(St,n),x1=[.3,-.5,1];
const run=ch=>{let x=x1,J=0;for(let i=0;i<T;i++){const z=[...x,...B[i].K.map((r,j)=>X.dot(r,x)+B[i].k[j])];if(ch?.[0]===i)z[n+ch[1]]+=ch[2];J+=.5*X.dot(z,X.mv(St[i].C,z))+X.dot(z,St[i].c);x=X.mv(St[i].F,z).map((v,j)=>v+St[i].f[j])}return J},J0=run();let low=1e9,sl=0;
for(let i=0;i<T;i++)for(let j=0;j<k;j++){low=Math.min(low,run([i,j,.01])-J0,run([i,j,-.01])-J0);sl=Math.max(sl,Math.abs(run([i,j,.01])-run([i,j,-.01])))}t('lqr: optimal on a random problem',[low.toExponential(1),sl.toExponential(1)],low>0&&sl<1e-6);
let gap=0;for(const s of B){for(let i=0;i<n;i++){for(let j=0;j<n;j++){let v=s.Q[i][j];for(let l=0;l<k;l++)v+=s.Q[i][n+l]*s.K[l][j];gap=Math.max(gap,Math.abs(v-s.V[i][j]))}let v=s.q[i];for(let l=0;l<k;l++)v+=s.Q[i][n+l]*s.k[l];gap=Math.max(gap,Math.abs(v-s.v[i]))}}t('lqr: short form V=Qxx+QxuK, v=qx+Qxuk',gap.toExponential(1),gap<1e-9);
const one=X.backward(Array.from({length:12},()=>({F:[[1,1]],f:[0],C:[[1,0],[0,1]],c:[0,0]})),1).map(s=>s.K[0][0]);t('text: 1D gains 0, -.5, -.6, then near -.618',[one[11],one[10],one[9],one[0]].map(v=>f(v,4)),near(one[10],-.5,1e-9)&&near(one[9],-.6,1e-9)&&near(one[0],-.618,.0005))}
// ---- clip 4: noise ----
{const deg=180/Math.PI,sim=(r,s,l,fb=true,n=300)=>{const B=H.solve(r),q=rng(21);let e=0,time=0;const xs=[];for(let i=0;i<n;i++){const o=H.run(B,{sigma:s,lean:l/deg,feedback:fb},q);o.end?e++:xs.push(o.X.at(-1)[0]);time+=o.U.length*H.P.dt/n}return{fail:e/n,time,sd:100*Math.sqrt(xs.reduce((a,v)=>a+v*v,0)/xs.length),pred:100*Math.sqrt(H.spread(B,s).at(-1)[0][0]),K:B[0].K[0],end:H.run(B,{sigma:0,lean:l/deg,feedback:true},q).end}};
const o=sim(.002,.1,0,false);t('hold: replaying u=0 falls in under a second, always',[f(o.time),o.fail],o.time<1&&o.fail===1);const a=sim(.002,.1,0),b=sim(.002,.2,0),c=sim(.01,.1,0);
t('hold: feedback holds, spread doubles with sigma and matches LQR',[a,b,c].map(v=>f(v.sd,1)+'/'+f(v.pred,1)),[a,b,c].every(v=>v.fail===0&&near(v.sd/v.pred,1,.08))&&near(b.pred/a.pred,2,.01));
t('hold: 40 degrees runs out of travel',sim(.002,0,40,true,1).end,sim(.002,0,40,true,1).end==='track');t('hold: challenge: 35 degrees fails at r=.002, works with larger gains',[.0002,.0005,.002,.01].map(r=>r+':'+sim(r,0,35,true,1).end),sim(.002,0,35,true,1).end==='track'&&!sim(.0005,0,35,true,1).end&&sim(.0005,0,0,true,1).K[0]>a.K[0]);
const B=H.solve(.002),q=rng(4);let m=0;for(let i=0;i<4000;i++){const r=H.run(B,{sigma:.1,lean:0,feedback:true,linear:true},q);m+=r.X.reduce((s,x,j)=>s+(r.U[j]==null?0:H.stepCost(x,r.U[j]?.[0]??r.U[j],.002)),0)/4000}console.log('     hold: average cost of noisy linear runs',f(m,3),'formula',f(H.noiseCost(B,.1),3))}
// ---- clip 4: iLQR ----
{const Pp=W.swingUp({r:.02}),h=W.solve(Pp,{iters:20}),J=(i,a)=>W.forward(Pp,h[i].X,h[i].U,h[i].B,a).J,pr=(i,a)=>-W.promised(h[i].B,4,a);
t('swing: doing nothing costs 1,480',f(h[0].J,1),near(h[0].J,1480,1));t('swing: full first step makes it worse, half a step helps',[f(J(0,1),0),f(J(0,.5),0)],J(0,1)>h[0].J&&J(0,.5)<h[0].J&&h[0].a===.5);
t('swing: model promises 1,470, and 75% of it at alpha 1/2',[f(pr(0,1),1),f(pr(0,.5),1)],near(pr(0,1),1470,1)&&near(pr(0,.5)/pr(0,1),.75,1e-6));t('swing: same slope at alpha 0',[f((J(0,1e-4)-h[0].J)*1e4,0),f(-pr(0,1e-4)*1e4,0)],near((J(0,1e-4)-h[0].J)/-pr(0,1e-4),1,.02));
const e=h[19].X.at(-1);t('swing: iteration 19 ends upright, nothing left to gain',[f(e[2]*57.3,1)+' deg',f(h[19].J),f(h[20].J)],Math.abs(e[2])<.05&&h[19].J-h[20].J<.2);t('swing: gripper moves back and forth',h[19].X.filter((x,i)=>i&&x[1]*h[19].X[i-1][1]<0).length,h[19].X.filter((x,i)=>i&&x[1]*h[19].X[i-1][1]<0).length>=2);
const A=[1,.5,.25,.125,.0625],better=[0,1,2,3,4,5,6].filter(i=>A.some(a=>a<h[i].a&&J(i,a)<J(i,h[i].a)-1e-9));t('swing: challenge has an answer in iterations 0 to 6, not at its start value 1',better,better.length>0&&!better.includes(1));
const no=W.solve(Pp,{iters:20,search:false});t('swing: without line search the cost jumps up',no.slice(0,4).map(v=>f(v.J,0)),no.some((v,i)=>i&&v.J>no[i-1].J*2))}
// ---- clip 5 ----
{const T=n=>P.trip({T:n}).time,o=P.trip({T:40,open:true,gain:.5}),m=P.trip({T:20,gain:.5});t('mpc: horizon against trip time',[3,6,8,10,11,12,20,40].map(n=>n+':'+T(n)),T(3)===Infinity&&T(6)>6&&T(20)<2.2);
t('mpc: half as strong: one plan ends far off, replanning arrives in 3.65 s, full strength 2.05 s',[f(o.end*18.5,1)+' cm',m.time,T(20)],o.end*18.5>15&&near(m.time,3.65,.01)&&near(T(20),2.05,.01));
const good=[...Array(38)].map((_,i)=>i+3).filter(n=>T(n)<2.4);t('mpc: challenge: shortest horizon under 2.4 s',good[0]+' steps, '+f(good[0]*P.DT)+' s',good[0]>6&&good[0]<20&&T(good[0]-1)>=2.4);
t('mpc: recovers from a shove, one plan does not',[2,-2].map(v=>P.trip({T:20,kick:[12,0,v]}).time+' vs '+f(P.trip({T:40,open:true,kick:[12,0,v]}).end*18.5,0)+' cm'),[2,-2].every(v=>P.trip({T:20,kick:[12,0,v]}).time<4&&P.trip({T:40,open:true,kick:[12,0,v]}).end*18.5>10));
t('mpc: the hand never enters a mug',f(P.trip({T:20,kick:[12,0,2]}).clear,3),P.trip({T:20,kick:[12,0,2]}).clear>-1e-9)}
process.exit(ok?0:1);
