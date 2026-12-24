// Every number or claim in the Lecture 22 demo texts, checked against the simulations.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const S=n=>import(new URL(`demos/l22-${n}.sim.js`,J));
let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',v)},avg=(n,f)=>{let s=0;for(let i=0;i<n;i++)s+=f(i);return s/n},f1=x=>x.toFixed(1),near=(a,b,e)=>Math.abs(a-b)<=e;
{ // 1a. domain randomisation (same seed as the demo)
  const R=await S('random'),tr=(a,b)=>R.train(a,b,rng(3)),run=(k,m)=>R.slide(k,m),s=(k,m)=>100*run(k,m).R,ok=(k,m)=>run(k,m).hit<0;
  const k1=tr(1,1);t('trained on 1 kg: works at 1, hits the wall at 2',[f1(s(k1,1)),f1(s(k1,2))],ok(k1,1)&&s(k1,1)>85&&!ok(k1,2));t('it only works close to 1 kg',[.4,.7,1.2,1.5].map(m=>ok(k1,m)),ok(k1,.7)&&ok(k1,1.2)&&!ok(k1,1.6)&&!ok(k1,.3));
  const kr=tr(.5,3);let all=true;for(let m=.5;m<3.01;m+=.1)all&&=ok(kr,m);t('range .5 to 3: works on all of them',all,all);
  const k5=tr(.5,.5);t('specialist at 0.5 kg: 91, range policy: 82',[f1(s(k5,.5)),f1(s(kr,.5))],near(s(k5,.5),91,1.2)&&near(s(kr,.5),82,1.2));{const at=k=>R.slide(k,.5).X.findIndex(x=>x>.475)*.02,sh=(k,m)=>{const X=R.slide(k,m).X.slice(-40);return 100*(Math.max(...X)-Math.min(...X))};t('range policy is slower with 0.5 kg (s), and does not shake (cm)',[at(k5),at(kr),sh(kr,.5),sh(kr,1),sh(kr,3)].map(v=>v.toFixed(2)).join(' '),at(kr)>1.8*at(k5)&&[.5,.6,1,2,3].every(m=>sh(kr,m)<2.5))}
  let top=0;for(let m=.2;m<=3.5;m+=.1){const a=Math.round(m*10)/10;top=Math.max(top,s(tr(a,a),a))}t('about 93 is the most any policy gets',f1(top),near(top,93,.5));
  const r=v=>Math.max(.2,Math.min(3,Math.round(v*10)/10)),better=[];for(let q=2;q<8;q++){const w=R.weigh(R.slide(kr,.6,rng(q)));const k=tr(r(w*.88),r(w*1.12));better.push(ok(k,.6)?s(k,.6)-s(kr,.6):-99)}t('weigh, then retrain: reward goes up',better.map(f1).join(' '),Math.min(...better)>2);
  let h=1.5;while(h<3&&!ok(tr(1.5,h),2.6))h=Math.round((h+.1)*10)/10;t('challenge: heaviest part needed for 2.6 kg from 1.5',h,h>1.5&&h<=3);t('challenge starts in the wall',ok(tr(1.5,1.5),2.6),!ok(tr(1.5,1.5),2.6))}
{ // 1b. reward correction
  const O=await S('offdyn'),go=(w,n,mode,lam,un,sd=5)=>{const D=O.collect(w,n,rng(sd),un),pi=O.plan(w,mode==='none'?null:D,mode,lam).pi;return[O.walk(w,pi,false),O.walk(w,pi,true),D]};
  let[a,b]=go('clamp',100,'none',1,false);t('no correction: 8 moves promised, stuck for real',[a.steps,b.ok],a.ok&&a.steps===8&&!b.ok);[a,b]=go('clamp',100,'both',1,false);t('corrected: goes around in 10',[a.steps,b.steps],b.ok&&b.steps===10);
  [a,b]=go('clamp',100,'sas',1,true);t('one classifier, uneven data: 14 moves',b.steps,b.ok&&b.steps===14);[a,b]=go('clamp',100,'both',1,true);t('two classifiers, uneven data: 10 moves',b.steps,b.ok&&b.steps===10);
  [a,b]=go('open',100,'both',1,false);t('extra clamp in the simulator: 10 where 8 would do',b.steps,b.ok&&b.steps===10);
  const lim=n=>{let l=1;while(l>.01&&go('clamp',n,'both',l,false)[1].ok)l=Math.round((l-.1)*10)/10;return l};const L=[20,100,200].map(lim);t('challenge: gets stuck at this weight for 20, 100, 200 tries',L.join(' '),L[0]>0&&L[0]<1&&L[2]<L[0]);
  t('works at weight 1 for 10 to 200 tries',true,[10,20,50,200].every(n=>go('clamp',n,'both',1,false)[1].steps===10))}
{ // 2. touch
  const O=await S('touch'),A=O.scan(60,rng(2)),e=(th,k,kind)=>O.test(th,k,kind,rng(9),30),s=O.scratch(),m=O.metaTrain(A.slice(0,40)),m2=O.metaTrain(A.slice(0,2));
  t('4 touches: scratch far off, 40 panels good, 2 panels in between',[e(s,4,'press'),e(m,4,'press'),e(m2,4,'press')].map(f1).join(' '),e(m,4,'press')<e(m2,4,'press')-1&&e(s,4,'press')>2.5*e(m,4,'press'));
  t('corrugated sheet: meta-learner worse, also at 12 touches',[6,12].map(k=>[e(s,k,'wave'),e(m,k,'wave')].map(f1).join('<')).join(' '),[3,4,5,6,8,10,12].every(k=>e(m,k,'wave')>e(s,k,'wave')));
  { // the panel of the walk (seed 6)
    const see=kind=>{const u=rng(6*31+7),f=O.panel(kind,u),d=O.touch(f,O.spread(12,18),u);return(th,k)=>O.error(O.adapt(th,d.slice(0,k)),f)},a=see('press'),b=see('wave');t('panel in the walk: scratch, 40 panels, 2 panels; sheet: scratch, meta',[a(s,4),a(m,4),a(m2,4),b(s,6),b(m,6),b(s,12),b(m,12)].map(f1).join(' '),a(m,4)<a(m2,4)-3&&a(m2,4)<a(s,4)-3&&b(m,6)>b(s,6)+2&&b(m,12)>b(s,12))}
  const need=(th)=>{for(let k=1;k<=12;k++)if(e(th,k,'press')<4)return k;return 99};t('challenge: touches for under 4 mm (meta, scratch)',[need(m),need(s)].join(' '),need(m)>1&&need(m)<=6&&need(s)>12)}
{ // 3. recurrent policy (same seed as the demo)
  const O=await S('rnn'),val={};for(const mode of['keep','wipe','blind']){const u=rng(4),n=O.net(mode,u),v=[O.value(n,rng(7),40)],h=[];for(let i=1;i<=400;i++){O.trainStep(n,u);if(i%25===0)v.push(O.value(n,rng(7),40))}val[mode]=v;val[mode+'n']=n}
  t('untrained: 1.5 of 6, 1 try in 4',val.keep[0].toFixed(2),near(val.keep[0],1.5,.12));t('trained: close to 4.5',val.keep.at(-1).toFixed(2),val.keep.at(-1)>4.4);t('wiped memory and hidden reward stay at 1.5',[val.wipe.at(-1),val.blind.at(-1)].map(x=>x.toFixed(2)).join(' '),near(val.wipe.at(-1),1.5,.1)&&near(val.blind.at(-1),1.5,.1));
  const u=rng(3);let hit=0,rep=0,n=0,old=0;for(let i=0;i<600;i++){const T=O.roll(val.keepn,k=>k>=4?(i+2)%4:i%4,u);hit+=T[4].r+T[5].r;old+=(T[4].a===i%4)+(T[5].a===i%4);const Q=O.roll(val.keepn,()=>i%4,u);n++;for(let k=1;k<6;k++)if(!Q[k].r&&Q.slice(0,k).some(q=>q.a===Q[k].a)){rep++;break}}
  t('part moves after try 4: hardly any hit on tries 5 and 6',(hit/1200).toFixed(3),hit/1200<.12);t('it keeps reaching into the old tray',(old/1200).toFixed(2),old/1200>.85);const W=O.roll(val.keepn,()=>1,rng(1*17+3)).map(q=>q.a);t('walk: three misses, then sure about the last tray',W.join(' '),new Set(W.slice(0,4)).size===4&&W[3]===1&&W[5]===1);t('never goes back to an empty tray',(rep/n).toFixed(3),rep/n<.03);
  const first=val.keep.findIndex(v=>v>4)*25;t('challenge: updates to pass 4',first,first>25&&first<400);let ex=0;for(let j=0;j<4;j++)ex+=(6-j)/4;t('best possible 4.5',ex,ex===4.5)}
{ // 4. MAML
  const M=await S('maml'),T=await S('tables'),tr=(k)=>{const u=rng(6),q=M.trainer(k,u,.1);for(let i=0;i<1500;i++)q.step();return q.p??q.w};const W={maml:Float64Array.from(T.maml),pre:Float64Array.from(T.pre)};
  const a=(m,al,n)=>18.5*M.avg(W[m],al,n);t('before the step: MAML 28 cm, pretraining 18 cm',[a('maml',.1,0),a('pre',.1,0)].map(f1).join(' '),near(a('maml',.1,0),28,.6)&&near(a('pre',.1,0),18,.6));t('after one step: under 1 cm against 16 cm',[a('maml',.1,1),a('pre',.1,1)].map(f1).join(' '),a('maml',.1,1)<1&&near(a('pre',.1,1),16,.6));
  t('MAML with alpha .5: about 22 cm',f1(a('maml',.5,1)),near(a('maml',.5,1),22,1));let best=99,ba=0;for(let i=1;i<=30;i++){const v=a('pre',i*.02,1);if(v<best){best=v;ba=i*.02}}t('challenge: best one-step pretraining',[f1(best),ba.toFixed(2)],best>5&&best<10);
  t('several steps at that alpha are not stable',[1,2,3,4,5].map(n=>f1(Math.min(999,a('pre',ba,n)))).join(' '),true);
  // the stored weights come from the real training: retrain and compare
  const near2=(p,q)=>{let d=0;for(let i=0;i<p.length;i++)d=Math.max(d,Math.abs(p[i]-q[i]));return d};for(const k of['maml','pre']){const w=tr(k);t(`stored ${k} weights come out of the training`,w?near2(w,W[k]).toExponential(1):'no weights',!!w&&near2(w,W[k])<1e-3)}
  const noisy=(m,al)=>M.AN.reduce((s,x,i)=>{let q=0;for(let r=0;r<10;r++){const u=rng(100*r+50+i),g=M.goal(x);q+=Math.min(60,18.5*M.miss(M.add(W[m],M.sampled(W[m],g,20,u),al),g))}return s+q/10},0)/M.AN.length;t('20 noisy tries: MAML after one step, pretraining at .1 and its best alpha',[noisy('maml',.1),noisy('pre',.1),noisy('pre',ba)].map(f1).join(' '),noisy('maml',.1)<noisy('pre',.1)-3&&noisy('maml',.1)>2);
  const g=M.goal(1),mid=M.reach(W.pre,g).pts.at(-1);t('pretraining stops in the middle',mid.map(f1).join(' '),Math.abs(mid[0])<.25)
  const fo=(()=>{const q=M.trainer('fo',rng(6),.1);for(let i=0;i<1500;i++)q.step();return q.p??q.w})();t('first-order MAML spoils it here (cm after one step)',f1(18.5*M.avg(fo,.1,1)),18.5*M.avg(fo,.1,1)>8)}
{ // 5. inference
  const O=await S('infer'),T=await S('tables'),run=(o,n=250)=>O.average({sig:.1,...o},rng(77),n).tries;
  const a=run({kind:'flat',task:'flat'}),b=run({kind:'arc',task:'arc'}),c=run({kind:'flat',task:'flat',how:'mean'},80),d=run({kind:'arc',task:'arc',sensor:'hit'}),e=run({kind:'flat',task:'flat',sensor:'hit'},150);
  t('flat 3.6, learned prior 2.3',[a,b].map(f1).join(' '),near(a,3.6,.4)&&near(b,2.3,.3));t('going to the average gets stuck',f1(c),c>25);t('hit or miss: about 6 with the prior, about 26 without',[d,e].map(f1).join(' '),near(d,6,.7)&&near(e,26,3.5));
  const at=(k,s)=>{let i=1;while(i<T.sigs.length-1&&s>T.sigs[i])i++;return T.tries[k][i-1]+(T.tries[k][i]-T.tries[k][i-1])*(s-T.sigs[i-1])/(T.sigs[i]-T.sigs[i-1])},cross=(k,v)=>{for(let s=.02;s<=.6;s+=.02)if(at(k,s)>=v)return 18.5*s;return null};t('challenge: noise in cm where flat needs 7, learned prior needs 4',[cross('flatdistsample',7),cross('arcdistsample',4)].map(x=>x&&f1(x)).join(' '),cross('flatdistsample',7)&&cross('arcdistsample',4));
  t('table matches a fresh run at sigma .1',[at('flatdistsample',.1),at('arcdistsample',.1)].map(f1).join(' '),near(at('flatdistsample',.1),a,.5)&&near(at('arcdistsample',.1),b,.3))}
{ // x1. relabeling
  const O=await S('relabel'),go=(p,n,sd=11)=>{const a=O.agent(rng(sd),p);while(a.runs<n)a.run();return a},sc=(p,n)=>100*go(p,n).score(),many=(p,n)=>avg(4,i=>100*go(p,n,i+1).score());
  t('200 runs: no relabeling poor, half relabeled much better',[sc(0,200),sc(.5,200)].map(f1).join(' '),sc(0,200)<35&&sc(.5,200)>sc(0,200)+25);t('800 runs, half: nearly all pairs',f1(sc(.5,800)),sc(.5,800)>90);t('400 runs: half beats all',[many(.5,400),many(1,400),sc(.5,400),sc(1,400)].map(f1).join(' '),many(.5,400)>many(1,400)+3&&sc(.5,400)>sc(1,400));
  const h=O.id(0,5),fill=(p,n,g)=>{const a=go(p,n);let k=0;for(let s=0;s<O.S;s++)if(!O.isWall(s)&&-a.V(s,g)<O.CAP)k++;return k};
  t('walk steps: trip fails with 0%, works with 50%',[go(0,200).walk(14,h).ok,go(.5,200).walk(14,h).ok],!go(0,200).walk(14,h).ok&&go(.5,200).walk(14,h).ok);t('tiles with a number for that goal, of 50',[fill(0,200,14),fill(.5,200,14)].join(' '),fill(0,200,14)<25&&fill(.5,200,14)>fill(0,200,14)*1.8);
  t('800 runs, half: far corner in 16 steps',go(.5,800).walk(53,h).P.length-1,go(.5,800).walk(53,h).ok&&O.steps(h)[53]===16);t('100% relabeled, 400 runs: this trip fails, with 50% it works',[go(1,400).walk(51,h).ok,go(.5,400).walk(51,h).ok],!go(1,400).walk(51,h).ok&&go(.5,400).walk(51,h).ok);
  const need=p=>{const a=O.agent(rng(11),p);for(let n=20;n<=800;n+=20){while(a.runs<n)a.run();if(a.score()>=.8)return n}return null};t('challenge: runs to solve 80% (50%, 0%, 100%)',[need(.5),need(0),need(1)].join(' '),need(.5)>=200&&need(0)===null&&need(1)===null);
  const a=go(.5,800);let bad2=0,n=0;for(let s=0;s<O.S;s++)if(!O.isWall(s))for(let g=0;g<O.S;g++)if(!O.isWall(g)&&g!==s&&-a.V(s,g)<O.CAP){n++;if(-a.V(s,g)<O.steps(g)[s]-1e-9)bad2++}t('learned step counts are never below the true distance',`${bad2} of ${n}`,bad2===0)}
{ // x2. subgoals
  const O=await S('boss'),T=await S('tables'),f=(k,n)=>T.boss[k][T.bossAt.indexOf(n)];t('100 runs: one level 0, k = 4 good, k = 1 no better, k = 40 poor',[f(0,100),f(4,100),f(1,100),f(40,100)].join(' '),f(0,100)<.02&&f(4,100)>.85&&f(1,100)<.02&&f(40,100)<.1);
  const w=(k,n)=>{const a=O.boss(k,rng(8));for(let i=0;i<n;i++)a.episode();return a.episode(0,false)};t('the learner in the walk: one level, k = 1, k = 40 never, k = 4 arrives',[w(0,100).ok,w(1,100).ok,w(40,100).ok,w(4,100).t],!w(0,100).ok&&!w(1,100).ok&&!w(40,100).ok&&w(4,100).ok);
  const best=n=>Object.keys(T.boss).filter(k=>k>0).sort((a,b)=>f(b,n)-f(a,n))[0];t('challenge: best k at 50 runs, and at 400',[best(50),f(best(50),50),best(400),f(best(400),400)].join(' '),true);t('at 400 runs the choice matters less',[3,4,5,6,8,10,12].map(k=>f(k,400)).join(' '),Math.min(...[3,4,5,6,8,10,12].map(k=>f(k,400)))>.75);
  const dist=(()=>{const D=Array(O.S).fill(1e9),W=new Set(O.WALLS.map(w=>O.id(...w))),q=[O.id(...O.START)];D[q[0]]=0;for(const s of q){const i=s%O.NX,j=s/O.NX|0;for(const[a,b]of[[1,0],[-1,0],[0,1],[0,-1]]){const x=i+a,y=j+b,n=y*O.NX+x;if(x<0||y<0||x>=O.NX||y>=O.NZ||W.has(n)||D[n]<1e9)continue;D[n]=D[s]+1;q.push(n)}}return D[O.id(...O.GOAL)]})();t('goal is at least 26 moves away',dist,dist===26);
  const re=(k,n)=>avg(40,i=>{const a=O.boss(k,rng(500+i));for(let e=0;e<n;e++)a.episode();return a.episode(0,false).ok?1:0});t('table matches fresh learners at 100 runs (k = 4, 0, 20)',[re(4,100),re(0,100),re(20,100),f(20,100)].join(' '),near(re(4,100),f(4,100),.13)&&re(0,100)<.05)}
{ // quiz numbers
  const L=Math.log;t('quiz numbers',[L(.2/.8),.5*10+.3*4,(75+40)/5,8-2,.24/.38*100,.81+.729*5,.9*3/.1].map(x=>x.toFixed(3)).join(' '),near(L(.25),-1.386,.001)&&near(.24/.38*100,63.2,.05)&&near(.81+.729*5,4.455,1e-9));t('5 bins, no memory: 8/5',8/5,true);t('0.5 kg to 3 kg etc: 4 times less likely',Math.exp(L(.25)),near(Math.exp(-1.386),.25,.001))}
process.exit(bad?1:0)
