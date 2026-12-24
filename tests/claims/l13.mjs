// Every number or claim in the Lecture 13 demo texts, checked against the simulations.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const S=n=>import(new URL(`demos/l13-${n}.sim.js`,J)),src=n=>readFileSync(new URL(`demos/l13-${n}.js`,J),'utf8');
let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',v)},avg=(n,f)=>{let s=0;for(let i=0;i<n;i++)s+=f(i);return s/n},f1=x=>x.toFixed(1);
{ // 1a. lock
  const{lock,measure}=await S('lock');const solve=(n,A,pay,seed)=>{const l=lock(n,A,rng(seed*37+5));let k=0;while(!l.solved&&k<2e5){l.try(pay);k++}return[l.first,l.solved]};
  const e6=avg(30,i=>solve(6,3,'end',i+1)[0]),e4=avg(60,i=>solve(4,3,'end',i+1)[0]),s6=avg(30,i=>solve(6,3,'each',i+1)[1]);
  t('6 presses, 3 buttons, paid at the end: about 729 tries',f1(e6),e6>480&&e6<1000);t('4 presses: about 81 tries',f1(e4),e4>55&&e4<115);t('paid per press: solved in a few tries',f1(s6),s6<30);
  const st=solve(6,3,'each',1)[1];t('the walk step itself: a few tries',st,st<=30);t('two fewer presses: 9 times fewer',3**6/3**4,3**6/3**4===9);
  t('8 presses, 4 buttons, 10 s: more than a week',f1(4**8*10/86400)+' days',4**8*10/86400>7);t('challenge: 6 fits in a day, 7 does not',[4**6*10/3600,4**7*10/3600].map(f1).join(' h, ')+' h',4**6*10<86400&&4**7*10>86400);
  const l=lock(6,3,rng(42));for(let i=0;i<300&&!l.solved;i++)l.try('end');const row=l.N.map(a=>a.reduce((x,y)=>x+y));t('last column is hardly ever reached',row.join(' '),row[5]<row[0]*.05)}
{ // 1b and 2. bandits
  const B=await S('bandit'),R=[.8,.65,.55,.3],c=m=>B.commit(m,R,100,3000,rng(11));const m1=c(1),m6=c(6),m20=c(20);
  t('commit after 1, 6, 20 tries each: middle is best',[m1,m6,m20].map(x=>f1(x.regret)).join(' '),m6.regret<m1.regret-3&&m6.regret<m20.regret-3);
  const race=src('race'),P=eval(race.match(/P=(\[.*?\])/)[1]);const cv=(rule,k,n)=>{const j=new Float64Array(1001),u=rng(77);for(let i=0;i<n;i++)B.run(rule,k,P,1000,u,j);return j.map(v=>v/n)};
  const eps=cv('eps',.1,300),u1=cv('ucb',1,300),uq=cv('ucb',.25,300),u0=cv('ucb',0,300),ts=cv('ts',0,300),inf=cv('info',0,100);
  t('regret after 1000: eps, UCB 1, UCB .25, greedy, Thompson, info',[eps,u1,uq,u0,ts,inf].map(x=>f1(x[1000])).join(' '),u1[1000]>eps[1000]&&eps[1000]>ts[1000]+8&&uq[1000]<25&&u0[1000]>50);
  const slope=(c,a,b)=>(c[b]-c[a])/(b-a);t('eps keeps climbing, UCB bends (slope late / early)',[eps,u1].map(c=>(slope(c,800,1000)/slope(c,200,400)).toFixed(2)).join(' '),slope(u1,800,1000)/slope(u1,200,400)<.65&&slope(eps,800,1000)>.018);
  const b=B.start(5),u=rng(8);for(let i=0;i<214;i++){const a=B.pick('ucb',b,1,u).a;B.feed(b,a,B.draw(P[a],u))}const best=P.indexOf(Math.max(...P));t('after 214 UCB tries the best grasp has the most',[...b.n].join(' '),b.n[best]===Math.max(...b.n));
  // text and quiz numbers of clip 2
  const six=[.5,.6,.7,.8,.55,.65],lost=(r,k)=>B.curve(r,k,six,2000,100,rng(3))[2000],a6=lost('ts',0),b6=lost('ucb',1);t('six grasps, 2,000 parts: Thompson loses about 40, UCB about 150',[a6,b6].map(f1).join(' '),Math.abs(a6-40)<6&&Math.abs(b6-150)<8);
  const eL=B.curve('eps',.1,P,9000,60,rng(7)),uL=B.curve('ucb',1,P,9000,60,rng(9));let cross=9000;while(cross>0&&uL[cross]<eL[cross])cross--;t('UCB passes eps-greedy after about 7,500 tries',cross,cross>6300&&cross<8700);
  const g=rng(5);let x=0;for(let i=0;i<4e4;i++)x+=B.beta(2,1,g)>B.beta(81,21,g);t('Thompson takes 1 of 1 over 80 of 100 about 37% of the time',(x/4e4).toFixed(3),Math.abs(x/4e4-.367)<.012)}
{ // 3a. bonus grid
  const{agent,cells}=await S('bonus');const go=(beta,form,seed,n)=>{const a=agent({beta,form},rng(seed)),h=[];for(let i=1;i<=n;i++){const k=a.hits;a.act();h.push(a.hits-k)}return{a,last:h.slice(-500).reduce((x,y)=>x+y,0)}};
  const z=go(0,'mbie',3,2000);t('no bonus: never the big prize, small prize again and again',[z.a.found,z.a.small,(z.a.seen/cells).toFixed(2)],!z.a.found&&z.a.small>50);
  const all0=avg(12,s=>go(0,'mbie',s+1,2000).a.found?1:0),g=go(.01,'mbie',3,600);t('beta .01: finds the big prize within the step',g.a.found,g.a.found>0&&g.a.found<600);t('no bonus finds it in this share of 12 runs',all0,all0<.1);
  const w=go(1,'mbie',3,2000);t('beta 1: sees every cell, hardly any prize',[(w.a.seen/cells).toFixed(2),w.last],w.a.seen===cells&&w.last<=2);
  const big=form=>{let m=0;for(const b of[.01,.03,.05,.1,.15,.2,.3,1])if(avg(4,s=>go(b,form,s+3,3000).last)>=10)m=b;return m},[a,b,c]=['ucb','mbie','beb'].map(big);t('largest weight with 10 or more prizes: UCB, 1/sqrt N, 1/N',[a,b,c].join(' '),a<b&&b<=c);
  const s3=['ucb','mbie','beb'].map(f=>[.01,.03,.05,.1,.15,.2,.3,1].filter(b=>go(b,f,3,3000).last>=10).at(-1));t('the same with the seed of the walk',s3.join(' '),s3[0]<s3[1]&&s3[1]<s3[2]);
  let k=[0,0,0];for(let i=0;i<20;i++)[[.01,true],[.01,false],[0,true]].forEach(([beta,opt],j)=>{const a=agent({beta,opt},rng(i));for(let q=0;q<500;q++)a.act();k[j]+=a.seen/cells/20});t('coverage after 500 steps: with fix, without, no bonus',k.map(v=>v.toFixed(2)).join(' '),Math.abs(k[0]-.89)<.01&&Math.abs(k[1]-.27)<.01&&Math.abs(k[2]-.36)<.01)}
{ // 3b. pseudo-counts
  const{cell,pseudo}=await S('pseudo'),q=src('pseudo'),[,B,far,near,same]=q.match(/BASE=(\[\[.*?\]\]),far=(\[.*?\]),near=(\[.*?\]),same=(\[.*?\])/).map((x,i)=>i?JSON.parse(x.replace(/(^|[,\[-])\./g,'$10.')):x),V=B.map(a=>cell(...a)),P=(h,s,W=V)=>pseudo(W,h,cell(...s));
  const a=P(0,near),b=P(0,same),c=P(.1,near),d=P(.1,far),m=[.1,.3,.35,.4,.5].map(h=>P(h,[-.45,.15]).N);
  t('width 0, empty cell: 0',a.N,a.N===0&&a.real===0);t('width 0, one visit: count 1, total 11',[b.N,b.n].map(f1).join(' '),Math.abs(b.N-1)<1e-9&&Math.abs(b.n-11)<1e-9);t('kernel 0.1: familiar place well above 0',c.N.toFixed(2),c.N>1.5&&c.real===0);t('far spot: about 0',d.N.toFixed(4),d.N<.01);
  let W=[...V],bo=[];for(let i=0;i<4;i++){bo.push(1/Math.sqrt(P(.1,far,W).N+.01));W.push(cell(...far))}t('its bonus falls with visits',bo.map(v=>v.toFixed(2)).join(' '),bo[0]>9&&bo[1]<1&&bo[3]<bo[2]);t('challenge: the spot between groups reaches 1',m.map(v=>v.toFixed(2)).join(' '),m[0]<.1&&m[4]>1);
  const r=1/((4/11-3/10)/(1-4/11));t('n=10, N=3 comes back from the two densities',[r,r*.3].map(f1).join(' '),Math.abs(r-10)<1e-9)}
{ // 4. novelty
  const N=await S('novel'),{X,Z}=N,NI=36,NJ=22,gx=i=>X[0]+(X[1]-X[0])*i/NI,gz=j=>Z[0]+(Z[1]-Z[0])*j/NJ,u=rng(3),D=Array.from({length:12},()=>[Math.max(-1.7,-1.1+.32*u.normal()),.1+.32*u.normal()]);
  const net=N.rnd(rng(4));let s=0,n=0;for(let i=0;i<=NI;i+=3)for(let j=0;j<=NJ;j+=3){s+=net.error(gx(i),gz(j));n++}const A=s/n,at=()=>avg(D.length,i=>net.error(...D[i]))/A,e0=at();net.train(D,400);const e1=at();
  t('error at visited spots before and after training',[e0,e1].map(v=>v.toFixed(3)).join(' '),e0>.4&&e1<.02);
  const peak=()=>{let m=-1,q;for(let j=1;j<NJ;j++)for(let i=1;i<NI;i++){const v=net.error(gx(i),gz(j))/A;if(v>m){m=v;q=[gx(i),gz(j)]}}return[m,q]};const[p0,q0]=peak();t('it stays high elsewhere',p0.toFixed(2),p0>.8);
  let k=0,m=p0,q=q0,first=null;while(m>=.2&&k<20){D.push(q);net.train(D,400);k++;first??=net.error(...q)/A;[m,q]=peak()}t('the hill sinks after one visit',first.toFixed(3),first<.05);t('always the peak: 8 visits to get below 0.2',k,k===8);
  {const e=D.slice(0,12),f=N.rnd(rng(4));f.train(e,400);const top=()=>{let m=-1,q;for(let j=1;j<NJ;j++)for(let i=1;i<NI;i++){const v=f.error(gx(i),gz(j))/A;if(v>m){m=v;q=[gx(i),gz(j)]}}return[m,q]};let c=0;for(const q of[[1.6,-.8],[1.6,.8],[.4,-.9],[.4,.8],[1,0]]){e.push(q);f.train(e,400);c++}let[m,q]=top();while(m>=.2&&c<20){e.push(q);f.train(e,400);c++;[m,q]=top()}t('challenge: fewer than 8 visits is possible',c,c<8)}
  const D0=D.slice(0,12),share=k=>{const phi=N.hasher(k,rng(21)),C=N.counts(D0,phi);let y=0,q=0;for(let i=0;i<=NI;i++)for(let j=0;j<=NJ;j++){q++;y+=C.has(phi(gx(i),gz(j)))}return y/q},one=k=>{const phi=N.hasher(k,rng(21));return N.counts(D0,phi).size};
  t('hash: share of the table that looks visited with 2, 7, 14 bits',[2,7,14].map(k=>share(k).toFixed(2)).join(' '),share(2)>.5&&share(14)<.15);t('hash: codes for the 12 spots',[2,7,14].map(one).join(' '),one(2)<one(14));
  const inn=N.classify(D0,D0[3]),out=N.classify(D0,[1.5,-.8]);t('classifier is surer about a new spot',[inn,out].map(v=>v.toFixed(2)).join(' '),out>inn+.08)}
{ // 5. coherent
  const{sea,first}=await S('coherent'),turns=q=>q.acts.filter((x,j)=>j&&x!==q.acts[j-1]).length,mean=rule=>avg(300,k=>{const e=sea({N:8,K:10,rule},rng(k));return avg(12,()=>turns(e.episode()))}),T=['eps','swap','boot'].map(mean);
  t('changes of direction per path: eps, swap, boot',T.map(v=>v.toFixed(2)).join(' '),T[0]>2.7&&T[1]>2.5&&T[2]<1.4);const F=['eps','swap','boot'].map(rule=>first({N:8,K:10,rule},31,2000,rng).mid);t('median episodes to the prize, N=8',F.join(' '),F[0]>60&&F[1]>25&&F[2]<15);
  const G=[6,8,10].map(N=>['eps','boot'].map(rule=>first({N,K:10,rule},31,2500,rng).mid));t('eps grows quickly with N, one head per episode does not',G.join(' | '),G[2][0]>5*G[0][0]&&G[2][1]<20);
  const run=(rule,N,K,seed,n)=>{const e=sea({N,K,rule},rng(seed*13+2));let q;for(let i=0;i<n;i++)q=e.episode();return{e,q}},s2=run('eps',8,10,6,60),s3=run('boot',8,10,13,12),s4=run('swap',8,10,22,60),s5=run('boot',10,1,4,200);
  t('walk step 2: no prize in 60 episodes',s2.e.first,!s2.e.first);t('walk step 3: prize found early, straight path',[s3.e.first,turns(s3.q)],s3.e.first&&s3.e.first<=12&&turns(s3.q)===0);t('walk step 4: many more episodes',s4.e.first,s4.e.first>30);t('one head can get stuck for good',s5.e.first,!s5.e.first);
  const ends=new Array(8).fill(0),e=sea({N:8,K:1,rule:'eps'},rng(3));for(let i=0;i<60;i++)ends[e.episode().path.at(-1)]++;t('random paths end in the left half',ends.join(' '),ends[0]+ends[1]+ends[2]+ends[3]>44)}
{ // 6. information gain
  const{curious,fade}=await S('gain'),q=src('gain'),TH=eval(q.match(/TH=(\[.*?\])/)[1]),go=(rule,s,seed)=>{const a=curious(TH,[.3,.3,.3,s],rule,rng(seed*7+1));for(let i=0;i<100;i++)a.press();return a.n},E=go('error',1.5,1),G=go('gain',1.5,1);
  t('model error: most presses on D, C once',[...E].join(' '),E[3]>=80&&E[2]===1);t('information gain: spread over all',[...G].join(' '),G[3]<35&&Math.min(...G)>12);const m=['error','gain'].map(r=>avg(60,k=>go(r,1.5,k+20)[3]));t('average presses on D over 60 runs',m.map(f1).join(' '),m[0]>70&&m[1]<30);
  const c=[.1,.3,.5,1].map(s=>go('error',s,1)[3]);t('challenge: low noise gives fewer than 25',c.join(' '),c[1]<25&&c[2]>=25);const F=fade(1.5,40,3000,rng(2));t('bonus at press 40 as a share of press 1: error, gain',[F.E[39]/F.E[0],F.G[39]/F.G[0]].map(v=>v.toFixed(2)).join(' '),F.E[39]/F.E[0]>.55&&F.G[39]/F.G[0]<.12)}
{ // x. features
  const{linucb,SPOTS,truth,BEST,features}=await S('features'),R=(kind,beta)=>avg(24,k=>{const l=linucb({kind,beta},rng(k+1));for(let i=0;i<200;i++)l.step();return l.regret});
  t('135 spots, 24 features',[SPOTS.length,features.shared[0].length].join(' '),SPOTS.length===135&&features.shared[0].length===24);const s=[0,.5,2].map(b=>R('shared',b)),c=[.5,.8,1,2].map(b=>R('table',b));t('shared: 0, .5, 2',s.map(f1).join(' '),s[1]<12&&s[0]>60&&s[2]>40);t('counts are worse at every weight tried',c.map(f1).join(' '),Math.min(...c)>2.5*s[1]);
  const go=(kind,beta,n)=>{const l=linucb({kind,beta},rng(1));for(let i=0;i<n;i++)l.step();return l},a=go('shared',.5,30),b=go('table',.5,30);const ka=a.pick(),kb=b.pick();t('after 30 tries: shared on the best hill, counts on a fairly good spot',[truth(...SPOTS[ka]),truth(...SPOTS[kb]),BEST].map(v=>v.toFixed(2)).join(' '),truth(...SPOTS[ka])>.8*BEST&&truth(...SPOTS[kb])<.75*BEST&&truth(...SPOTS[kb])>.4*BEST);
  let good=0;for(let i=0;i<24;i++){const l=linucb({kind:'shared',beta:.5},rng(i+1));for(let j=0;j<30;j++)l.step();good+=truth(...SPOTS[l.pick()])>.75*BEST}t('text: 22 of 24 runs are on the best hill after 30 tries',good,good===22);
  const w=go('shared',.5,3),k=w.pick(),near=SPOTS.findIndex(p=>Math.abs(Math.hypot(p[0]-SPOTS[k][0],p[1]-SPOTS[k][1])-.25)<.01),v0=w.wide(near);w.tell(k,0);t('one try lowers the bonus next door',[v0,w.wide(near)].map(v=>v.toFixed(2)).join(' '),w.wide(near)<.8*v0);
  const big=go('table',1.5,135);let used=0;big.n.forEach(v=>used+=v>0);t('counts with a large weight test spot after spot',`${used} spots in 135 tries`,used>60)}
process.exit(bad?1:0);
