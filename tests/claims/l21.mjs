// Every number or claim in the Lecture 21 demo texts, checked against the simulations.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const S=n=>import(new URL(`demos/l21-${n}.sim.js`,J)),src=n=>readFileSync(new URL(`demos/l21-${n}.js`,J),'utf8');
let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
{ // 1. search
  const{blind,path,bestP,update,prior,plan,move,PEGS,T,START}=await S('search');const b=blind(1,1)[T],c=blind(.5,1)[T],P=path(1),Q=path(.6);
  t('always right 50%, coin flip 59%, and 0.5 is the best chance',[b,c,...bestP(1)],Math.abs(b-.5)<1e-9&&Math.abs(c-.59)<.005&&bestP(1)[1]===.5);t('memory: always found, in 9 pokes at most',[P.f[8],P.f[9],P.xs.join('')],P.f[8]<.999&&P.f[9]>.999);
  t('clears one side first, then the other',P.xs.slice(0,10).join(''),P.xs.slice(0,10).join('')==='3210123456'||P.xs.slice(0,10).join('')==='3456543210');t('dull finger: end spot poked twice before it turns, found 80%',[Q.xs.join(''),Q.f[T]],/^3210012|^3456654|66|00/.test(Q.xs.join(''))&&Math.abs(Q.f[T]-.8)<.01);
  let p=1;while(path(p).f[T]>bestP(1)[0]&&p>.2)p=Math.round((p-.05)*100)/100;t('challenge: memory drops to 59% at feel about .4',[p,path(.4).f[T],path(.35).f[T],bestP(.4)[1]],p>=.35&&p<=.4);
  // the exact numbers against 20,000 played searches
  const u=rng(3);let h=[0,0];const n=20000;for(let i=0;i<n;i++)for(const m of[0,1]){const peg=PEGS[Math.floor(u()*6)];let x=START,k=0,hit=false;for(;k<T&&!hit;k++){x=m?Q.xs[k+1]:move(x,u()<.5?1:-1);hit=x===peg&&u()<.6}h[m]+=hit/n}
  t('played searches agree (feel .6: coin flip, memory)',[...h,blind(.5,.6)[T],Q.f[T]],Math.abs(h[0]-blind(.5,.6)[T])<.012&&Math.abs(h[1]-Q.f[T])<.012);
  let bb=update(prior(),2,.6);t('belief adds up to 1, poked spot less likely, not ruled out',[bb.reduce((a,c)=>a+c),bb[2],bb[4]],Math.abs(bb.reduce((a,c)=>a+c)-1)<1e-12&&bb[2]>0&&bb[2]<1/6&&bb[4]>1/6)}
{ // 2. preferences
  const A=await S('prefs'),D=A.ask(A.base,200,rng(1)),r=A.reward(A.fit(D)),o=b=>A.optimise(r,b),[a3,a1]=[o(.3),o(.1)];const mean=P=>{let a=0,b=0;P.forEach((v,k)=>{const[x,y]=A.at(k);a+=v*x;b+=v*y});return[a,b]};
  t('beta .3: both rewards up',[a3.learned,a3.true],a3.learned>1&&a3.true>1);t('beta .1: learned very high, true below the start, answers in the corner',[a1.learned,a1.true,...mean(a1.p)],a1.learned>5&&a1.true<-1&&Math.min(...mean(a1.p))>.9);
  let neg=0;for(let i=1;i<=300;i++)neg+=A.optimise(A.reward(A.fit(A.ask(A.base,200,rng(1000+i)))),.1).true<0;t('beta .1 ends worse than before RL in about 7 of 10 random sets',neg/300,neg/300>.63&&neg/300<.77);
  const B=eval(src('prefs').match(/BS=(\[.*?\])/)[1]),cur=B.map(o),top=cur.map(q=>q.true).indexOf(Math.max(...cur.map(q=>q.true)));t('learned keeps rising, true turns; challenge answer',[B[top],...cur.map(q=>q.true)],cur.every((q,i)=>!i||q.learned>=cur[i-1].learned)&&B[top]===.3&&cur.at(-1).true<-1);
  const u=rng(51);let E=[...D,...A.ask(a1.p,100,u,A.base)];const n1=A.optimise(A.reward(A.fit(E)),.1),r1=A.reward(A.fit(E));t('100 new comparisons: good again at the same beta, corner drops',[n1.true,r.at(-1),r1.at(-1)],n1.true>1&&r1.at(-1)<r.at(-1)-3);let L=n1;for(let i=0;i<4;i++){E=[...E,...A.ask(L.p,100,u,A.base)];L=A.optimise(A.reward(A.fit(E)),.1)}t('a few more rounds: better still',L.true,L.true>n1.true);
  const K=[1,2,3,4].map(s=>A.optimise(A.reward(A.fit(A.ask(A.base,1000,rng(s)))),.1).true);t('1,000 old comparisons do not protect you at beta .1',K,K.every(v=>v<0));
  // the closed form really is the best trade: random small changes only lower E[r] - beta KL
  const val=p=>{let s=0;p.forEach((v,k)=>{if(v>0)s+=v*r[k]-.3*v*Math.log(v/A.base[k])});return s},v0=val(a3.p),w=rng(4);let up=0;for(let i=0;i<50;i++){const p=a3.p.map(v=>v*Math.exp(.05*w.normal())),z=p.reduce((a,b)=>a+b);if(val(p.map(v=>v/z))>v0+1e-9)up++}t('closed-form policy is a maximum',up,up===0)}
{ // 3. dialogue
  const G=await S('dialog'),run=(n,seed,c,look,care)=>{const L=G.learn(G.logs(n,rng(seed)),c,look,care);return{L,promise:Math.max(...L.Q(G.S0).filter(v=>v!=null)),s:G.score(s=>G.pick(L.Q(s)),c)}},E=G.exact(.1),opt=G.score(s=>G.pick(E.Q(s)),.1);
  t('best possible at cost .1, value of asking about .6',[...opt,...E.Q(G.S0)],Math.abs(opt[0]-.617)<.005&&E.Q(G.S0)[0]>.6&&E.Q(G.S0)[0]>.4);const one=run(10000,1,.1,1,0),f=run(10000,1,.1,99,0);t('single-reply bot hands over the popular tool at once',[G.pick(one.L.Q(G.S0)),one.s[1],one.s[2]],G.pick(one.L.Q(G.S0))===2&&one.s[2]===0);t('Q over the dialogue asks first',[G.pick(f.L.Q(G.S0)),f.s[0],f.s[2]],G.pick(f.L.Q(G.S0))<2&&f.s[0]>.45);
  const a=run(1000,1,.1,99,0),b=run(1000,1,.1,99,.3);t('1,000 dialogues: promises .73, gets .35',[a.promise,a.s[0]],Math.abs(a.promise-.73)<.006&&Math.abs(a.s[0]-.35)<.006);t('careful: promises less, does better',[b.promise,b.s[0]],b.promise<a.promise&&b.s[0]>a.s[0]);
  let m=[0,0];for(let s=1;s<=20;s++){m[0]+=run(1000,s,.1,99,0).s[0]/20;m[1]+=run(1000,s,.1,99,.3).s[0]/20}t('the same on average over 20 logs',m,m[1]>m[0]+.05);
  let stop=0;for(let c=2;c<=40;c+=2)if(G.pick(run(10000,1,c/100,99,.3).L.Q(G.S0))>=2){stop=c/100;break}const ex=[];for(let c=2;c<=40;c+=2)if(G.pick(G.exact(c/100).Q(G.S0))>=2){ex.push(c/100);break}t('challenge: careful bot stops asking at cost, exact answer',[stop,...ex],stop>.1&&stop<=.26&&ex[0]>=.2&&ex[0]<=.26);
  // exact score against 20,000 played dialogues
  const u=rng(9);let R=0;for(let i=0;i<20000;i++){let q=u(),w=0;while(w<3&&(q-=G.P0[w])>0)w++;let s=G.S0;for(;;){const a=G.pick(E.Q(s));if(a>=2){R+=(a-2===w)/20000;break}R-=.1/20000;s=G.next(s,a,u()<G.WRONG?1-G.TOOLS[w][a]:G.TOOLS[w][a])}}t('played dialogues agree with the exact value',[R,opt[0]],Math.abs(R-opt[0])<.012)}
{ // x. tokens
  const T=await S('tokens'),run=(o,seed)=>{const m=T.fresh(),u=rng(seed);for(let i=0;i<200;i++)T.update(m,{K:8,lr:1,...o},u);return T.stats(m)},s0=T.stats(T.fresh());let z=0;T.REFP.p.forEach(r=>r.forEach(v=>z+=v));
  t('100 answers add up to 1, 22% right, 8 right tiles',[z,s0.acc],Math.abs(z-1)<1e-9&&Math.abs(s0.acc-.22)<.006);const a=run({base:1,beta:0,free:0},1);t('group average: 99% right, one kind of answer',[a.acc,a.kinds],a.acc>.985&&a.kinds<1.15);const b=run({base:1,beta:.2,free:0},1);t('KL .2: about 85% right, several kinds',[b.acc,b.kinds],Math.abs(b.acc-.85)<.02&&b.kinds>4);
  const N=(base,free)=>T.noise(T.fresh(),{K:8,base,beta:0,free},rng(3),400),r=N(0,10)/N(1,10);t('10 free points and no average: about 27 times noisier',r,Math.abs(r-27)<1);const d=run({base:0,beta:0,free:10},1);t('and the run of the walk ends badly',d.acc,d.acc<.1);let lost=0;for(let k=1;k<=300;k++)lost+=run({base:0,beta:0,free:10},k).acc<.5;t('it ends badly in about 2 of 3 runs',lost/300,Math.abs(lost/300-.667)<.05);const e=run({base:1,beta:.05,free:10},2),f=run({base:1,beta:.05,free:0},2);t('with the average, free points change nothing',[e.acc,f.acc],Math.abs(e.acc-f.acc)<1e-9);
  const ok=[];for(let k=0;k<=30;k++){const q=run({base:1,beta:k*.02,free:10},1);if(q.acc>=.75&&q.kinds>=5)ok.push((k*.02).toFixed(2))}t('challenge: weights that reach 75% and 5 kinds, a range that starts above the 0.2 of step 3',ok,ok.length>=5&&+ok[0]>.2);
  // the update is the gradient: compare the average over many groups with a nudge of the exact objective
  const m=T.fresh(),G=2e5,u=rng(5),c={a:m.a.slice(),b:m.b.map(r=>r.slice())};T.update(c,{K:G,lr:1,base:1,beta:.2,free:0},u);const obj=q=>{const s=T.stats(q);return s.acc-.2*s.kl},h=1e-4,nud=i=>{const p=T.fresh(),q=T.fresh();p.a[i]+=h;q.a[i]-=h;return(obj(p)-obj(q))/2/h};t('sampled gradient against a nudge of the exact objective',[c.a[3]-m.a[3],nud(3),c.a[0]-m.a[0],nud(0)],Math.abs(c.a[3]-m.a[3]-nud(3))<.004&&Math.abs(c.a[0]-m.a[0]-nud(0))<.004)}
{ // numbers in the page text
  t('5 tries, belief, tokens, sigmoid',[1-.5**5,.2/.7,Math.exp(-.9),1/(1+Math.exp(-1)),1/(1+Math.exp(-3))],1)}
process.exit(bad?1:0);
