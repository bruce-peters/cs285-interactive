// Guest talk 1: every number that the page or the demo claims.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const G=await import(new URL('demos/g1-dpo.sim.js',J));let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
const pol=(n,b,s,w=true)=>G.softmax(G.train(G.ask(n,rng(1)),b,s,w)),mx=p=>Math.max(...p);
t('before training: mostly slow, below 0.6 m/s most of the time',G.REF.slice(0,5).reduce((a,b)=>a+b),G.REF.slice(0,5).reduce((a,b)=>a+b)>.5);
t('the person likes 0.8 m/s best',G.SPEED(G.LIKE.indexOf(mx(G.LIKE))),G.SPEED(G.LIKE.indexOf(mx(G.LIKE)))===.8);
const a=G.stats(G.REF).speed,b=G.stats(pol(2000,1,10)).speed,c=G.stats(pol(2000,1,1200)).speed;t('10 steps already move towards 0.8, 1200 further',[a,b,c],a<b&&b<c&&c<.8);
const p=pol(2000,1,1200),q=G.best(1);t('red bars land close to the yellow marks (largest gap)',mx(p.map((v,i)=>Math.abs(v-q[i]))),mx(p.map((v,i)=>Math.abs(v-q[i])))<.06);
const P=pol(20000,1,1200);t('with 20,000 pairs even closer',mx(P.map((v,i)=>Math.abs(v-q[i]))),mx(P.map((v,i)=>Math.abs(v-q[i])))<.02);
const r=G.implicit(G.train(G.ask(2000,rng(1)),1),1),m=r.reduce((s,v,i)=>s+v*G.REF[i],0),e=r.map((v,i)=>Math.abs(v-m-G.LIKE[i]));t('hidden reward follows the likes; worst at high speeds',[mx(e.slice(0,9)),mx(e.slice(9))],mx(e.slice(0,9))<.35&&mx(e.slice(9))>mx(e.slice(0,9)));
t('high speeds are rarely compared: share of 1.0 m/s and more',G.REF.slice(9).reduce((a,b)=>a+b),G.REF.slice(9).reduce((a,b)=>a+b)<.07);
const n=pol(2000,1,1200,false);t('no weight: almost all on one speed',mx(n),mx(n)>.99);
const f=[5,2,1,.5,.2].map(b=>mx(pol(20,b,1200)));t('20 comparisons: 89% on one speed at beta 0.2, below 50% only at beta 5',f,Math.round(f[4]*100)===89&&f[0]<.5&&f.slice(1).every(v=>v>.5));
const l=[5,.2].map(b=>G.stats(pol(20,b,1200)).like);t('and it costs some liking',l,l[0]<l[1]);
t('loss at the start = log 2',G.loss(G.LREF,G.table(G.ask(200,rng(1))),1),Math.abs(G.loss(G.LREF,G.table(G.ask(200,rng(1))),1)-Math.LN2)<1e-9);
// the gradient step is the gradient of the loss
{const c=G.table(G.ask(300,rng(2))),th=G.LREF.map((v,i)=>v+.1*Math.sin(i)),s=G.step(th,c,.7,1),g=th.map((_,i)=>{const A=[...th],B=[...th];A[i]+=1e-5;B[i]-=1e-5;return-(G.loss(A,c,.7)-G.loss(B,c,.7))/2e-5});const d=Math.max(...g.map((v,i)=>Math.abs(v-(s[i]-th[i]))));t('step equals the numerical gradient',d.toExponential(1),d<1e-6)}
t('practice: 0.405 and 0.881 and 0.99995',[Math.log(1+Math.exp(-(.5*Math.log(2)-.5*Math.log(.5)))),1/(1+Math.exp(-2)),1/(1+Math.exp(-10))],Math.abs(Math.log(1.5)-Math.log(1+Math.exp(-Math.log(2))))<1e-9&&Math.abs(1/(1+Math.exp(-2))-.881)<.001);
process.exit(bad?1:0);
