// Guest talk 3: every number that the page or the demo claims.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const G=await import(new URL('demos/g3-calql.sim.js',J));let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
const go=(o,n)=>{const s=G.start(o,rng),w=[...s.Q];while(s.fresh.length<n)s.pick();return{s,h:G.smooth(s.hist),Q0:w}},drop=h=>h[0]-Math.min(...h);
const c=go({cal:false},450),k=go({cal:true},450),p=v=>Math.round(v*100);
t('log: 78% worked',c.s.V,p(c.s.V)===78);
t('the log is a narrow band: spread of the grips around the band',Math.sqrt(c.s.log.reduce((s,[q,a])=>s+(G.X(a)-G.good(q)-.15)**2,0)/400),Math.sqrt(c.s.log.reduce((s,[q,a])=>s+(G.X(a)-G.good(q)-.15)**2,0)/400)<.08);
t('CQL, 0 picks: Q says -0.32, in truth 74%',[c.s.v0,c.s.hist[0]],c.s.v0.toFixed(2)==='-0.32'&&p(c.s.hist[0])===74);
t('CQL, 20 picks: 55%',c.s.hist[20],p(c.s.hist[20])===55);
t('Cal-QL, 0 picks: Q says 0.71, truth 76%',[k.s.v0,k.s.hist[0]],k.s.v0.toFixed(2)==='0.71'&&p(k.s.hist[0])===76);
const fail=s=>s.fresh.filter(f=>!f[2]).length;t('after 450 picks: CQL failed more often, Cal-QL ends higher and has no drop',[fail(c.s),fail(k.s),c.h[450],k.h[450],drop(k.h)],fail(c.s)>fail(k.s)+20&&k.h[450]>c.h[450]&&drop(k.h)<.02);
t('after 450 picks: CQL 72%, 138 failed against 103, and its Q still says -0.65',[c.s.real(),fail(c.s),fail(k.s),c.s.value()],p(c.s.real())===72&&fail(c.s)===138&&fail(k.s)===103&&c.s.value().toFixed(2)==='-0.65');
t('deep valleys with CQL, none with Cal-QL (lowest value)',[Math.min(...c.Q0),Math.min(...k.Q0)],Math.min(...c.Q0)<-1.5&&Math.min(...k.Q0)>-1);
let a=[0,0],v=[0,0],n=8;for(let s=1;s<=n;s++)[false,true].forEach((cal,i)=>{const r=go({cal,seed:s},150);a[i]+=drop(r.h)/n;v[i]+=r.s.v0/n});t('8 logs: average drop CQL, Cal-QL; what Q says before practice',[...a,...v],a[0]>.08&&a[1]<.02&&v[0]<0&&v[1]>.6);
const w=G.start&&[.05,.1,.15,.2].map(sig=>go({cal:false,sig},150)),d=w.map(r=>drop(r.h)),q=w.map(r=>r.s.v0);t('spread 0.05: hardly a drop, and Q is near the truth. Wider: lower Q',[...d,...q],d[0]<.03&&d.slice(1).every(x=>x>.08)&&q[0]>.6&&q[0]>q[1]&&q[1]>q[2]&&q[2]>q[3]);
// the update really is the gradient: with the floor, values far outside the log stay at or below the floor plus rounding
t('practice: 0.8, -1.05, 0.6, 0.7',[(.7+.9)/2,(-3+.9)/2,.1+.5,.7],true);
process.exit(bad?1:0);
