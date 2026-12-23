// Checks the demo math in Node, with a stub for the 3D module.
import {readFileSync} from 'fs';
const src=f=>readFileSync(new URL('../js/demos/'+f,import.meta.url),'utf8').replace(/^import .*$/gm,'').replace(/export default/g,'').replace(/export /g,'').replace(/^\w+\.view=.*$/gm,'');
const R=readFileSync(new URL('../js/stage.js',import.meta.url),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','');
const load=(f,names,pre='')=>new Function(R+pre+src(f)+`;return{${names}}`)();
const c=load('compound.js','simulate'),g=load('goals.js','wander,pairs,run'),d=load('dagger.js','roll,nn,demoSet,score,expert'),f=load('flow.js','sample','const MU=.75,SD=.13,MUG=.32,pdf=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI));');
let ok=true;const t=(n,v,b)=>{ok&&=b;console.log(b?'ok  ':'FAIL',n,v)};
const ex=(e,T)=>{let s=0;for(let i=1;i<=T;i++)s+=1-(1-e)**i;return s};
for(const T of[100,200])t('tightrope matches formula T='+T,[c.simulate(.01,0,T,20000,1)[T].toFixed(1),ex(.01,T).toFixed(1)].join(' vs '),Math.abs(c.simulate(.01,0,T,20000,1)[T]-ex(.01,T))/ex(.01,T)<.04);
t('recovery makes it near linear',c.simulate(.01,.2,200,5000,1)[200].toFixed(1),c.simulate(.01,.2,200,5000,1)[200]<12);
const W=g.wander(120);const rate=(n,m)=>{const D=g.pairs(W.slice(0,n),m);let h=0,N=0;for(let x=-1.6;x<=1.6;x+=.4)for(let z=-1;z<=1;z+=.4){N++;const e=g.run(D,[x,z],m).at(-1);if(Math.hypot(e[0]-x,e[1]-z)<.15)h++}return h/N};
for(const n of[6,20,60,100])console.log('  goals reached n='+n,rate(n,'any').toFixed(2));
t('relabeled goals reach most of table',rate(100,'any').toFixed(2),rate(100,'any')>.8);t('few trajectories fail',rate(6,'any').toFixed(2),rate(6,'any')<.5);
for(const[m,G]of[['one',[1.5,-.7]],['one',[1.2,.9]],['any',[1.2,.9]],['any',[-.2,-.9]]]){const e=g.run(g.pairs(W.slice(0,100),m),G,m).at(-1);console.log('  walkthrough',m,G,'ends',e.map(v=>v.toFixed(2)).join(),'dist',Math.hypot(e[0]-G[0],e[1]-G[1]).toFixed(2))}
for(const G of[[1.4,.4],[.6,.4],[.4,-.8],[1.6,1],[-.8,-1]]){const e=g.run(g.pairs(W.slice(0,6),'any'),G,'any').at(-1);console.log('  walkthrough n=6 dist',G,Math.hypot(e[0]-G[0],e[1]-G[1]).toFixed(2))}
for(const gate of[null,1]){let D=d.demoSet(false),h=[d.score(D,.03)];for(let r=0;r<5;r++){const o=d.roll(d.nn(D),.03,31+r,gate);D=D.concat(gate?o.lab:o.P.filter((_,i)=>i%2==0).map(a=>[...a,...d.expert(...a)]));h.push(d.score(D,.03))}t('dagger '+(gate?'gated':'label'),h.map(v=>v.toFixed(3)).join(' '),h[5]<h[0]*.6)}
t('messy demos beat clean',d.score(d.demoSet(true),.03).toFixed(3)+' vs '+d.score(d.demoSet(false),.03).toFixed(3),d.score(d.demoSet(true),.03)<d.score(d.demoSet(false),.03)*.6);
let s=0;for(let k=0;k<8;k++)s+=d.roll(d.expert,.03,900+k).dev;console.log('  expert itself',(s/8).toFixed(3));
for(const n of[1,2,4,10,20,50]){let k=0;const u=new Function(R+'return rng(5)')();for(let i=0;i<4000;i++)if(Math.abs(f.sample(u.normal(),n).at(-1))<.32)k++;console.log('  flow n='+n,'crash',(k/4000).toFixed(3))}
// ---- claims made in the walkthrough text ----
const at=(e,r,T)=>c.simulate(e,r,T,20000,1)[T];
t('clip 2: double T, about 4x the mistakes',(at(.001,0,200)/at(.001,0,100)).toFixed(2),Math.abs(at(.001,0,200)/at(.001,0,100)-4)<.4);
t('clip 2: with recovery, about 2x',(at(.001,.2,200)/at(.001,.2,100)).toFixed(2),Math.abs(at(.001,.2,200)/at(.001,.2,100)-2)<.3);
t('clip 2: challenge can be solved, and not at the start value',[at(.0002,0,400).toFixed(1),at(.005,0,400).toFixed(0)],at(.0002,0,400)<18&&at(.005,0,400)>100);
const go=(n,m,G)=>{const D=g.pairs(W.slice(0,n),m),e=g.run(D,G,m).at(-1);return[Math.hypot(e[0]-G[0],e[1]-G[1]),D.filter(q=>Math.abs(q[2]-G[0])<.1&&Math.abs(q[3]-G[1])<.1).length]};
{const a=go(100,'one',[1.5,-.7]),b=go(100,'one',[-.2,-.9]),e=go(100,'any',[-.2,-.9]),f=go(100,'any',[1.2,.9]),h=go(100,'any',[-1.4,-1.1]),k=go(6,'any',[1,-1]);
t('clip 4: one task reaches its goal, not another',[a[0].toFixed(2),b[0].toFixed(2)],a[0]<.15&&b[0]>.5);t('clip 4: relabeled policy reaches both',[e[0].toFixed(2),f[0].toFixed(2)],e[0]<.15&&f[0]<.15);
t('clip 4: seen goal, unseen pair, fails',[h[0].toFixed(2),h[1]],h[0]>.5&&h[1]>0);t('clip 4: bare patch fails with 6 runs',[k[0].toFixed(2),k[1]],k[0]>.5&&k[1]===0)}
const dag=(rec,nz)=>{let D=d.demoSet(rec);const h=[d.score(D,nz)];for(let r=0;r<5;r++){const o=d.roll(d.nn(D),nz,31+r);D=D.concat(o.P.filter((_,i)=>i%2==0).map(a=>[...a,...d.expert(...a)]));h.push(d.score(D,nz))}return h};
{const m=dag(true,.06),q=dag(false,.06);t('clip 5: big pushes, DAgger beats messy demos',[m[0].toFixed(3),m[5].toFixed(3),q[5].toFixed(3)],m[5]<m[0]*.85&&q[5]<m[0]);t('clip 5: no push, cloning is perfect',d.score(d.demoSet(false),0).toFixed(3),d.score(d.demoSet(false),0)<.01)}
{const j=load('joints.js','fit,draw,path,crash'),u=new Function(R+'return rng(9)')(),J=j.fit(.5,u).J,b=(h,J_=J)=>{let k=0;for(let i=0;i<3000;i++)k+=j.crash(j.path(j.draw(J_,h,u)))>=0;return k/3000},one=j.fit(0,u).J;
t('clip 3: independent picks hit half the time',b('indep').toFixed(2),Math.abs(b('indep')-.5)<.06);t('clip 3: one after the other does not',b('chain').toFixed(2),b('chain')<.03);t('clip 3: one consistent route, independent is fine',b('indep',one).toFixed(2),b('indep',one)<.03)}
{const{rates}=await import('../js/demos/chunksim.js'),rn=new Function(R+'return rng')(),q=K=>{const r=rates(K,rn,3000);return[r.hit,r.miss,r.hit+r.miss]},a=q(1),m=q(22),z=q(50);
t('2026: short chunks hit the mug, long ones miss the box',[a,m,z].map(v=>v.map(x=>x.toFixed(2)).join('/')).join('  '),a[0]>.3&&a[1]<.02&&z[1]>.15&&z[0]<.05&&m[2]<a[2]/2&&m[2]<z[2]*.7)}
// ---- quizzes: answer length must not give the answer away ----
{const txt=readFileSync(new URL('../js/content/lecture2.js',import.meta.url),'utf8').replace(/^import \{labs\}.*$/m,'const labs={};').replace('export default','return ');const L=new Function(txt)(),k=[0,0,0];
for(const p of Object.values(L).filter(p=>p.practice))for(const q of[...p.practice,...p.job])if(q.o){if(q.o.filter(o=>o[1]).length!==1)throw Error('needs one right answer: '+q.q);const n=q.o.find(o=>o[1])[0].length;k[q.o.filter(o=>o[0].length<n).length]++}
const N=k[0]+k[1]+k[2];t('right answer is shortest/middle/longest',k.join('/'),Math.max(k[0],k[2])<=N*.5)}
process.exit(ok?0:1)
