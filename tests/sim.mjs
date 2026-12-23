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
process.exit(ok?0:1)
