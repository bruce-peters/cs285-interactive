// Every number or claim in the Lecture 18 demo texts, checked against the simulations.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const S=n=>import(new URL(`demos/l18-${n}.sim.js`,J));
let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
{ // 1. joint
  const{px,need,estimate,lik,joint,rho}=await S('joint');
  const xs=Array.from({length:201},(_,i)=>-1.5+i*.015),humps=k=>{const p=xs.map(x=>px(x,k));return p.filter((v,i)=>i&&i<200&&v>p[i-1]&&v>p[i+1]).length};
  t('two humps at bend 3, one at bend .5',[humps(3),humps(.5)],humps(3)===2&&humps(.5)===1);
  let area=0;for(const x of xs)area+=px(x,3)*.015;t('p(x) adds up to 1',area,Math.abs(area-1)<.002);
  t('any z above .5 fits x = .75, z below .25 does not',[lik(.75,.5,3),lik(.75,2,3),lik(.75,.25,3)],lik(.75,.5,3)>.75*lik(.75,2,3)&&lik(.75,.25,3)<.55*lik(.75,2,3));
  const e1=estimate(.75,3,1,1000,rng(3)),e10=estimate(.75,3,10,1000,rng(3));t('1 number, 1000 draws: settles at 1',e1.ratio,Math.abs(e1.ratio-1)<.05);t('10 numbers: estimate near 0, over a million draws needed',[e10.ratio,need(.75,3,10)],e10.ratio<.05&&need(.75,3,10)>1e6);
  const lim=x=>{let d=1;while(need(x,3,d+1)<=1e4)d++;return d};t('challenge: 10,000 draws allow this many hidden numbers at x=.75 and .4',[lim(.75),lim(.4)],lim(.75)===4&&lim(.4)===3);
  // the formula for the draws needed, against repeated estimates
  let s=0;const n=400;for(let i=0;i<n;i++)s+=(estimate(.75,3,2,100,rng(i+9)).ratio-1)**2;t('error formula against 400 repeats (2 numbers, 100 draws)',[Math.sqrt(s/n),Math.sqrt((rho(.75,3)**2-1)/100)],Math.abs(Math.sqrt(s/n)/Math.sqrt((rho(.75,3)**2-1)/100)-1)<.12)}
{ // 2. bound
  const B=await S('bound');let worst=0,over=-1e9;for(let m=-2.2;m<=2.2;m+=.2)for(let v=.12;v<=1.3;v+=.1)for(const x of[0,1]){const lp=B.logPx(x,.3),L=B.elbo(x,m,v,.3);over=Math.max(over,L-lp);let k=0;for(let z=-9;z<9;z+=.004){const q=B.N(z,m,v);if(q>1e-290)k+=q*(Math.log(q)-B.logJoint(x,z,.3)+lp)*.004}worst=Math.max(worst,Math.abs(L+k-lp))}
  t('no q gets above log p(x); bound + KL = log p(x) everywhere',[over,worst],over<0&&worst<1e-3);
  const lp=B.logPx(1,.3),gap=(m,v,x=1,s=.3)=>B.logPx(x,s)-B.elbo(x,m,v,s),a=B.best(1,.4,.6,.3),b=B.best(1,-.4,.6,.3);t('climb from .4 and -.4: one hump each, gap about .7',[...a,gap(...a),...b,gap(...b)],a[0]>1.2&&b[0]<-1.2&&Math.abs(gap(...a)-.73)<.01&&Math.abs(gap(...b)-.73)<.01);
  t('log p(x) and bound used in the quiz',[lp,B.elbo(1,...a,.3)],Math.abs(lp+1.42)<.006&&Math.abs(B.elbo(1,...a,.3)+2.15)<.006);
  const f=B.parts(1,1.3,.12,.3),g=B.parts(1,1.29,.23,.3);let top=-1e9;for(let m=0;m<2.2;m+=.02)top=Math.max(top,B.parts(1,m,.12,.3).fit);t('narrow q: fit near its best, entropy low, bound worse',[f.fit,top,f.H,f.fit+f.H,g.fit+g.H],top-f.fit<.1&&f.H<-.5&&f.fit+f.H<g.fit+g.H-.2);
  const c=B.best(0,1.2,.3,.3);t('upright peg: tiny gap after climbing',gap(...c,0),gap(...c,0)<.05);
  const s0=gap(1.29,.23,1,.3),s1=gap(1.29,.23,1,.2),s2=gap(...B.best(1,1.29,.23,.2),1,.2);t('challenge: noise .30 to .20 makes the gap grow, climbing brings it under .75',[s0,s1,s2],s1>s0+.2&&s2<.75)}
{ // 3. noise
  const N=await S('noise');const s=N.stats(.6,.23),R=N.repeats(.6,.23,1,20000,rng(2)),sd=a=>{const m=a.reduce((x,y)=>x+y)/a.length;return[m,Math.sqrt(a.reduce((x,y)=>x+(y-m)**2,0)/a.length)]};
  t('both right on average (formula and samples)',[N.truth(.6,.23),s.score[0],s.path[0],...sd(R.score),...sd(R.path)],Math.abs(s.score[0]-N.truth(.6,.23))<.01&&Math.abs(s.path[0]-N.truth(.6,.23))<.01&&Math.abs(sd(R.score)[1]-s.score[1])<.6);
  const right=R.score.filter(g=>g>0).length/R.score.length;t('one ball, height method: right direction this often',right,Math.abs(right-.5)<.03);t('slope method: always uphill here',Math.min(...R.path.slice(0,400)),R.path.filter(g=>g>0).length/R.path.length>.97);
  t('256 samples: spread / 16, about the slope method with 1',[s.score[1]/16,s.path[1]],Math.abs(s.score[1]/16-s.path[1])<.2);
  const n=N.stats(.6,.06);t('narrow q: height explodes, slope improves',[s.score[1],n.score[1],s.path[1],n.path[1]],n.score[1]>3*s.score[1]&&n.path[1]<s.path[1]/2);
  const e=N.stats(1.3,.23),m=k=>{let M=1;while(e[k][1]/Math.sqrt(M)>=1)M*=2;return M};t('challenge: smallest M for spread under 1',[N.truth(1.3,.23),m('path'),m('score')],Math.abs(N.truth(1.3,.23))<.3&&m('path')===32&&m('score')===256)}
{ // 4. VAE, trained exactly like the demo
  const V=await S('vae'),X=V.data(300,rng(4)),B=[0,.1,.3,1,3,10,30,100],run=(b,seed)=>{const n=V.vae(X,b,rng(seed));for(let i=0;i<3000;i++)n.step(48,i<2000?.01:.003);return{n,j:V.judge(n,X,rng(9))}};
  const r1=run(1,1),r0=run(0,1),r100=run(100,1);t('beta 1, 0, 100: share of good draws',[r1.j.good,r0.j.good,r100.j.good],r1.j.good>=.895&&r0.j.good<.8&&r100.j.good===0);
  t('beta 0 copies better, beta 100 has no KL left',[r0.n.rec,r1.n.rec,r100.n.kl],r0.n.rec<r1.n.rec/3&&r100.n.kl<.02);const c=r100.n.dec(0).x;t('beta 100 puts the cup on the plate',c,Math.hypot(c[0],c[1]-.05)<.36);
  const side=[-2,2].map(z=>r1.n.dec(z).x[0]);t('z = -2 and 2 are on different sides',side,side[0]*side[1]<0&&Math.min(...side.map(Math.abs))>.4);
  const ok=B.map(b=>[1,2,3].filter(s=>{const j=run(b,s).j;return j.good>=.9&&j.cover>=.9}).length);t('challenge: starts out of 3 that pass, per beta',ok,ok[4]===3&&ok[0]===0&&ok[1]===0&&ok[5]===0&&ok[7]===0)}
{ // x. layers
  const L=await S('layers'),M=k=>L.model(k),m=[1,2,3,4,6,8,12,16,24].map(M);t('mug hits per K',m.map(o=>o.mug),Math.abs(m[0].mug-1/3)<.02&&m[5].mug<.015);t('bound never above the true score, true never above the best',m.map(o=>o.ll-o.bound),m.every(o=>o.ll>=o.bound-1e-3&&o.best>=o.ll-1e-3));
  t('more layers close both gaps',m.map(o=>o.best-o.bound),m.every((o,i)=>!i||o.bound>m[i-1].bound&&o.ll>m[i-1].ll-1e-3));t('challenge: 6 layers under 3%, 12 layers within .1',[m[3].mug,m[4].mug,m[5].best-m[5].bound,m[6].best-m[6].bound],m[3].mug>.03&&m[4].mug<.03&&m[5].best-m[5].bound>.1&&m[6].best-m[6].bound<.1);
  const u=rng(1);let h=0;for(let i=0;i<4000;i++)h+=Math.abs(L.chain(m[3],u).at(-1))<.35;t('4000 sampled chains agree with the grid (K = 4)',[h/4000,m[3].mug],Math.abs(h/4000-m[3].mug)<.015)}
{ // numbers in the page text
  t('Jensen: 1 and 100',[Math.log(50.5),Math.log(100)/2],Math.abs(Math.log(50.5)-3.92)<.005&&Math.abs(Math.log(100)/2-2.30)<.005);t('KL both ways',[.5*Math.log(2)+.5*Math.log(2/3),.25*Math.log(.5)+.75*Math.log(1.5)],1);t('.4^8 of 10,000',1e4*.4**8,Math.abs(1e4*.4**8-6.55)<.01);t('KL of N(1,.25)',.125+Math.log(2),1)}
process.exit(bad?1:0);
