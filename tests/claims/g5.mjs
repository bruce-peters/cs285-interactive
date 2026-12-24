// Guest talk 5: every number that the page or the demo claims.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const G=await import(new URL('demos/g5-shortcut.sim.js',J));let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(4):x).join(' '):v)};
const hit=(n,k,tr=7)=>G.judge(n,k,tr,rng(1)).hit;
t('plain flow: 128 calls 0.1%, 1 call all hit',[hit(128,'flow'),hit(1,'flow')],hit(128,'flow')<.0015&&hit(1,'flow')===1);
t('shortcut: 1 call 1.9%',hit(1,'cut'),(hit(1,'cut')*100).toFixed(1)==='1.9');
t('6 of 7 doublings: 1 call 75%, 8 calls 0.3%',[hit(1,'cut',6),hit(8,'cut',6)],Math.round(hit(1,'cut',6)*100)===75&&(hit(8,'cut',6)*100).toFixed(1)==='0.3');
const c=[1,2,4,8],F=c.map(n=>hit(n,'flow'));t('at most 5%: plain flow needs 8 calls, shortcut 1',F,F[2]>.05&&F[3]<=.05&&hit(1,'cut')<=.05);
// the velocity really is the optimum of flow matching: average of x1 - x0 over pairs that pass through x at time t
{const u=rng(3);let s=0,n=0;for(let i=0;i<4e6&&n<20000;i++){const x0=u.normal(),x1=(u()<.5?-G.MU:G.MU)+G.SD*u.normal(),x=.5*x0+.5*x1;if(Math.abs(x-.3)<.01){s+=x1-x0;n++}}t('exact velocity agrees with sampled pairs, at x = 0.3, t = 0.5',[s/n,G.vel(.3,.5)],Math.abs(s/n-G.vel(.3,.5))<.03)}
{let m=0;for(const n of[1,2,4,8,16,32,64])for(const x of[-1.4,-.5,.3,.62,1.7]){const p=G.path(x,n,'cut');for(let k=0;k<n;k++)m=Math.max(m,Math.abs(G.teacher(p[k],k,n)[2]-p[k+1]))}t('one step lands where its two half steps land (largest gap)',m,m<.02)}
t('with no training past the smallest step, big steps are plain flow',[hit(2,'cut',0),hit(2,'flow')],Math.abs(hit(2,'cut',0)-hit(2,'flow'))<.002);
{const u=rng(5);let e=0;for(let i=0;i<500;i++){const x=u.normal();e+=Math.abs(G.path(x,1,'cut').at(-1)-G.path(x,128,'flow').at(-1))/500}t('average distance between 1 shortcut call and 128 flow calls',e,e<.02)}
t('practice: 0.1, -0.2, 6, 1.1',[(-.4+.6)/2,G.vel(.2,0),Math.log2(64),(1-3)*.2+3*.5],Math.abs(G.vel(.2,0)+.2)<1e-9);
process.exit(bad?1:0);
