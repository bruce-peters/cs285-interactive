// Guest talk 4: every number that the page or the demo claims.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const G=await import(new URL('demos/g4-ask.sim.js',J));let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
const W=[.9,-.436],H=['info','volume','random'],R=(h,n,s)=>G.interview(h,n,W,rng(s)).out;
const a=H.map(h=>{let m=0;for(let s=1;s<=400;s++)m+=R(h,5,s).at(-1).off/400;return m});t('5 questions, average of 400 runs: 8, 14 and 22 degrees off',a,a.map(Math.round).join()==='8,14,22');
const o=R('info',5,793).at(-1).off;t('the run in step 3: 7 degrees',o,Math.round(o)===7);
{const q=R('volume',6,793).at(-1),[x,y]=G.PAIRS[q.k].map(i=>G.PATHS[i]);t('step 4: the next question shows two paths that look almost the same, and the person is 65% sure',[Math.hypot(x[0]-y[0],x[1]-y[1]),q.sure],Math.hypot(x[0]-y[0],x[1]-y[1])<.5&&q.sure<.66)}
// identical paths: best score for volume removal, 0 bits of information
const p=.5,vol=1-p*p-(1-p)**2,B=G.flat(),best=Math.max(...G.PAIRS.map((_,k)=>G.score(B,k).volume));t('identical paths: volume score 0.5 is the maximum, information gain 0',[vol,best,G.H2(.5)-1],vol===.5&&best<=.5+1e-9);
t('information gain is never negative and never above 1 bit',[Math.min(...G.PAIRS.map((_,k)=>G.score(B,k).info)),Math.max(...G.PAIRS.map((_,k)=>G.score(B,k).info))],G.PAIRS.every((_,k)=>{const s=G.score(B,k).info;return s>-1e-9&&s<=1}));
// the shortcut formula agrees with the expected drop in entropy of the belief
{let B=G.flat();for(const k of[3,500,900])B=G.bayes(B,G.PAIRS[k],k%2===0);const k=321,s=G.score(B,k),d=G.bits(B)-(s.p*G.bits(G.bayes(B,G.PAIRS[k],true))+(1-s.p)*G.bits(G.bayes(B,G.PAIRS[k],false)));t('gain = expected drop of the entropy of the belief',[s.info,d],Math.abs(s.info-d)<1e-9)}
t('practice: 0.469, 0.531, 0.667',[G.H2(.9),1-G.H2(.9),.4/.6],Math.abs(1-G.H2(.9)-.531)<.001);
process.exit(bad?1:0);
