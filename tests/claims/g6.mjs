// Guest talk 6: every number that the page or the demo claims.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const G=await import(new URL('demos/g6-divide.sim.js',J));let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
const S=G.id(0,G.T),true_=G.GAM**G.T,v=(h,r,s,seed=4)=>G.run(h,r,s,rng(seed))[S],H=[1,8,'mid','max'];
t('true value of the start 0.142',true_,true_.toFixed(3)==='0.142');
const need=H.map(h=>{let r=0;while(Math.abs(v(h,r,0)-true_)>1e-9)r++;return r});t('rounds for 64 steps: 64, 8, 7, 7, as the demo says',need,need.join()==='64,8,7,7'&&need.every((n,i)=>n===G.needed(H[i])));
{const V=G.run(1,7,0,rng(4));t('1 step: after 7 rounds exactly 7 places know the goal',[...Array(G.T)].filter((_,i)=>V[G.id(i,G.T)]>0).length,[...Array(G.T)].filter((_,i)=>V[G.id(i,G.T)]>0).length===7)}
{const L=[1,2,3,4,5,6,7].map(r=>{const V=G.run('mid',r,0,rng(4));let d=0;while(d<G.T&&V[G.id(G.T-d-1,G.T)]>0)d++;return d});t('halves: known distance doubles each round',L,L.join()==='1,2,4,8,16,32,64')}
t('best split point, error 0.02, 16 rounds: the goal looks 2 steps away',[v('max',16,.02),G.steps(v('max',16,.02))],Math.round(G.steps(v('max',16,.02)))===2);
{const s=H.map(h=>G.steps(v(h,64,.02)));t('error 0.02, 64 rounds: only the best split point is badly wrong',s,s[3]<10&&s.slice(0,3).every(x=>x>45&&x<80))}
{const N=40,e=[1,8,'mid','max'].map(h=>{let q=0;for(let k=1;k<=(h==='max'?8:N);k++)q+=(v(h,64,.02,k)-true_)**2/(h==='max'?8:N);return Math.sqrt(q)});t('typical error with 0.02 per stored value: halves better than 1 step, about as good as 8 steps, best split point far off',e,e[2]<.7*e[0]&&Math.abs(e[2]/e[1]-1)<.35&&e[3]>.5)}
t('1,000 steps: 10 doublings',Math.log2(1000),Math.ceil(Math.log2(1000))===10);
t('practice: 9, 32, 0.218, 39.5',[1+Math.log2(256),256/8,.97**50,Math.log(.3)/Math.log(.97)],Math.abs(.97**50-.218)<.001&&Math.abs(Math.log(.3)/Math.log(.97)-39.5)<.1);
process.exit(bad?1:0);
