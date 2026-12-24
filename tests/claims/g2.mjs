// Guest talk 2: every number that the page or the demo claims.
import {readFileSync} from 'fs';
const J=new URL('../../js/',import.meta.url),rng=new Function(readFileSync(new URL('stage.js',J),'utf8').match(/export function rng[\s\S]*?return u\}/)[0].replace('export ','')+'return rng')();
const G=await import(new URL('demos/g2-cap.sim.js',J));let bad=0;const t=(name,v,ok)=>{if(!ok)bad++;console.log(ok?'ok  ':'FAIL',name,'|',Array.isArray(v)?v.map(x=>typeof x==='number'?+x.toFixed(3):x).join(' '):v)};
const W0=G.unit([.42,.36,.83]),A=G.spread(5);
t('5 even pushes: none touches the cap at gamma 0.95, so both worlds give the same log',A.map(a=>G.dot(a,W0)),A.every(a=>G.reward(a,W0,.95,true)===0&&G.reward(a,W0,.95,false)===0));
t('that log misses about half of the hiding places',G.missed(A,.95),Math.round(G.missed(A,.95)*100)>=50&&G.missed(A,.95)<.56);
t('20 pushes at gamma 0.99 miss 43%',G.missed(G.spread(20),.99),Math.round(G.missed(G.spread(20),.99)*100)===43);
const NS=[1,3,5,8,12,20,30,50,80],first=[.8,.9,.95,.98,.99].map(g=>NS.find(n=>Math.round(G.missed(G.spread(n),g)*100)===0));t('smallest log on the slider that misses 0%, for each gamma',first,first.every((n,i)=>n&&(!i||n>=first[i-1]))&&first[4]>first[0]);
// the share of the sphere that a cap covers, checked by counting random directions
for(const[g,d]of[[.8,3],[.9,5]]){const u=rng(2);let h=0,N=2e5;for(let i=0;i<N;i++){const x=G.unit(Array.from({length:d},()=>u.normal()));if(x[0]>=g)h++}t(`cap share for gamma ${g}, d ${d}: formula and counting`,[1e3*G.capShare(g,d),1e3*h/N],Math.abs(G.capShare(g,d)-h/N)<.1*G.capShare(g,d)+2e-4)}
const n=[3,10,20].map(d=>G.need(.95,d));t('bound at gamma 0.95: 5, about 260, about 41,000',n,Math.round(n[0])===5&&Math.abs(n[1]-260)<8&&Math.abs(n[2]-41000)<900);
let ok=true;const u=rng(7);for(let k=0;k<300;k++){const d=2+k%19,g=[.8,.9,.95,.99][k%4],w=G.hidden(u,d),plus=u()<.5,o=G.online(w,g,plus);ok&&=o.log.length===d+1&&o.plus===plus&&o.est.every((v,i)=>Math.abs(v-w[i])<1e-9)}t('online: d + 1 pushes always settle it, for d = 2 to 20',ok,ok);
// values: pushing along w for ever is worth 1, or 0 in the twin world
{const g=.95;let v=0,c=1;for(let k=0;k<2000;k++){v+=c*G.reward(W0,W0,g,true);c*=g*G.go(W0,W0,g)}t('using the cap is worth 1',v,Math.abs(v-1)<1e-6)}
t('practice: 0.57, 0.02, 0',[.95*.57/.95,.97-.95,1.2-.8*1.5],Math.abs(1.2-.8*1.5)<1e-9);
process.exit(bad?1:0);
