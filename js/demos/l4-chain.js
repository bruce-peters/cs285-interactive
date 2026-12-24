// Lecture 4, 2026 page: the MDP plus a policy is a Markov chain, and the chain is a matrix.
import {THREE,C,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import * as S from './l4-chain.sim.js';
const Q=.52,N=40;
export default function chain(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(5.2,.06,3),C.table,[.1,-.03,.05]);fl.castShadow=false;
  const T=tiles(st,{nx:4,nz:4,size:Q}),a=tiles(st,{nx:1,nz:4,size:Q}),b=tiles(st,{nx:1,nz:4,size:Q});T.group.position.x=-.5;a.group.position.x=1.02;b.group.position.x=1.98;
  const z=i=>(i-1.5)*Q;S.PAIRS.forEach((n,i)=>{st.label(`${i+1}. ${n}`,[-2.1,.02,z(i)]);st.label(`${i+1}`,[-.5+z(i),.02,-1.36])});st.label('T: from (column) to (row)',[-.5,.02,-1.82]);const lm=st.label('',[.98,.02,1.36]),ln=st.label('',[2.06,.02,1.36]);st.label('×',[.65,.1,0]);st.label('=',[1.5,.1,0]);
  let mu=[],Tm=[],bar=[],avg=[],rew=[],cur=[[],[]],tgt=[[],[]];const pc=v=>Math.round(v*100)+'%',h=v=>.04+.8*v;
  return{
    controls:[{id:'w',type:'choice',label:'World',value:'real',options:[['real','Packing robot'],['flip','A world that flips every step']]},{id:'f',label:'π(fast | ok)',min:0,max:1,step:.05,value:.5,fmt:v=>(+v).toFixed(2)},{id:'g',label:'π(push on | jam)',min:0,max:1,step:.05,value:.5,fmt:v=>(+v).toFixed(2)},{id:'t',label:'Step t',min:1,max:N-1,step:1,value:1},{id:'j',type:'toggle',label:'Start jammed',value:false}],
    steps:[
      {text:'A packing robot is <b>ok</b> or in a <b>jam</b>. It packs fast (reward 2) or with care (reward 1). A jam pays 0. The matrix $\\mathcal T_\\theta$ holds the world and your policy: from column to row. Each column adds up to 100%.',set:{w:'real',f:.5,g:.5,t:1,j:false}},
      {text:'$\\mu_t$ says how likely each pair is at step t. Matrix times column gives the next column. Drag <b>t</b> up: after a few steps nothing changes any more. That is the stationary distribution $\\bar\\mu=\\mathcal T_\\theta\\bar\\mu$.',set:{w:'real',f:.5,g:.5,t:2,j:false}},
      {text:'Now start in a jam. The first columns differ, and at t = 12 it is the same column as before. So the reward per step in the long run does not depend on the start.',set:{w:'real',f:.5,g:.5,t:12,j:true}},
      {text:'A strange world: ok always turns to jam, and jam to ok. Drag t: the column never settles. The average reward over time still does. The slides ask for "some regularity conditions" because of worlds like this.',set:{w:'flip',f:1,g:0,t:12,j:false}},
      {text:'Your turn. Find the policy with the highest long-run reward for the packing robot. One slider changes nothing until you move the other one. Which one, and why?',set:{w:'real',f:0,g:1,t:12,j:false}}],
    update(p){const f=+p.f,g=+p.g;Tm=S.matrix(p.w,f,g);mu=S.series(Tm,S.start(p.j?'jam':'ok',f,g),N+1);bar=S.stationary(Tm);rew=mu.map(m=>S.dot(m));let s=0;avg=rew.map((r,i)=>(s+=r)/(i+1));
      for(let i=0;i<4;i++)for(let j=0;j<4;j++)T.tile(j,i).set({color:ramp(Tm[i][j],C.red,0xf4f2ee),h:.05+.12*Tm[i][j],text:pc(Tm[i][j]),ink:Tm[i][j]>.6?'#fff':'#111'});
      const t=+p.t;tgt=[mu[t-1],mu[t]];if(!cur[0].length)cur=tgt.map(x=>x.slice());lm.text(`μ at t = ${t}`);ln.text(`μ at t = ${t+1}`)},
    frame(dt){const k=Math.min(1,dt*9);cur=cur.map((c,q)=>c.map((v,i)=>v+(tgt[q][i]-v)*k));[a,b].forEach((g,q)=>{for(let i=0;i<4;i++)g.tile(0,i).set({color:ramp(cur[q][i],C.red,0xf4f2ee),h:h(cur[q][i]),text:pc(cur[q][i]),ink:cur[q][i]>.6?'#fff':'#111'})})},
    live(p){const t=+p.t,d=mu[t-1].reduce((x,v,i)=>x+Math.abs(v-bar[i]),0)/2,f=v=>v.toFixed(2);return{big:[[f(rew[t-1]),`reward at step ${t}, on average`],[f(avg[t-1]),`average over steps 1 to ${t}`],[f(S.dot(bar)),'long-run reward per step'],[pc(d),'distance to the stationary distribution',d>.05]],
      tex:String.raw`\mu_{${t+1}}=\mathcal T_\theta\,\mu_{${t}}\qquad\frac1{${t}}\sum_{t'=1}^{${t}}\mu_{t'}^{\top}\vec r=${f(avg[t-1])}\;\to\;\bar\mu^{\top}\vec r=${S.R.map((r,i)=>r?String.raw`${r}\cdot ${f(bar[i])}`:'').filter(Boolean).join('+')}=${f(S.dot(bar))}`}},
    plotLabel:'Expected reward at each step, and its running average',
    plot(svg,p){const x=a=>a.slice(0,N).map((v,i)=>[i+1,v]);chart(svg,{x:[1,N],y:[0,2],xl:'step t',yl:'reward',mark:+p.t,series:[{pts:x(rew),color:'#9aa09d',label:'at step t'},{pts:x(avg),color:'var(--red)',label:'average so far'},{pts:[[1,S.dot(bar)],[N,S.dot(bar)]],color:'currentColor',dash:1,label:'long run'}]})}}}
chain.view={eye:[.3,4.6,4.3],look:[.05,.02,.12]};
