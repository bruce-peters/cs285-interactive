// Lecture 12, clip 4, second half. Successor features: two old policies, a new reward, and a better policy without any new learning.
import {THREE,C,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {head,pick} from './l6-pick.js';import {follow} from './l11-view.js';
import {NX,NZ,NS,A,B,SPILL,G,ends,go,best,features,values,gpi,mean} from './l12-sr.sim.js';
const SZ=.43,PI=[best([1,0,0]).pi,best([0,1,0]).pi],PSI=PI.map(features);
export default function gp(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.013;const T=tiles(st,{nx:NX,nz:NZ,size:SZ}),hg=st.group(),H=T.all.map(()=>head(st,hg,C.ink,.075)),part=st.mesh(new THREE.BoxGeometry(.15,.15,.15),0x5a7f95,[0,.2,0]);
  st.label('tray A',[T.all[A].x-.03,.05,T.all[A].z-.36]);st.label('tray B',[T.all[B].x+.03,.05,T.all[B].z-.36]);st.label('spill',[0,.05,T.all[3].z-.36]);const mark=st.mesh(new THREE.TorusGeometry(.2,.014,10,40),C.ink,[0,.06,0]);mark.rotation.x=Math.PI/2;
  let up=[],cur=null,g=null,acts=null,way=[],goal=[0,.8,0],i=0,hold=0;const f=v=>(v<0?'−':'')+Math.abs(v).toFixed(2),t=v=>v.toFixed(2);
  const w=()=>[cur.a,cur.b,cur.c];
  function draw(){g=gpi(PSI,w());const V=cur.use==='A'?PI[0]:cur.use==='B'?PI[1]:cur.use==='best'?best(w()).pi:g.map(x=>x.a);acts=V;
    T.all.forEach((c,s)=>{const h=H[s];h.visible=!ends(s);if(ends(s))return void c.set({color:ramp(1),h:.05});c.set({color:SPILL.includes(s)?ramp(.55,C.ink):ramp(0),h:.04});h.material.color.setHex(cur.use==='gpi'?g[s].who?C.red:C.ink:cur.use==='best'?0x77807c:cur.use==='A'?C.ink:C.red);h.put(c.x,.06,c.z,[[0,-1],[1,0],[0,1],[-1,0]][V[s]],0)});
    mark.position.set(T.all[cur.s].x,.05,T.all[cur.s].z);way=[];hold=0}
  const path=()=>{const P=[];let s=cur.s;for(let k=0;k<20;k++){P.push(s);if(ends(s))break;s=go(s,acts[s])}return P};
  pick(st,T.all.map(x=>x.m),s=>{if(!ends(s))ui.set({s})});
  return{
    controls:[{id:'use',type:'choice',label:'Policy to run',value:'A',options:[['A','Old policy A'],['B','Old policy B'],['gpi','Best of both, per tile'],['best','Learned from scratch']]},{id:'a',label:'Reward for tray A',min:-1,max:1,step:.1,value:1,fmt:t},{id:'b',label:'Reward for tray B',min:-1,max:1,step:.1,value:0,fmt:t},{id:'c',label:'Reward per spill tile',min:-1,max:0,step:.1,value:0,fmt:t}],
    steps:[
      {text:'Two policies were learned some time ago. Policy A brings a part to tray A. It takes the shortest way and knows nothing about the dark spill. Policy B does the same for tray B. For each tile and move, both stored their successor features $\\psi$: how much of tray A, tray B and spill will follow.',set:{use:'A',a:1,b:0,c:0,s:37}},
      {text:'A new task: both trays now pay 1, and every step on the spill costs 1. Policy A still walks straight through it from the marked tile. The chart shows its average value over all tiles, which is below zero. Policy B is no better.',set:{use:'A',a:1,b:1,c:-1,s:37}},
      {text:'Do not learn anything. At every tile, compute $\\psi(s,a)^Tw$ for both policies and all four moves, and take the best. Black arrows come from policy A, red ones from policy B. The mixture avoids the spill, which neither policy ever learned to do.',set:{use:'gpi',a:1,b:1,c:-1,s:37}},
      {text:'Change the weights and watch the arrows. The sliders change $w$ and nothing else, so the answer comes at once. With 1 and 0.5, nearly every tile goes to tray A.',set:{use:'gpi',a:1,b:.5,c:0,s:37}},
      {text:'It has a limit. If tray B pays nothing, the right half should walk around the spill to tray A. No old policy does that, so the mixture cannot either: it gets 0.38 where learning from scratch gets 0.58. Compare the two choices from the marked tile.',set:{use:'gpi',a:1,b:0,c:-1,s:37}},
      {text:'Your turn. Keep the spill at −1 and tray A at 1. How much must tray B pay until the average of the mixture equals learning from scratch, to two decimals? First guess, then move the slider.',set:{use:'gpi',a:1,b:.2,c:-1,s:37}}],
    update(p){cur={...p};draw()},
    frame(dt){hold-=dt;if(!way.length&&hold<=0){way=path();i=0;const p=T.all[way[0]];part.visible=false;up=[[p.x,.7,p.z]]}
      if(up.length){goal=up[0];if(follow(arm,goal,dt,4.5)<.02)up.shift()}else if(i<way.length){part.visible=true;const p=T.all[way[i]];if(follow(arm,[p.x,.2,p.z],dt,1.5)<.02)i++}else if(way.length){way=[];hold=.9}
      part.position.set(arm.pos.x,arm.pos.y-.08,arm.pos.z)},
    live(p){const s=p.s,W=w(),k=p.use==='gpi'?g[s].who:p.use==='B'?1:0,a=p.use==='gpi'?g[s].a:PI[k][s],z=PSI[k][s][a],q=z.reduce((x,v,j)=>x+v*W[j],0),pi=p.use==='best'?null:p.use==='gpi'?g.map(x=>x.a):PI[k],v=p.use==='best'?best(W).V[s]:values(pi,W)[s];let n=s,hit=0;for(let j=0;j<20&&!ends(n);j++){n=go(n,acts[n]);hit+=SPILL.includes(n)}
      return{big:[[f(v),'value of the marked tile under this policy',v<0],[String(hit),`spill tile${hit===1?'':'s'} on the way`,hit>0&&p.c<0],[ends(n)?n===A?'tray A':'tray B':'nowhere','is where the part ends'],[f(mean(p.use==='best'?best(W).V:values(pi,W))),`average over all tiles, from scratch ${f(mean(best(W).V))}`]],
        tex:p.use==='best'?String.raw`Q^\star(s,a)=\phi(s')^Tw+\gamma\max_{a'}Q^\star(s',a')\qquad\text{(many sweeps for each new }w)`:String.raw`\psi^{\pi_{${k?'B':'A'}}}(s,\text{${['back','right','front','left'][a]}})^Tw=${z.map((v,j)=>`${t(v)}\\cdot${W[j]<0?`(${W[j].toFixed(1)})`:W[j].toFixed(1)}`).join('+')}=${t(Math.abs(q)<.005?0:q)}`}},
    plotLabel:'Average value over all tiles for the four policies as the reward of tray B changes',
    plot(svg,p){const X=[];for(let b=-1;b<=1.001;b+=.1)X.push(+b.toFixed(1));const L=h=>X.map(b=>[b,h([p.a,b,p.c])]),S=[L(W=>mean(values(PI[0],W))),L(W=>mean(values(PI[1],W))),L(W=>mean(values(gpi(PSI,W).map(x=>x.a),W))),L(W=>mean(best(W).V))],lo=Math.min(-.1,...S.flat().map(q=>q[1]));
      chart(svg,{x:[-1,1],y:[Math.floor(lo*2)/2,1],xl:'reward for tray B',yl:'average value over all tiles',mark:p.b,series:[{pts:S[3],color:'light-dark(#8a7400,#e0bf2e)',label:'from scratch',dash:1},{pts:S[2],color:'var(--red)',label:'best of both'},{pts:S[0],color:'currentColor',label:'policy A'},{pts:S[1],color:'light-dark(#77807c,#9aa39f)',label:'policy B'}]})}}}

gp.view={eye:[0,4.9,3.7],look:[0,.05,-.12]};
