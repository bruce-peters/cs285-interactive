// Clip 3: a recurrent policy, trained live, that learns to search. Its hidden state is its memory of the earlier tries.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,bars,ramp} from '../kit.js';import {fly} from './l22-fly.js';import {N,K,H,net,trainStep,roll,value} from './l22-rnn.sim.js';
const EV=25,MAX=400,BX=[-1.35,-.45,.45,1.35],BZ=.2,MODES=['keep','wipe','blind'],TR={};let users=0;
// Train in small slices so the page stays smooth. Keep a copy of the weights every 25 updates.
const tr=m=>TR[m]??=(()=>{const u=rng(4),n=net(m,u);return{n,u,snap:[{mode:m,p:n.p.slice()}],curve:[]}})();
const work=(want,ms)=>{const t=performance.now();while(performance.now()-t<ms){const m=[want,...MODES].find(m=>tr(m).n.it<MAX);if(!m)return false;const q=tr(m);trainStep(q.n,q.u);if(q.n.it%EV===0)q.snap.push({mode:m,p:q.n.p.slice()})}return true};
const val=(m,i)=>{const q=tr(m);return q.curve[i]??=value(q.snap[i],rng(7),40)};
export default function rnnDemo(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.03;let p={},S=null,k=0,task=0,seed=1,wait=0,sig='',st8='go',tick=0;
  const tray=x=>{const m=(w,d,a,b)=>st.mesh(new THREE.BoxGeometry(w,.14,d),0x5b6266,[x+a,.07,BZ+b]);m(.56,.03,0,.27);m(.56,.03,0,-.27);m(.03,.56,.27,0);m(.03,.56,-.27,0);st.mesh(new THREE.BoxGeometry(.54,.012,.54),0x7d8487,[x,.006,BZ])};BX.forEach(tray);
  const part=st.mesh(new THREE.BoxGeometry(.2,.2,.2),C.yellow,[0,.11,BZ]),P=BX.map(x=>bars(st,{n:1,x:[x-.13,x+.13],z:-.42,height:.95,depth:.2,color:C.red})),pl=BX.map(x=>st.label('',[x,.4,-.42]));
  const mem=tiles(st,{nx:H,nz:1,size:.165,gap:.02});mem.group.position.set(0,0,1);st.label('hidden state: 20 numbers',[0,.02,1.36]);const say=st.label('',[0,.9,BZ]);say.on=false;
  const idx=()=>Math.min(Math.round(p.it/EV),tr(p.mode).snap.length-1),where=j=>p.move&&j>=4?(task+2)%N:task;
  function fresh(){S=roll(tr(p.mode).snap[idx()],where,rng(seed*17+3));k=0;st8='go';wait=0;say.on=false;show();reach()}
  const newTask=()=>{seed++;task=[2,0,3,1][seed%4];fresh()};
  function show(){const s=S[k];s.f.pi.forEach((v,i)=>{P[i].set([Math.max(.01,v)]);pl[i].text(Math.round(100*v)+'%');pl[i].pos.y=.14+.95*v});for(let i=0;i<H;i++){const v=s.f.h[i];mem.tile(i,0).set({color:v>0?ramp(v,C.red):ramp(-v,C.ink),h:.05})}part.position.x=BX[where(k)]}
  const reach=()=>{const x=BX[S[k].a];fly(arm,[[x,.4,BZ],[x,.24,BZ]],{once:true,pause:0})};
  const timer=setInterval(()=>{if(st.dead)return clearInterval(timer);if(document.hidden)return;const had=tr(p.mode??'keep').snap.length,more=work(p.mode??'keep',11);if(tr(p.mode).snap.length!==had){ui.refresh();if(had-1<Math.round(p.it/EV)&&st8==='go'&&k===0)sig=''}if(!more){clearInterval(timer);ui.refresh()}},18);
  return{
    controls:[{id:'mode',type:'choice',label:'Memory',value:'keep',options:[['keep','Keep memory'],['wipe','Wipe after each try'],['blind','Keep it, but hide the reward']]},
      {id:'it',label:'Training updates',min:0,max:MAX,step:EV,value:0},{id:'move',type:'toggle',label:'Part moves after try 4',value:false},{id:'new',type:'button',go:1,label:'New task',run:newTask}],
    steps:[
      {text:'A part is hidden in one of four trays. The robot gets 6 tries per task, and each try that hits the part pays 1. Red bars: how likely the network is to pick each tray next. This network is untrained, so it guesses. It finds the part on about 1 try in 4.',set:{mode:'keep',it:0,move:false},run(){seed=1;task=1}},
      {text:'The same network after 400 updates on many such tasks. Watch the red bars after every try. An empty tray drops out. After three misses it is sure about the fourth, and once the part is found it stays there. Nobody told it to search like this. It only maximises the total reward of 6 tries.',set:{mode:'keep',it:400,move:false},run(){seed=1;task=1}},
      {text:'Now the hidden state is wiped after each try, as if every try were a new task. The bars cannot change any more. The training is the same, but the policy cannot use what it saw, and the chart shows it stays at 1.5.',set:{mode:'wipe',it:400,move:false},run(){seed=1;task=1}},
      {text:'Memory is back, but the network is not told the reward of its last try. It remembers where it reached and does not know what happened there. It does no better than without memory. That is why the input must contain the reward.',set:{mode:'blind',it:400,move:false},run(){seed=1;task=1}},
      {text:'The trained searcher again, but after try 4 the part moves to another tray. In training that never happened, so the policy keeps reaching into the old tray. This is <b>meta-overfitting</b>: what it learned fits the training tasks and not this one.',set:{mode:'keep',it:400,move:true},run(){seed=1;task=2}},
      {text:'Your turn. The best possible searcher gets 4.5 on average. How few updates are enough to get above 4? Set the slider, press <b>New task</b> a few times and look at what the half-trained network does wrong.',set:{mode:'keep',it:25,move:false},run(){seed=2;task=0}}],
    update(q){p=q;const s=[q.mode,q.it,q.move,seed].join();if(s!==sig){sig=s;fresh()}},
    frame(dt){if(!S)return;if(!sig){sig='x';fresh();ui.refresh()}arm.drive(dt);
      if(st8==='go'&&arm.job?.done){const s=S[k];say.text(s.r?'+1, found it':'0, empty');say.pos.set(BX[s.a],.02,BZ+.36);say.on=true;wait=0;st8='seen'}
      else if(st8==='seen'){wait+=dt;if(wait>.75){say.on=false;if(k<K-1){k++;show();ui.refresh();reach();st8='go'}else if(wait>2&&!st.paused){newTask();ui.refresh()}}}},
    live(q){if(!S)return{big:[]};const i=idx(),v=val(q.mode,i),s=S[k],x=k?String.raw`a=${S[k-1].a+1}${q.mode==='blind'?'':`,\\ r=${S[k-1].r}`}`:String.raw`\text{first try}`,got=S.slice(0,k).reduce((a,b)=>a+b.r,0),want=Math.round(q.it/EV);
      return{big:[[`${k+1} of 6`,'this try'],[got,'reward so far on this task'],[v.toFixed(2),'average total reward per task',v<2],['4.50','the best possible']],
      tex:String.raw`h_{${k+1}}=\tanh\!\big(W[${q.mode==='wipe'?String.raw`\text{first try}`:x}]+U\,${q.mode==='wipe'||!k?'0':`h_{${k}}`}+b\big),\quad \pi(a\mid h_{${k+1}})=(${Array.from(s.f.pi,v=>v.toFixed(2)).join(',\\ ')})`,
      note:i<want?`Still training in the background: ${tr(q.mode).n.it} of ${q.it} updates.`:''}},
    plotLabel:'Average total reward per task against training updates',
    plot(svg,q){const L={keep:['var(--red)','memory kept'],wipe:['currentColor','memory wiped'],blind:['light-dark(#8a7400,#e0bf2e)','no reward seen']};chart(svg,{x:[0,MAX],y:[0,5],xl:'training updates, 40 tasks each',yl:'total reward in 6 tries',mark:+q.it,series:[...MODES.filter(m=>m===q.mode||TR[m]?.snap.length>1).map(m=>({pts:tr(m).snap.map((_,i)=>[i*EV,val(m,i)]),color:L[m][0],label:L[m][1],dash:m!==q.mode})),{pts:[[0,4.5],[MAX,4.5]],color:'var(--grey,#8b8b86)',label:'best possible',dash:1}]})}}}
rnnDemo.view={eye:[0,4.5,5.1],look:[0,.42,-.05]};
