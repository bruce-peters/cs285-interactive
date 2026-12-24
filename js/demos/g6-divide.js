// Guest talk 6: how news about a far goal travels back along a path, one step at a time or by halves.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';
import {T,GAM,id,run,steps,needed} from './g6-divide.sim.js';
export const RS=[0,1,2,3,4,5,6,7,8,16,32,64],SG=[0,.01,.02,.03],HOW={'1':1,'8':8,mid:'mid',max:'max'};
const X=i=>-2.45+4.9*i/T,H=1.25,ZB=-.55,ZA=.85;
export default function divide(st){
  st.mesh(new THREE.BoxGeometry(5.5,.05,2.9),0xf4f4f1,[0,-.03,.15]).castShadow=false;
  const est=bars(st,{n:T+1,x:[X(0)-.038,X(T)+.038],z:ZB,depth:.22,height:H,color:C.red,width:.72}),truth=Array.from({length:T+1},(_,i)=>[X(i),GAM**(T-i)*H+.012,ZB+.13]);st.line(truth,{color:C.ink,width:3.5});
  st.label('true value',[X(30),GAM**34*H+.2,ZB]);st.label('stored value: how close the goal is',[X(12),.03,ZB+.33]);st.label('goal',[X(T)+.12,H+.12,ZB]);st.label('start',[X(0),.02,ZA+.25]);st.label('goal',[X(T),.02,ZA+.25]);
  const dots=Array.from({length:T+1},(_,i)=>st.mesh(new THREE.SphereGeometry(.026,10,8),C.ink,[X(i),.026,ZA])),arcs=st.group(),lk=st.label('',[0,0,0]);
  const arc=(a,b,known,w)=>{const h=.1+(b-a)/T*1.05;st.line(Array.from({length:25},(_,k)=>[X(a+(b-a)*k/24),.05+h*Math.sin(Math.PI*k/24),ZA]),{color:known?C.yellow:0xb9bdbd,width:known?w+1.5:w,parent:arcs})};
  let V=null,memo=new Map(),v0=0;
  return{
    controls:[{id:'how',type:'choice',label:'Backup',value:'1',options:[['1','1 step (TD)'],['8','8 steps'],['mid','Two halves'],['max','Best split point']]},{id:'r',label:'Rounds of updates',min:0,max:RS.length-1,step:1,value:7,fmt:v=>RS[v]},{id:'s',label:'Random error in each stored value',min:0,max:3,step:1,value:0,fmt:v=>SG[v]}],
    steps:[
      {text:'A robot logged one path of 64 steps to a goal. The value of a place is $0.97^{\\text{steps to go}}$ (black line). Learning starts knowing nothing. After 1 round of 1-step TD, only the last step before the goal has a value (red).',set:{how:'1',r:1,s:0}},
      {text:'Each place copies its value from the next place, times 0.97. So the news travels back one step per round. After 7 rounds, 7 places know something. The start needs 64 rounds. The arcs show the hops it needs, yellow when they are done.',set:{how:'1',r:7,s:0}},
      {text:'Look 8 steps ahead instead: multiply by $0.97^8$ and copy the value from 8 steps later. Now 8 rounds are enough. But you must choose the 8. And if the log took a detour inside those 8 steps, the value believes the detour was needed.',set:{how:'8',r:7,s:0}},
      {text:'Divide and conquer: the value from start to goal is the value to a halfway point, times the value from there to the goal. Every round doubles the distance that is known: 1, 2, 4, up to 64. The start is done after 7 rounds.',set:{how:'mid',r:7,s:0}},
      {text:'Real networks make small errors. Now every stored value is off by about 0.02. If a backup picks the best of all split points, it picks the luckiest errors, round after round. After 16 rounds the start believes the goal is 2 steps away.',set:{how:'max',r:9,s:2}},
      {text:'Your turn. Keep the error at 0.02 and give every backup 64 rounds. Which one goes badly wrong? Why does this not happen to the other three?',set:{how:'1',r:11,s:2}}],
    update(p){const how=HOW[p.how],r=RS[p.r],key=[p.how,r,p.s].join();if(!memo.has(key))memo.set(key,run(how,r,SG[p.s],rng(4)));V=memo.get(key);v0=V[id(0,T)];est.set(Array.from({length:T+1},(_,i)=>V[id(i,T)]));
      arcs.wipe();if(typeof how==='number'){for(let b=T,h=0;b>0;b-=how,h++)arc(b-how,b,h<r,how===1?2:3)}else for(let L=T;L>=1;L/=2)for(let a=0;a<T;a+=L)arc(a,a+L,r>=1+Math.log2(L),L<8?2:3);
      const done=typeof how==='number'?Math.min(T,r*how):r?Math.min(T,2**(r-1)):0;dots.forEach((d,i)=>d.material.color.set(T-i<=done?C.yellow:C.ink));lk.text(`after ${r} round${r===1?'':'s'} the last ${done} step${done===1?'':'s'} ${done===1?'is':'are'} known`);lk.pos.set(.3,.02,ZA+.42)},
    live(p){const how=HOW[p.how],r=RS[p.r],s=steps(v0),f=v=>v.toFixed(3),known=v0>0;let tex;
      if(typeof how==='number')tex=String.raw`V(\text{start})=0.97^{${how}}\cdot V(${how===1?String.raw`\text{next place}`:String.raw`\text{8 steps later}`})\quad\text{true: }0.97^{64}=${f(GAM**T)}`;else tex=String.raw`V(\text{start},\text{goal})=${how==='max'?String.raw`\max_w`:''}V(\text{start},w)\,V(w,\text{goal})\quad\text{true: }${f(GAM**T)}`;
      return{big:[[known?f(v0):'0','stored value of the start (true: 0.142)',Math.abs(v0-GAM**T)>.08],[known?Math.round(s):'unknown','steps to the goal, according to that value',!known||Math.abs(s-T)>25],[r,r===1?'round done':'rounds done'],[needed(how),'rounds this backup needs for 64 steps']],tex}},
    plotLabel:'Rounds needed for a path of a given length',
    plot(svg,p){const L=[1,2,4,8,16,32,64,128];chart(svg,{x:[1,128],y:[0,128],xl:'steps from start to goal',yl:'rounds needed',mark:T,series:[{pts:[[1,1],[128,128]],color:'var(--red)',label:'1 step'},{pts:L.map(l=>[l,Math.ceil(l/8)]),color:'currentColor',label:'8 steps',dash:true},{pts:L.map(l=>[l,1+Math.log2(l)]),color:'light-dark(#8a7400,#e0bf2e)',label:'halves'}]})}}}
divide.view={eye:[-.6,2.5,5.2],look:[0,.5,.1]};
