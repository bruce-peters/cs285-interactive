// Clip 1: domain randomisation. Train a policy in a simulator on one payload or on a range, then run it on the real part.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {D,DT,WALL,slide,train,masses,mean,curve,weigh} from './l22-random.sim.js';
const U=5.4,X0=-1.42,Z=-.3,px=x=>X0+x*U,GX=px(D),z=t=>.32+.95*t,MS=Array.from({length:34},(_,i)=>.2+.1*i),memo=new Map();
export default function random(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.03;const box=new THREE.Group();st.scene.add(box);const body=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:0x4f6472,roughness:.5}));body.castShadow=true;box.add(body);
  const wall=st.mesh(new THREE.BoxGeometry(.1,.5,.7),0x8b8b86,[0,.25,Z]),wl=st.line([[px(D+WALL),.012,.3],[px(D+WALL),.012,1.3]],{color:C.grey,width:3});
  st.mesh(new THREE.BoxGeometry(.05,.012,.62),C.yellow,[GX,.008,Z]);st.line([[GX,.012,.3],[GX,.012,1.3]],{color:C.yellow,width:4});
  const lg=st.label('stop here',[GX-.1,.02,.12]),lw=st.label('wall',[1.72,.62,Z]),lt=st.label('time runs this way ↓',[-1.55,.02,1.36]),lm=st.label('',[0,.5,Z]),runs=st.group();
  let k=null,run=null,p={},side=.2,t=0,phase=0,seed=1,rest=0,x=0;
  const half=()=>side/2,at=x=>{box.position.set(px(x),half(),Z);arm.tip(px(x),side-.02,Z);lm.pos.set(px(x),side+.62,Z)};
  function build(){const lo=Math.min(p.lo,p.hi),hi=Math.max(p.lo,p.hi),key=lo+'|'+hi;if(!memo.has(key))memo.set(key,train(lo,hi,rng(3)));k=memo.get(key);run=slide(k,+p.m);
    side=.2+.1*Math.cbrt(p.m);body.scale.setScalar(side);wall.position.x=px(D+WALL)+side/2+.05;runs.wipe();
    // The front half of the table is a chart: position left to right, time towards you
    for(const m of masses(lo,hi)){const r=slide(k,m);st.line(r.X.map((x,i)=>[px(x),.014,z(i/100)]),{color:C.ink,width:1.8,opacity:.55,parent:runs})}
    st.line(run.X.map((x,i)=>[px(x),.022,z(i/100)]),{color:C.red,width:5,parent:runs});t=0;phase=x>0?3:0;rest=0}
  const span=()=>{const c=curve(k,MS).filter(([m,r])=>slide(k,m).hit<0).map(c=>c[0]);return c.length?`${c[0].toFixed(1)} to ${c.at(-1)>=3.45?'3.5+':c.at(-1).toFixed(1)}`:'none'};
  at(0);
  return{
    controls:[{id:'lo',label:'Simulator: lightest',min:.2,max:3,step:.1,value:1,fmt:v=>(+v).toFixed(1)+' kg'},{id:'hi',label:'Simulator: heaviest',min:.2,max:3,step:.1,value:1,fmt:v=>(+v).toFixed(1)+' kg'},{id:'m',label:'Real part',min:.2,max:3.5,step:.1,value:1,fmt:v=>(+v).toFixed(1)+' kg'},
      {id:'fit',type:'button',go:1,label:'Weigh, then retrain',run(){const w=weigh(slide(k,+p.m,rng(++seed))),r=v=>Math.max(.2,Math.min(3,Math.round(v*10)/10));ui.set({lo:r(w*.88),hi:r(w*1.12)})}}],
    steps:[
      {text:'The arm slides a part 50 cm and must stop before the wall. Its policy was learned in a simulator where every part weighs 1 kg. The real part weighs 1 kg too. On the table: position over time, black in the simulator, red on the real arm. They match.',set:{lo:1,hi:1,m:1}},
      {text:'A 2 kg part arrives. The policy brakes too late, and the red line runs into the wall. The chart below shows its reward for every real mass. It only works close to the mass it trained on.',set:{lo:1,hi:1,m:2}},
      {text:'Now the simulator picks a random mass between 0.5 and 3 kg for every run. One policy has to do well on all of them. It has never met your real part, but the real part lies inside the range, so it works.',set:{lo:.5,hi:3,m:2}},
      {text:'What does that cost? Here is a specialist for 0.5 kg on a 0.5 kg part. It scores 91. Set the heaviest part back to 3 kg and the score falls to about 82. The policy cannot tell which mass it holds, so it has to be careful with all of them.',set:{lo:.5,hi:.5,m:.5}},
      {text:'You can narrow the range with a little real data. Press <b>Weigh, then retrain</b>. One real run gives forces and accelerations, and those fit a mass. The simulator then trains only around that mass, and the reward goes up.',set:{lo:.5,hi:3,m:.6}},
      {text:'Your turn. You believed parts weigh 1.5 kg, but the real one is 2.6 kg. Move one end of the range. How far does it have to go before the real part stops in time?',set:{lo:1.5,hi:1.5,m:2.6}}],
    update(q){p=q;build();lm.text((+q.m).toFixed(1)+' kg')},
    frame(dt){if(!run)return;const n=run.X.length-1;
      if(phase===0){t+=dt/2;const f=Math.min(n,t/DT),i=Math.floor(f),a=run.X[i],b=run.X[Math.min(n,i+1)];x=a+(b-a)*(f-i);if(f>=n){phase=1;rest=0;if(run.hit>=0)lm.text('hit the wall')}}
      else if(phase===1){rest+=dt;if(rest>1.3&&!st.paused)phase=3}
      else{x=Math.max(0,x-dt*.4);if(x<=0){lm.text((+p.m).toFixed(1)+' kg');rest+=dt;phase=0;t=-.4}}
      if(phase===0&&t<0)x=0;at(x)},
    live(q){const lo=Math.min(q.lo,q.hi),hi=Math.max(q.lo,q.hi),sim=mean(k,masses(lo,hi));
      return{big:[[Math.round(100*run.R),run.hit>=0?'reward on the real part: hit the wall':'reward on the real part, of 100',run.hit>=0],[Math.round(100*sim),'average reward in the simulator'],[span()+' kg','real parts this policy can stop']],
      tex:String.raw`\begin{aligned}&\max_{k_p,k_d}\ \mathbb E_{m\sim[${lo.toFixed(1)},\,${hi.toFixed(1)}]}\big[J(k_p,k_d;m)\big]\ \Rightarrow\ k_p=${k[0].toFixed(0)},\ k_d=${k[1].toFixed(0)}\\&\text{policy: force}=${k[0].toFixed(0)}\,(x_{goal}-x)-${k[1].toFixed(0)}\,\dot x\end{aligned}`,
      note:'Shown at half speed. A simple model: only the part has mass, and a light one peaks near 3 m/s, faster than a real arm like this may move.'+(lo===hi&&run.R>.88?' About 93 is the most any policy gets, because the move itself takes time.':'')}},
    plotLabel:'Reward of this policy against the mass of the real part',
    plot(svg,q){const lo=Math.min(q.lo,q.hi),hi=Math.max(q.lo,q.hi);chart(svg,{x:[.2,3.5],y:[0,100],xl:'mass of the real part, kg',yl:'reward',mark:+q.m,series:[{pts:curve(k,MS).map(([m,r])=>[m,100*r]),color:'var(--red)',label:'this policy'},{pts:[[lo-.03,3],[hi+.03,3]],color:'currentColor',label:'trained here'}]})}}}
random.view={eye:[.5,4.7,4.9],look:[0,.5,-.2]};
