// 2026 extra: how many steps of each chunk to run before looking again.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {reach,rates,HZ,TX} from './chunksim.js';
const Ks=[1,2,3,5,8,12,16,20,25,30,35,40,45,50];let table=null;
export default function chunks(st){
  st.table();const arm=new Arm(st);arm.grip=.035;st.mug();st.label('mug',[0,.75,0]);
  const belt=st.mesh(new THREE.BoxGeometry(.62,.03,2.7),0x3a3d40,[TX,.015,0]);belt.castShadow=false;const box=st.mesh(new THREE.BoxGeometry(.26,.24,.26),C.yellow,[TX,.15,0]);
  const lb=st.label('box',[TX,.55,0]),lines=st.group(),res=st.label('',[0,1.1,0]);res.on=false;
  let r=null,k=0,wait=0,seed=3,rt=null,goal=0;table??=Ks.map(K=>[K,rates(K,rng,500)]);
  const colors=[[.84,.15,.12],[.45,.05,.05]];
  function fresh(p){r=reach(+p.K,rng(seed*101+7));k=0;wait=0;lines.wipe();res.on=false;arm.play([[r.P[0][0],.28,r.P[0][1]]],{once:true,pause:0});const cs=r.P.map((_,i)=>colors[Math.floor(i/p.K)%2]);st.line(r.P.map(q=>[q[0],.05,q[1]]),{width:4,colors:cs,parent:lines})}
  return{
    controls:[{id:'K',label:'Steps to run before looking again',min:1,max:50,step:1,value:50},{id:'again',type:'button',go:1,label:'Try another reach',run:()=>{seed++;fresh(cur)}}],
    steps:[
      {text:'The policy plans 50 steps ahead, 1 second at 50 Hz. The arm goes around the mug to the box, and the box gets nudged on the way. Here it runs all 50 steps before it looks again, so late nudges are missed.',set:{K:50},run:()=>seed=3},
      {text:'Now look again after every step. It never misses the box, but while the arm is level with the mug both sides look equally good. Each new plan can switch sides, and it dithers into the mug. Each color change on the red path is a new plan.',set:{K:1},run:()=>seed=4},
      {text:'Run about half of each chunk. Long enough to commit to a side, short enough to notice the box. The chart shows both kinds of failure for every setting.',set:{K:22},run:()=>seed=5},
      {text:'Your turn: find the best setting on the chart, then press <b>Try another reach</b> a few times. The numbers belong to this toy. On your arm, measure the same two failures.',set:{K:30}}],
    update(p){cur=p;rt=rates(+p.K,rng,1500);fresh(p)},
    frame(dt){if(!r)return;box.position.z+=Math.sign((goal=r.moved!=null&&k>=r.moved?r.box:r.box0)-box.position.z)*Math.min(Math.abs(goal-box.position.z),dt*3);lb.pos.z=box.position.z;
      // lift, go back to the start, then run the next reach
      if(arm.job){arm.drive(dt);if(arm.job.done)arm.job=null;return}
      if(k<r.P.length-1){k=Math.min(r.P.length-1,k+dt*HZ);const i=Math.floor(k),q=r.P[i];arm.tip(q[0],.28,q[1])}
      else{if(!res.on){res.on=true;res.text(r.hit?'stopped: touched the mug':r.miss>.12?'missed the box':'reached the box');res.pos.set(arm.pos.x,1.15,arm.pos.z)}wait+=dt;if(wait>1.8&&!st.paused){seed++;fresh(cur)}}},
    live:p=>({big:[[Math.round(rt.hit*100)+'%','of reaches touch the mug',rt.hit>.12],[Math.round(rt.miss*100)+'%','miss the box',rt.miss>.12],[rt.flips.toFixed(1),'side switches per reach',rt.flips>2],[(p.K/HZ).toFixed(2)+' s','blind between looks']],
      tex:String.raw`\begin{aligned}\text{looks per second}&=\tfrac{50}{K}=${(HZ/p.K).toFixed(1)}\\\text{thinking per second of motion}&=${(HZ/p.K).toFixed(1)}\times 80\text{ ms}=${Math.round(HZ/p.K*80)}\text{ ms}\end{aligned}`,
      note:HZ/p.K*.08>1?'The model cannot keep up at this setting. The arm would have to stop and wait.':''}),
    plotLabel:'Failure rate against steps run per chunk',
    plot(svg,p){chart(svg,{x:[1,50],y:[0,.5],xl:'steps run before looking again',yl:'share of reaches that fail',mark:+p.K,series:[{pts:table.map(([K,r])=>[K,r.hit]),color:'currentColor',label:'touch the mug',dash:1},{pts:table.map(([K,r])=>[K,r.miss]),color:'light-dark(#8a7400,#e0bf2e)',label:'miss the box',dash:1},{pts:table.map(([K,r])=>[K,r.hit+r.miss]),color:'var(--red)',label:'either'}]})}}}
let cur={K:50};
chunks.view={eye:[-4.2,5,6.2],look:[.1,.8,-.55]};
