// Lecture 19 clip 5: a policy that keeps both ways round the mug still has one left when a box shows up.
import {THREE,C,rng,Arm} from '../stage.js';import {NX,NZ,START,GOAL,MUG,BOX,solve,roll,stats} from './l19-routes.sim.js';
const D=.27,X=i=>(i-(NX-1)/2)*D,Z=j=>(j-(NZ-1)/2)*D,Y=.17,HY=.05;
export default function routes(st,ui){
  st.table(4.5,3);const arm=new Arm(st);arm.grip=.022;const part=st.mesh(new THREE.BoxGeometry(.18,.16,.18),0x4f6472,[0,.08,0]),mug=st.mug(X(MUG[0]),Z(MUG[1]));mug.scale.set(1.45,1.3,1.45);
  const box=st.mesh(new THREE.BoxGeometry(D*.9,.34,3*D+.05),C.yellow,[X(7),.17,Z(7)+.03]),lb=st.label('new box',[X(7),.17,Z(8.4)]);const tray=st.mesh(new THREE.CylinderGeometry(.19,.19,.02,40),C.yellow,[X(GOAL[0]),.011,Z(GOAL[1])]);st.label('tray',[X(GOAL[0]),.02,Z(GOAL[1])+.32]);st.label('start',[X(START[0]),.02,Z(START[1])+.32]);const le=st.label('gave up here',[0,-9,0]);le.on=false;
  const runs=st.group(),cache=new Map();let r,sig='',u=rng(5),cur=null;const pts=(R,y,jx=0,jz=0)=>R.path.map(([i,j],k)=>{const e=k===0||k===R.path.length-1?0:1;return[X(i)+jx*e,y,Z(j)+jz*e]});
  const get=p=>{const k=[p.al,p.box,p.re].join();if(!cache.has(k)){const s=solve(+p.al,p.re&&p.box),v=rng(21);cache.set(k,{...s,...stats(s.pi,p.box),R:Array.from({length:50},()=>roll(s.pi,p.box,v)),J:Array.from({length:50},()=>[(v()-.5)*.13,(v()-.5)*.13])})}return cache.get(k)};
  const thin=P=>P.filter((q,i)=>i===0||i===P.length-1||Math.hypot(q[0]-P[i-1][0],q[2]-P[i-1][2])>1e-6),next=()=>{cur=roll(r.pi,ui.p.box,u);if(!cur.ok){const P=cur.path;cur.path=P.slice(0,Math.min(P.length,34))}return thin(pts(cur,Y))};
  return{
    controls:[{id:'al',label:'Temperature α',min:0,max:.5,step:.02,value:0,fmt:v=>(+v).toFixed(2)},{id:'box',type:'toggle',label:'Put a box in the way',value:false},{id:'re',type:'toggle',label:'Train again with it',value:false}],
    steps:[
      {text:'Two ways round the mug. The way in front of it is better, but only by 1%. An ordinary policy (α = 0) picks the better one and forgets the other: every red run goes in front.',set:{al:0,box:false,re:false}},
      {text:'After training, someone puts a box in front of the mug. The policy only ever learned one way. It pushes against the box until it gives up, every single time.',set:{al:0,box:true,re:false}},
      {text:'Back to the moment of training, with α = 0.3. The backup now uses the soft maximum, and the policy keeps both ways: about 70% of the runs go in front of the mug, 30% behind it.',set:{al:.3,box:false,re:false}},
      {text:'Same box, same policy, no new training. About 3 in 10 runs still arrive, so a few tries are enough. That is a much better starting point for more training than a policy that never succeeds.',set:{al:.3,box:true,re:false}},
      {text:'It is not free. At α = 0.44 the runs wander, and a normal run costs about 20 where 13.7 is possible. Now tick both boxes. A policy that is trained again with the box there gets past it every time.',set:{al:.44,box:false,re:false}},
      {text:'Your turn. Find an α where a normal run costs less than 15, but at least 1 in 4 runs gets past the box without new training. You need to switch the box on and off.',set:{al:.06,box:false,re:false}}],
    update(p){r=get(p);const s=[p.al,p.box,p.re].join();if(s===sig)return;sig=s;box.visible=lb.on=p.box;runs.wipe();r.R.forEach((R,i)=>st.line(pts(R,.03,...r.J[i]),{color:C.red,width:2,opacity:.3,parent:runs}));u=rng(9);arm.play(next(),{next,pause:.6})},
    frame(dt){arm.drive(dt);const a=arm.pos;part.position.set(a.x,a.y-.08,a.z);const e=cur&&!cur.ok&&arm.job?.done;le.on=!!e;if(e)le.pos.set(a.x-.3,.02,a.z+.3)},
    live(p){const a=+p.al,V=r.V[START[1]*NX+START[0]],q=x=>Math.round(x*100)+'%';return{big:[[q(r.ok),'of runs reach the tray',r.ok<.2],[r.c==null?'none arrive':r.c.toFixed(1),'average cost of a run that arrives'],[q(r.front)+' / '+q(r.back),'pass in front of / behind the mug']],
      tex:a<1e-6?String.raw`V(s)=\max_a\big[r(s,a)+V(s')\big]\qquad V(\text{start})=${V.toFixed(2)}`:String.raw`V(s)=${a.toFixed(2)}\,\log\sum_a\exp\!\Big(\tfrac{r(s,a)+V(s')}{${a.toFixed(2)}}\Big)\quad\;\pi=\exp\!\Big(\tfrac{Q-V}{${a.toFixed(2)}}\Big)\quad\;V(\text{start})=${V.toFixed(2)}`,note:p.box&&!p.re?'The policy was trained without the box. V is what it expects, not what it gets.':''}}}}
routes.view={eye:[1.4,5.4,5.8],look:[0,.85,-.55]};
