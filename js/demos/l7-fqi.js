// Clip 2: fitted Q-iteration from a fixed pile of recorded moves, then the arm follows the argmax.
import {THREE,C,rng,Arm} from '../stage.js';import {tiles,ramp} from '../kit.js';import {cloud} from './l6-pick.js';
import {BX,BZ,TRAY,R,START,WALL,inTray,collect,weights,FQI,reach} from './l7-fqi.sim.js';
const GX=18,GZ=11,SZ=.2;
export default function fqi(st,ui){
  const tb=st.table(),arm=new Arm(st),T=tiles(st,{nx:GX,nz:GZ,size:SZ,gap:.012}),data=st.group(),ro=st.group(),pts=T.all.map(c=>[c.x,c.z]);arm.grip=.004;
  const fence=st.mesh(new THREE.BoxGeometry(.07,.1,WALL.z+BZ),0x3a3d40,[0,.05,(WALL.z-BZ)/2]),tray=st.mesh(new THREE.CylinderGeometry(R,R,.035,40),C.yellow,[TRAY[0],.03,TRAY[1]]);
  st.label('tray',[TRAY[0],.12,TRAY[1]-.36]);st.label('fence',[0,.16,-.95]);const ls=st.label('start',[0,.1,0]);
  let sig='',F=null,D=[],hits=0,cross=0,res={P:[START],ok:false},W=null,share=0;const s0={x:START[0],z:START[1]};
  let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);
  cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const b=cv.getBoundingClientRect(),r=new THREE.Raycaster();r.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=r.intersectObjects([tb,...T.all.map(t=>t.m)])[0];
    if(h){const x=Math.max(-1.7,Math.min(1.7,h.point.x)),z=Math.max(-1,Math.min(1,h.point.z));if(Math.abs(x)>.15||z>WALL.z+.1)ui.set({x,z})}});
  return{
    controls:[{id:'n',label:'Recorded moves N',min:100,max:1200,step:100,value:600},{id:'k',label:'Rounds of Q-iteration K',min:0,max:30,step:1,value:0},{id:'g',label:'Discount γ',min:.5,max:.95,step:.05,value:.9,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:'600 recorded moves (thin lines) from an arm that moved at random, 8 moves at a time from random places. The tray pays 1, the fence blocks. Not one of these runs starts left of the fence and reaches the tray. The arm knows nothing yet.',set:{n:600,k:0,g:.9,x:START[0],z:START[1]}},
      {text:'Round 1. $Q$ was 0 everywhere, so the targets are just the rewards, and the fit learns which moves end on the tray. Stronger yellow means a higher $\\max_a Q$.',set:{n:600,k:1,g:.9,x:START[0],z:START[1]}},
      {text:'Round 5. The same 600 moves get new targets each round: the reward plus $\\gamma$ times the best $Q$ at the next spot. The value moves about one arm step further out per round.',set:{n:600,k:5,g:.9,x:START[0],z:START[1]}},
      {text:'Round 20. The value has gone through the opening and the arm finds its way. It joined pieces of different runs, because the target only needs $(s,a,r,s\')$, not who moved or why. This fit averages nearby steps and pulls toward 0, so its values are low but cannot blow up. A network can (clip 4).',set:{n:600,k:20,g:.9,x:START[0],z:START[1]}},
      {text:'With 100 moves there are holes. Where no recorded move is nearby, this fit says 0 and the chain breaks. More rounds do not help, only more data does.',set:{n:100,k:20,g:.9,x:START[0],z:START[1]}},
      {text:'Your turn. Go back to 600 moves. What is the smallest $K$ that gets the arm from here to the tray? Then click other start points. Which ones need fewer rounds?',set:{n:600,k:7,g:.9,x:START[0],z:START[1]}}],
    update(p){const s=p.n+':'+p.g;if(s!==sig||+p.k<F.k){if(s!==sig){D=collect(+p.n,rng(3));data.wipe();const v=[];hits=cross=0;let from=0;for(const d of D){if(d.t===0)from=d.x;if(d.end){hits++;if(from<0)cross++}v.push(d.x,.02,d.z,d.x2,.02,d.z2)}const ge=new THREE.BufferGeometry();ge.setAttribute('position',new THREE.Float32BufferAttribute(v,3));data.add(new THREE.LineSegments(ge,new THREE.LineBasicMaterial({color:C.ink,transparent:true,opacity:.45})))}
        F=new FQI(D,+p.g);if(s!==sig||!W)W=weights(D,pts,F.C);sig=s}
      while(F.k<+p.k)F.step();T.all.forEach((c,i)=>{const m=Math.max(...F.q(W[i]));c.set({color:ramp(Math.max(0,m)**.3),h:.012})});
      if(p.x!=null){s0.x=+p.x;s0.z=+p.z}res=F.drive([s0.x,s0.z],40);share=reach(F);ls.pos.set(s0.x,.1,s0.z+.24);ro.wipe();if(res.P.length>1){st.line(res.P.map(q=>[q[0],.05,q[1]]),{color:C.red,width:5,parent:ro})}arm.play(res.P.map(q=>[q[0],.2,q[1]]),{once:true})},
    frame(dt){arm.drive(dt)},
    live(p){const q=+p.k?F.q(weights(D,[[s0.x,s0.z]],F.C)[0]):[0],v=Math.max(...q),d=D.find(d=>d.end),i=D.indexOf(d);return{big:[[res.ok?`yes, ${res.P.length-1} moves`:'no','does the arm reach the tray?',!res.ok],[Math.round(share*100)+'%','of 40 other starts work'],[v&&v<.01?v.toFixed(4):v.toFixed(2),'max Q at the start'],[`${hits} / ${cross}`,'moves that hit the tray / from the left side']],
      tex:String.raw`\text{round }${p.k}:\quad y_i=r_i+${(+p.g).toFixed(2)}\,\max_{a'}Q_\phi(s'_i,a'),\qquad\text{then fit }Q_\phi(s_i,a_i)\text{ to the ${p.n} targets}`}}}}
fqi.view={eye:[1.5,5.5,5.3],look:[0,.55,-.5]};
