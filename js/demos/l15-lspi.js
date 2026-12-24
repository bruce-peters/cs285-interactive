// Lecture 15, clip 3: improve the policy from the same log (LSPI), and what moves without data do to it.
import {THREE,C,rng} from '../stage.js';import {arrow,bars,ball,every} from '../kit.js';import * as S from './l15-lstd.sim.js';
const X=1.9,W=2*X/S.NS,px=s=>-X+(s+.5)*W,H=1.3/33.4,ROUNDS=12;
export default function lspi(st){
  st.mesh(new THREE.BoxGeometry(4.2,.06,2.5),0xf4f4f1,[0,-.035,.15]).castShadow=false;
  const R=bars(st,{n:S.NS,x:[-X,X],z:-.8,width:.72,depth:.16,height:1.3}),L=bars(st,{n:S.NS,x:[-X,X],z:-.05,width:.72,depth:.16,height:1.3}),A=Array.from({length:S.GOAL},(_,s)=>arrow(st,[px(s)-.06,.03,1.02],[px(s)+.07,.03,1.02],{color:C.red,r:.012}));
  for(const z of[-.8,-.05])st.mesh(new THREE.BoxGeometry(W*.8,.06,.2),C.yellow,[px(S.GOAL),.03,z]);st.mesh(new THREE.BoxGeometry(W*.8,.03,.4),C.yellow,[px(S.GOAL),.015,.95]);
  st.label('cost if it moves right',[1.15,.55,-.8]);st.label('cost if it moves left',[1.15,.5,-.05]);st.label('what the policy does',[-1.3,.02,1.22]);st.label('black dots: logged moves of each kind',[0,.02,.5]);st.label('tray',[px(S.GOAL),.02,1.22]);
  const M=new THREE.Matrix4(),im=new THREE.InstancedMesh(new THREE.SphereGeometry(.015,8,6),new THREE.MeshStandardMaterial({color:C.ink}),3000);im.frustumCulled=false;st.scene.add(im);
  const g=ball(st,[px(4),.1,.82],{color:C.red,r:.07});let r,at=4,k=0;const u=rng(8);
  const cache=new Map(),get=p=>{const key=[p.left,p.n,p.seen].join('|');if(!cache.has(key)){if(cache.size>60)cache.clear();const D=S.logs(+p.n,+p.left,rng(5)),c=S.count(D),h=S.lspi(D,S.NS,ROUNDS,p.seen);cache.set(key,{D,c,h})}return cache.get(key)};
  const tick=every(.35,()=>{if(!r)return;if(at===S.GOAL||k++>26){at=4;k=0}else if(u()>S.SLIP)at=S.step(at,r.pi[at])});
  return{
    controls:[{id:'left',label:'Moves to the left in the log',min:0,max:.5,step:.01,value:.2,fmt:v=>Math.round(v*100)+'%'},{id:'n',label:'Logged moves, N',min:100,max:3000,step:100,value:600},{id:'k',label:'Rounds of improvement',min:1,max:ROUNDS,step:1,value:6},{id:'seen',type:'toggle',label:'Only moves the log contains',value:false}],
    steps:[
      {text:'The same rail. Now each stop has two bars: the cost still to pay after moving right, and after moving left. Low is good. The policy (arrows) takes the lower bar, shown in red, and the ball follows it to the tray.',set:{left:.2,n:600,k:6,seen:false}},
      {text:'Black dots are logged moves. Here both moves were tried at every stop. The learned policy costs 9.1 on average and the old controller 13.2. No new data was needed.',set:{left:.2,n:600,k:6,seen:false}},
      {text:'Now an old controller that almost always went right. At many stops nobody moved left (no dots). Those bars have height 0, so moving left looks <b>free</b>. The ball turns around and never arrives.',set:{left:.02,n:600,k:6,seen:false}},
      {text:'It takes very little. Here one stop near the tray never saw a left move. The policy goes there on purpose, and so every run ends in front of the tray.',set:{left:.1,n:600,k:6,seen:false}},
      {text:'Only let the policy choose moves that are in the log. The problem is gone. Most of Lecture 16 is about doing this when states and actions are continuous and you cannot simply count.',set:{left:.02,n:600,k:12,seen:true}},
      {text:'Your turn. Keep the limit off and leave 5% left moves. How many logged moves do you need before the ball gets home? What would that number be with 7 joints in place of 2 moves?',set:{left:.05,n:600,k:12,seen:false}}],
    update(p,ch){const c=get(p),h=c.h[Math.min(ROUNDS,+p.k)-1],pi=h.next;r={pi,c:c.c,Q:h.Q,V:S.truth(pi)};const old=S.truth(Array(S.NS).fill(1-p.left)),val=(s,a)=>p.seen&&!r.c[s][a]?null:-h.Q[s][a];r.old=-S.average(old);r.get=-S.average(r.V);r.think=0;r.no=0;
      const vR=[],vL=[],cR=[],cL=[];for(let s=0;s<S.NS;s++){const e=s===S.GOAL,b=val(s,1),a=val(s,0);if(!e){r.think+=Math.min(a??1e9,b??1e9)/S.GOAL;r.no+=+!r.c[s][0]+ +!r.c[s][1]}vR.push(e?.002:Math.max(0,Math.min(1.35,(b??0)*H/1.3)));vL.push(e?.002:Math.max(0,Math.min(1.35,(a??0)*H/1.3)));cR.push(pi[s]?C.red:0xb9b9b3);cL.push(pi[s]?0xb9b9b3:C.red);if(!e){const a=.065*(pi[s]?1:-1);A[s].move([px(s)-a,.03,1.02],[px(s)+a,.03,1.02])}}
      const v=rng(3);c.D.forEach((d,i)=>im.setMatrixAt(i,M.makeTranslation(px(d.s)+(v()-.5)*W*.7,.012,(d.a?-.62:.13)+v()*.26)));im.count=c.D.length;im.instanceMatrix.needsUpdate=true;
      R.set(vR,cR);L.set(vL,cL);if(!(ch&&'k'in ch&&Object.keys(ch).length===1)){at=4;k=0}},
    frame(dt){tick(dt);g.position.x+=(px(at)-g.position.x)*Math.min(1,dt*12)},
    live(p){const s=Math.max(0,r.c.findIndex((c,i)=>i<S.GOAL&&!c[0])),bad=r.c[s][0]===0;return{big:[[r.think.toFixed(1),'cost the policy expects',r.think<r.get-1.5],[r.get.toFixed(1),'cost it really has',r.get>r.old],[r.old.toFixed(1),'cost of the old controller'],[r.no+'','moves with no data',r.no>0&&!p.seen]],
      tex:bad?String.raw`\hat Q(\text{stop }${s+1},\text{left})=${p.seen?String.raw`\text{not allowed}`:'0'}\ \text{ (no data)}\qquad\hat Q(\text{stop }${s+1},\text{right})=${r.Q[s][1].toFixed(1)}\ \text{ (${r.c[s][1]} moves)}`:String.raw`\Phi'_i=\phi\big(s'_i,\pi(s'_i)\big)\qquad\hat Q(\text{stop }10,\text{left})=${r.Q[9][0].toFixed(1)},\ \hat Q(\text{stop }10,\text{right})=${r.Q[9][1].toFixed(1)}`}}}}
lspi.view={eye:[0,3.1,4.1],look:[0,.26,.12]};
