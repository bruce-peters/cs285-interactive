// 2026 extra, second demo: a high level that picks subgoals and a low level that walks straight to them.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {fly} from './l22-fly.js';import * as O from './l22-boss.sim.js';import {boss as TAB,bossAt} from './l22-tables.sim.js';
const Sz=.29,KS=[1,2,3,4,5,6,8,10,12,16,20,30,40],memo=new Map();
export default function bossDemo(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.02;const T=tiles(st,{nx:O.NX,nz:O.NZ,size:Sz,gap:.02}),pos=s=>T.at(s%O.NX,s/O.NX|0);
  for(const w of O.WALLS){const[x,z]=pos(O.id(...w));st.mesh(new THREE.BoxGeometry(Sz-.01,.3,Sz-.01),0x5b6266,[x,.15,z])}
  const puck=new THREE.Mesh(new THREE.CylinderGeometry(.09,.09,.12,24),new THREE.MeshStandardMaterial({color:0x4f6472,roughness:.5}));puck.castShadow=true;st.scene.add(puck);const G=pos(O.id(...O.GOAL)),S0=pos(O.id(...O.START));
  const ring=st.mesh(new THREE.TorusGeometry(.12,.025,12,32),C.yellow,[G[0],.08,G[1]]);ring.rotation.x=-Math.PI/2;st.label('goal: reward 1',[G[0]-.05,.42,G[1]-.05]);st.label('start',[S0[0],.1,S0[1]+.3]);const ln=st.group(),flags=st.group();let p={},A=null,R=null,wait=0;
  const learner=(k,n)=>{const q=k+'|'+n;if(!memo.has(q)){const a=O.boss(k,rng(8));for(let i=0;i<n;i++)a.episode();const u=a.episode(0,false);memo.set(q,{a,u})}return memo.get(q)};
  const rate=(k,n)=>TAB[k][bossAt.indexOf(n)];
  return{
    controls:[{id:'flat',type:'choice',label:'Controller',value:'flat',options:[['flat','One level: pick every move'],['two','Two levels: pick subgoals']]},{id:'k',label:'Steps before a new subgoal, k',min:0,max:12,step:1,value:3,fmt:v=>KS[v]},{id:'n',label:'Practice runs of 120 steps',min:0,max:5,step:1,value:2,fmt:v=>bossAt[v]}],
    steps:[
      {text:'Push a puck around two walls. The only reward is 1 at the goal, at least 26 moves away. One level: Q-learning picks every single move, with 15% random ones. After 100 practice runs it has learned nothing, because random moves never got it to the goal.',set:{flat:'flat',k:3,n:2}},
      {text:'Two levels. The high level only chooses a subgoal $z$ (yellow pins) every 4 steps. The low level just goes straight towards it and stops at walls. Red is the route after the same 100 practice runs. With subgoals, even random choices travel far, so the reward is found early.',set:{flat:'two',k:3,n:2}},
      {text:'New subgoal at every step. The high level now has as many decisions to make as before, and its choices cancel out. Hierarchy helps because one choice lasts for a while.',set:{flat:'two',k:0,n:2}},
      {text:'Hold each subgoal for 40 steps. Now there are only 3 choices per run, but this low level cannot get around a wall, so most of that time is wasted. The chart has its best point in between.',set:{flat:'two',k:12,n:2}},
      {text:'Your turn. You may only practise 50 times. Which $k$ gives the best chance? Then go to 400 runs and see how much the choice of $k$ still matters.',set:{flat:'two',k:3,n:1}}],
    update(q){p=q;const k=q.flat==='flat'?0:KS[q.k],n=bossAt[q.n],L=learner(k,n);A=L.a;R=L.u;ln.wipe();flags.wipe();const P=R.P.map(s=>pos(s)),keep=P.filter((c,i)=>!i||c[0]!==P[i-1][0]||c[1]!==P[i-1][1]);
      let m=1e-9;for(let s=0;s<O.S;s++)m=Math.max(m,A.mx(s));for(let s=0;s<O.S;s++)T.all[s].set({color:O.isWall(s)?ramp(0):ramp(.9*Math.pow(A.mx(s)/Math.max(m,.02),1.5)),h:.04});
      st.line(keep.map(c=>[c[0],.09,c[1]]),{color:C.red,width:6,parent:ln});const seen=new Set();for(const[,z]of R.ok?R.zs:R.zs.slice(0,6)){if(seen.has(z))continue;seen.add(z);const[x,y]=pos(z),pin=new THREE.Mesh(new THREE.ConeGeometry(.05,.22,16),new THREE.MeshStandardMaterial({color:C.yellow}));pin.rotation.x=Math.PI;pin.position.set(x,.19,y);pin.castShadow=true;flags.add(pin)}
      fly(arm,keep.slice(0,60).map(c=>[c[0],.22,c[1]]),{pause:1.4})},
    frame(dt){arm.drive(dt);puck.position.set(arm.pos.x,arm.pos.y-.09,arm.pos.z)},
    live(q){const k=q.flat==='flat'?0:KS[q.k],n=bossAt[q.n],r=rate(k,n);return{big:[[R.ok?R.t+' steps':'never','this learner reaches the goal',!R.ok],[Math.round(100*r)+'%','of runs succeed by then, average of 40 learners',r<.5],[k?Math.ceil(120/k):120,'decisions per run']],
      tex:k?String.raw`Q(s_t,z_t)\leftarrow\sum_{t'=t}^{t+${k-1}}\gamma^{t'-t}\,r(s_{t'})+\gamma^{${k}}\max_{z}Q(s_{t+${k}},z),\qquad \pi_{lo}(a\mid s,z)\text{ walks towards }z`:String.raw`Q(s_t,a_t)\leftarrow r(s_t)+\gamma\max_{a}Q(s_{t+1},a)`,note:'The learner on the table practises live in your browser. The average over 40 learners and the chart were computed beforehand with the same code.'}},
    plotLabel:'Share of successful runs against how long each subgoal lasts',
    plot(svg,q){const n=bossAt[q.n];chart(svg,{x:[0,40],y:[0,100],xl:'steps before a new subgoal, k',yl:`runs that succeed after ${n} practice runs, %`,...(q.flat==='two'?{mark:KS[q.k]}:{}),series:[{pts:KS.map(k=>[k,100*rate(k,n)]),color:'var(--red)',label:'two levels',dots:1},{pts:[[0,100*rate(0,n)],[40,100*rate(0,n)]],color:'currentColor',label:'one level',dash:1}]})}}}
bossDemo.view={eye:[0,5.1,4.2],look:[0,.32,-.2]};
