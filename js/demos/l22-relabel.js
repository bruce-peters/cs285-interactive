// 2026 extra: goal-conditioned Q-learning with and without relabeled goals, trained live.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {fly} from './l22-fly.js';import * as O from './l22-relabel.sim.js';
const Sz=.42,EV=50,hist=new Map();
export default function relabelDemo(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.03;const T=tiles(st,{nx:O.NX,nz:O.NZ,size:Sz,gap:.03}),pos=s=>T.at(s%O.NX,s/O.NX|0);T.group.position.z=.02;
  for(const w of O.WALLS){const[x,z]=pos(O.id(...w));st.mesh(new THREE.BoxGeometry(Sz-.02,.34,Sz-.02),0x5b6266,[x,.17,z+.02])}
  const cube=new THREE.Mesh(new THREE.BoxGeometry(.2,.2,.2),new THREE.MeshStandardMaterial({color:0x4f6472,roughness:.5}));cube.castShadow=true;st.scene.add(cube);
  const ring=st.mesh(new THREE.TorusGeometry(.17,.03,12,32),C.yellow,[0,.09,0]);ring.rotation.x=-Math.PI/2;const lg=st.label('g',[0,.35,0]),lh=st.label('start',[0,.1,0]),line=st.group();
  let p={},A=null,key='',sc=0,W=null,seen='',D=null;const memo=new Map();
  let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);
  cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const r=cv.getBoundingClientRect(),q=new THREE.Raycaster();q.setFromCamera(new THREE.Vector2((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2),st.cam);const h=q.intersectObjects(T.all.map(t=>t.m))[0];if(h){const i=T.all.findIndex(t=>t.m===h.object);if(!O.isWall(i))ui.set({g:i})}});
  // Keep one learner per relabel share, and restart it only when asked to go back in time.
  function agent(q){const k=+q.p;let a=memo.get(k);if(!a||a.runs>+q.n){a=O.agent(rng(11),k);memo.set(k,a)}while(a.runs<+q.n)a.run();return a}
  const curve=(pr)=>{if(!hist.has(pr)){const a=O.agent(rng(11),pr),h=[[0,0]];hist.set(pr,{a,h})}return hist.get(pr).h};
  // Fill the chart curves in the background, a slice at a time
  const timer=setInterval(()=>{if(st.dead)return clearInterval(timer);if(document.hidden)return;const t=performance.now();for(const pr of new Set([+p.p,0,.5])){curve(pr);const o=hist.get(pr);while(o.a.runs<800&&performance.now()-t<11){o.a.run();if(o.a.runs%EV===0){o.h.push([o.a.runs,100*o.a.score()]);if(o.a.runs%200===0||o.a.runs===800)ui.refresh()}}}},20);
  return{
    controls:[{id:'p',label:'Relabeled steps',min:0,max:1,step:.25,value:0,fmt:v=>Math.round(v*100)+'%'},{id:'n',label:'Runs collected',min:0,max:800,step:20,value:200},{id:'g',label:'Goal',min:0,max:53,step:1,value:14,fmt:v=>'col '+(v%9+1)+', row '+((v/9|0)+1)},{id:'h',type:'choice',label:'Start',value:'far',options:[['far','Start: behind the wall'],['near','Start: next to it']]}],
    steps:[
      {text:'One policy should reach any tile (click one to set the goal $g$). Reward is −1 per step until the goal, so $-V(s,g)$ is the number of steps left. Tiles show that number, as learned. After 200 runs most are blank: the runs almost never hit the goal they were given, so there was nothing to learn from.',set:{p:0,n:200,g:14,h:'far'}},
      {text:'Same number of runs, but half of the replayed steps get a new goal: a tile that the same run did reach later. A failed run for one goal is a success for another. Now far more tiles are filled in.',set:{p:.5,n:200,g:14,h:'far'}},
      {text:'After 800 runs nearly every start and goal works. The numbers behave like a distance that knows about the wall: tiles just across the wall are close by eye and many steps away.',set:{p:.5,n:800,g:53,h:'far'}},
      {text:'Relabel everything. Now each goal is only ever trained with starts from runs that really got there, so long trips stay blank for longer. Keeping half of the commanded goals lets Q-learning join short pieces into long routes.',set:{p:1,n:400,g:51,h:'far'}},
      {text:'Your turn. How many runs does it take to solve 80% of all start and goal pairs with half of the goals relabeled? Can you get there at all with 0% or with 100%?',set:{p:.5,n:100,g:51,h:'far'}}],
    update(q){p=q;let g=+q.g;if(O.isWall(g))g=g-1;A=agent(q);const k=[q.p,q.n].join();if(k!==key){key=k;sc=A.score()}const h=O.id(...(q.h==='far'?[0,5]:[3,5]));if(g===h)g=h+1;W=A.walk(g,h);D=O.steps(h)[g];
      for(let s=0;s<O.S;s++){if(O.isWall(s)){T.all[s].set({color:ramp(0),h:.03,text:''});continue}const v=-A.V(s,g),ok=v<O.CAP;T.all[s].set({color:ok?ramp(.85-.7*Math.min(1,v/20)):ramp(0),h:.05,text:ok?Math.round(v):''})}
      const[x,z]=pos(g);ring.position.set(x,.09,z+.02);lg.pos.set(x,.42,z);const[a,b]=pos(h);lh.pos.set(a,.1,b+.3);line.wipe();const P=W.P.map(s=>{const[x,z]=pos(s);return[x,z+.02]});st.line(P.map(q=>[q[0],.1,q[1]]),{color:C.red,width:6,parent:line});fly(arm,P.map(q=>[q[0],.3,q[1]]),{pause:1.4})},
    frame(dt){arm.drive(dt);cube.position.set(arm.pos.x,arm.pos.y-.08,arm.pos.z)},
    live(q){const v=W.ok?W.P.length-1:null;return{big:[[Math.round(100*sc)+'%','of all start and goal pairs solved',sc<.4],[v??'not solved',v==null?'this trip':'steps for this trip',v==null],[D,'steps on the shortest route']],
      tex:String.raw`Q(s,a,g)\leftarrow -1+\max_{a'}Q(s',a',g),\qquad g=\begin{cases}\text{a state reached later}&\text{chance }${(+q.p).toFixed(2)}\\\text{the commanded goal}&\text{chance }${(1-q.p).toFixed(2)}\end{cases}`,note:''}},
    plotLabel:'Share of start and goal pairs solved against runs collected',
    plot(svg,q){const c={0:'currentColor',.5:'var(--red)'},L=[...new Set([0,.5,+q.p])];chart(svg,{x:[0,800],y:[0,100],xl:'runs collected',yl:'start and goal pairs solved, %',mark:+q.n,series:L.map(v=>({pts:curve(v),color:c[v]??'light-dark(#8a7400,#e0bf2e)',label:v?v*100+'% relabeled':'no relabeling',dash:v!==+q.p}))})}}}
relabelDemo.view={eye:[0,5.3,4.3],look:[0,.32,-.15]};
