// Lecture 15, clip 1: parts of several bad runs make one good run.
import {THREE,C,rng,Arm} from '../stage.js';import * as S from './l15-stitch.sim.js';
const lift=(p,y)=>[p[0],y,p[1]];
export default function stitch(st){
  st.table(4.6,3.2);const arm=new Arm(st);arm.grip=.004;const runs=st.group(),path=st.group(),pad=(p,c)=>st.mesh(new THREE.CylinderGeometry(.13,.13,.02,40),c,[p[0],.011,p[1]]);pad(S.START,C.ink);pad(S.GOAL,C.yellow);
  st.label('pick up',[S.START[0],.02,S.START[1]-.3]);st.label('tray',[S.GOAL[0],.02,S.GOAL[1]-.3]);const mug=st.mug(...S.MUG),lm=st.label('a mug, not in the log',[0,.02,.2]),lh=st.label('hits the mug',[0,.02,.2]);
  const cache=new Map();let r,best=0;const get=p=>{const k=[p.data,p.n,p.d].join('|');if(!cache.has(k)){const R=p.data==='two'?S.two():S.shaky(+p.n,rng(3)),L=R.map(S.len),s=S.solve(R,p.d/S.CM);cache.set(k,{R,L,...s,...S.drive(s.path)})}return cache.get(k)};
  return{
    controls:[{id:'data',type:'choice',label:'What was logged',value:'two',options:[['two','Two runs, each half bad'],['shaky','Many runs, all shaky']]},{id:'d',label:'How far apart two states may be and still count as the same',min:0,max:14,step:.5,value:0,fmt:v=>(+v).toFixed(1)+' cm'},{id:'n',label:'Shaky runs in the log',min:1,max:12,step:1,value:8}],
    steps:[
      {text:'Black: logged runs that carry a part to the tray. One wanders at the end, the other at the start. The learner may only repeat logged moves, and every centimetre costs 1. Red: the best run it can build.',set:{data:'two',d:0,n:8}},
      {text:'At 0 cm the two runs never share a state exactly, so the best it can do is copy the shorter one. Now count states within half a centimetre as the same. It takes the good half of each. That is stitching.',set:{data:'two',d:.5,n:8}},
      {text:'Look closer. These 8 runs are all poor, and no half of any of them is good. The learner still wins by cutting every little detour. Good runs are not needed. Good pieces are.',set:{data:'shaky',d:2,n:8}},
      {text:'Fewer runs leave fewer places to switch. Drag <b>shaky runs</b> down to 1 and watch the best length go back up to that of the log.',set:{data:'shaky',d:2,n:2}},
      {text:'Treat states 12 cm apart as the same and the planned run gets even shorter. It also cuts through the mug. All logged runs went around it, but nobody wrote down why.',set:{data:'shaky',d:12,n:8}},
      {text:'Your turn. With the two bad runs, find the shortest run you can get that still reaches the tray. How much of the gain comes from the first half centimetre?',set:{data:'two',d:14,n:8}}],
    update(p){r=get(p);best=Math.min(...r.L);runs.wipe();r.R.forEach(R=>st.line(R.map(q=>lift(q,.03)),{width:p.data==='two'?3:1.8,opacity:p.data==='two'?.85:.5,parent:runs}));path.wipe();st.line(r.P.map(q=>lift(q,.06)),{color:C.red,width:6,parent:path});if(r.hit)st.line(r.path.map(q=>lift(q,.05)),{color:C.red,width:2,opacity:.45,parent:path});lh.on=r.hit;lm.on=!r.hit;
      const P=r.P.filter((_,i)=>i%2===0||i===r.P.length-1).map(q=>lift(q,.14));arm.play(P,{pause:1.2,next:()=>P})},
    frame(dt){arm.drive(dt)},
    live(p){const L=r.V*S.CM;return{big:[[(best*S.CM).toFixed(0)+' cm','shortest logged run'],[L.toFixed(0)+' cm','the run it builds, on paper'],[r.hit?'no':'yes','reaches the tray',r.hit]],
      tex:String.raw`V(s)\leftarrow\max_{\text{logged moves within }${(+p.d).toFixed(1)}\text{ cm of }s}\big[-\text{cost}+V(s')\big]\qquad V(\text{start})=-${L.toFixed(0)}`}}}}
stitch.view={eye:[1,5.5,5.7],look:[0,.72,-.5]};
