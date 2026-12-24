// Lecture 16, clip 3: plan in a learned model, and make places the model does not know cost more.
import {THREE,C,rng,Arm} from '../stage.js';import {ramp} from '../kit.js';import * as S from './l16-mopo.sim.js';
const P3=(p,y)=>{const[x,z]=S.at(...p);return[x,y,z]};
export default function mopo(st){
  st.table(4.6,3.2);const arm=new Arm(st);arm.grip=.004;const T=[];for(let j=0;j<S.NZ;j++)for(let i=0;i<S.NX;i++){const[x,z]=S.at(i,j),m=st.mesh(new THREE.BoxGeometry(S.CELL-.012,.02,S.CELL-.012),0xffffff,[x,.01,z]);m.castShadow=false;T.push(m)}
  const box=st.mesh(new THREE.BoxGeometry(S.CELL*5,.42,S.CELL*5),0xb08d5b,[0,.22,0]),[mx,mz]=S.at(7,12.5),mat=st.mesh(new THREE.BoxGeometry(S.CELL*5,.012,S.CELL*4),0x6d7f8a,[mx,.022,mz]);mat.castShadow=false;
  const runs=st.group(),path=st.group();st.label('start',P3([1,4.7],.02));st.label('tray',P3([21,4.7],.02));const lb=st.label('a box, not in the log',[0,.02,.6]),lh=st.label('hits the box',[0,.02,.6]);st.label('sticky mat: 3x slower',[mx-.2,.02,mz+.32]);const pad=(p,c)=>st.mesh(new THREE.CylinderGeometry(.1,.1,.02,32),c,P3(p,.03));pad(S.START,C.ink);pad(S.GOAL,C.yellow);
  const cache=new Map();let r;
  return{
    controls:[{id:'l',label:'Penalty for not knowing, λ',min:0,max:5,step:.25,value:0,fmt:v=>(+v).toFixed(2)},{id:'n',label:'Logged runs',min:2,max:12,step:1,value:6},{id:'show',type:'choice',label:'Color of the table',value:'u',options:[['u','Color: how unsure the models are, u'],['m','Color: predicted cost']]},{id:'box',type:'toggle',label:'The box is really there',value:true}],
    steps:[
      {text:'The arm must bring a part from the start to the tray. Black: 6 logged runs, all wide around the middle. From them we fit 5 small models of what a step costs in each cell. The table is red where the 5 models disagree. That is our $u$. (The thick red line comes next.)',set:{l:0,n:6,show:'u',box:true}},
      {text:'Plan inside the model without a penalty (red line). Color is now the predicted cost. The model sees nothing special in the middle, since no log went there. So the straight way looks best, and the arm hits the box. A planner finds such blind spots quickly.',set:{l:0,n:6,show:'m',box:true}},
      {text:'MOPO: subtract $\\lambda u$ from the reward. At $\\lambda=1$ the middle costs more than the way around it. The arm arrives, and its run costs less than every logged one.',set:{l:1,n:6,show:'u',box:true}},
      {text:'Turn $\\lambda$ up to 5. The plan now stays on cells that the logs cover well. That is safe, and a bit longer than it has to be.',set:{l:5,n:6,show:'u',box:true}},
      {text:'Now take the box away. The careful plan still goes around an empty table, because the log cannot tell it that the middle is free. This is the price of being careful. Only new data can remove it.',set:{l:1,n:6,show:'u',box:false}},
      {text:'Your turn. Put the box back. Find the smallest $\\lambda$ that keeps the arm safe with 6 logged runs. Does the same value still work with 2 runs, or with 12?',set:{l:0,n:6,show:'u',box:true}}],
    update(p,ch){if(!cache.has(p.n)){const D=S.runs(rng(5),+p.n);cache.set(p.n,{D,E:S.ensemble(D,rng(25))})}const{D,E}=cache.get(p.n),pl=S.plan(E,+p.l),d=S.drive(pl.path,p.box);r={...pl,...d,E,best:Math.min(...D.map(q=>S.drive(q,true).cost))};
      T.forEach((m,k)=>m.material.color.setRGB(...(p.show==='u'?ramp(E.sd[k]/.9,C.red,0xf4f4f1):ramp((E.mean[k]-.2)/2.6,C.yellow,0xf4f4f1))));box.visible=lb.on=p.box;lh.on=d.hit;if(d.hit)lb.on=false;mat.visible=p.show==='u';
      runs.wipe();D.forEach(q=>st.line(q.map(c=>P3(c,.04)),{width:2,opacity:.6,parent:runs}));path.wipe();st.line(pl.path.map(c=>P3(c,.07)),{color:C.red,width:3,opacity:.5,parent:path});st.line(d.P.map(c=>P3(c,.075)),{color:C.red,width:7,parent:path});
      const Q=d.P.map(c=>P3(c,.16));arm.play(Q,{pause:1.2,next:()=>Q})},
    frame(dt){arm.drive(dt)},
    live(p){return{big:[[r.model.toFixed(1),'cost the model predicts'],[r.hit?'crash':r.cost.toFixed(1),'real cost',r.hit],[r.best.toFixed(1),'best logged run'],[r.u.toFixed(1),'total u along the plan',r.u>4.95]],
      tex:String.raw`\tilde r=r-${(+p.l).toFixed(2)}\,u(s,a)\qquad\text{plan: }\sum\tilde r=-${r.model.toFixed(1)}-${(+p.l).toFixed(2)}\cdot${r.u.toFixed(1)}=-${(r.model+p.l*r.u).toFixed(1)}`}}}}
mopo.view={eye:[1,5.7,5.7],look:[0,.72,-.45]};
