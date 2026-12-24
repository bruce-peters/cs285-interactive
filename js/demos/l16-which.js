// Lecture 16, clip 4: five offline methods on the same logs. Every bar is a real result on this small table.
import {THREE,C,rng} from '../stage.js';import {ramp} from '../kit.js';import * as S from './l16-which.sim.js';
const Q=.3,XY=s=>[(s%S.NX-4)*Q,((s/S.NX|0)-2.5)*Q+1.0],KEY=['clone','best','plain','iql','cql'],NAME={clone:'clone',best:'best 25%',plain:'plain Q',iql:'IQL',cql:'CQL'},REP=16;
export default function which(st,ui){
  st.mesh(new THREE.BoxGeometry(4.6,.06,3.9),0xf4f4f1,[0,-.035,.35]).castShadow=false;const runs=st.group();
  for(let s=0;s<S.NS;s++){const[x,z]=XY(s),m=st.mesh(new THREE.BoxGeometry(Q-.02,.02,Q-.02),s===S.TRAY?C.yellow:0xffffff,[x,.01,z]);m.castShadow=false}for(const s of S.JAR){const[x,z]=XY(s);st.mesh(new THREE.CylinderGeometry(.09,.1,.24,24),0x9fc4cf,[x,.13,z],{roughness:.15,transparent:true,opacity:.75})}
  const p0=XY(S.START),p1=XY(S.TRAY);st.mesh(new THREE.CylinderGeometry(.08,.08,.03,24),C.ink,[p0[0],.03,p0[1]]);st.label('start',[p0[0]-.35,.02,p0[1]]);st.label('tray',[p1[0]+.35,.02,p1[1]]);st.label('glass jars',[0,.3,XY(S.JAR[0])[1]-.05]);
  const bx=i=>-1.6+i*.8,B=KEY.map((k,i)=>st.mesh(new THREE.BoxGeometry(.42,1,.3),C.red,[bx(i),.5,-.75])),L=KEY.map((k,i)=>st.label(NAME[k],[bx(i),0,-.45])),N=KEY.map((k,i)=>st.label('',[bx(i),1,-.75]));const bar=st.line([[-2,0,-.58],[2,0,-.58]],{width:3}),lo=st.label('the operators',[2.45,.5,-.58]);
  let r=null,cur;const cache=new Map();const step=()=>{const s=++r.n,D=S.logs(+cur.n,cur.good/100,cur.eps/100,rng(s));r.old+=D.filter(d=>d.R.at(-1)[3]===S.TRAY).length/D.length;for(const k of KEY){const e=S.evaluate(S.methods[k](D,rng(s+50)));r.t[k]+=e.tray;r.j[k]+=e.jar}};
  const draw=()=>{const h=1.35;KEY.forEach((k,i)=>{const v=r.t[k]/r.n;B[i].scale.y=Math.max(.01,v*h);B[i].position.y=Math.max(.01,v*h)/2;B[i].material.color.setHex(v>r.old/r.n+.02?C.red:0xb9b9b3);N[i].pos.y=v*h+.1;N[i].text(Math.round(v*100)+'%')});bar.position.y=lo.pos.y=r.old/r.n*h};
  return{
    controls:[{id:'good',label:'Operators who know a good route',min:0,max:100,step:10,value:100,fmt:v=>v+'%'},{id:'n',label:'Logged runs',min:5,max:150,step:5,value:20},{id:'eps',label:'Random moves in the log',min:0,max:50,step:5,value:5,fmt:v=>v+'%'}],
    steps:[
      {text:'A small table: bring the part from the start to the tray, past two glass jars. Black: logged runs. Five methods learn from the same log: clone all runs, clone the best 25%, plain Q-learning, IQL and CQL. Each bar is the share of runs that reach the tray. The black line: the operators.',set:{good:100,n:20,eps:5}},
      {text:'All operators are good here. Cloning is as good as anything else, and it has nothing to tune. If your log looks like this, stop at cloning.',set:{good:100,n:20,eps:5}},
      {text:'Now 20% of the operators know the way and the rest wander about. Cloning copies the mix. Cloning only the best quarter of the runs helps. IQL and CQL do better still, because they also use the good parts of the other runs.',set:{good:20,n:20,eps:5}},
      {text:'Plain Q-learning fails in every setting so far. Moves without data keep the first guess of the network, here a random number between -1 and 1, and the max finds the highest one.',set:{good:20,n:60,eps:5}},
      {text:'Very little data: 5 runs. "Best 25%" is now one single run, and it does not say what to do after a slip. IQL and CQL learn from all 5 runs and hold up better.',set:{good:20,n:5,eps:5}},
      {text:'Your turn. Can you find any log where plain Q-learning gets above 40%? What must the log contain for that, and could you record such data on a real arm?',set:{good:20,n:150,eps:10}}],
    update(p){cur=p;const k=p.good+'|'+p.n+'|'+p.eps;if(!cache.has(k))cache.set(k,{n:0,old:0,t:Object.fromEntries(KEY.map(k=>[k,0])),j:Object.fromEntries(KEY.map(k=>[k,0]))});r=cache.get(k);if(!r.n)step();draw();
      runs.wipe();const u=rng(4);S.logs(+p.n,p.good/100,p.eps/100,rng(1)).slice(0,25).forEach(d=>{const a=(u()-.5)*.16,b=(u()-.5)*.16;st.line([S.START,...d.R.map(q=>q[3])].map(s=>{const[x,z]=XY(s);return[x+a,.035,z+b]}),{width:1.6,opacity:.45,parent:runs})})},
    frame(){if(r&&r.n<REP){step();draw();ui.refresh()}},
    live(p){const v=k=>Math.round(r.t[k]/r.n*100),j=k=>Math.round(r.j[k]/r.n*100);return{big:[[Math.round(r.old/r.n*100)+'%','operators reach the tray'],[v('clone')+'%','cloning'],[v('iql')+'% / '+v('cql')+'%','IQL / CQL'],[j('plain')+'%','plain Q-learning hits a jar',j('plain')>5]],
      tex:String.raw`\text{IQL: }V\leftarrow\text{expectile}_{0.9}\,Q(s,a_{\text{logged}})\qquad\text{CQL: }Q\text{ with a penalty, }\alpha=0.1`,note:`Average over ${r.n} different logs of the same kind. Toy numbers: they show the pattern, not what you will get on your task.`}}}}
which.view={eye:[0,3.7,5],look:[0,.42,.3]};
