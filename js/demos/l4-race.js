// Lecture 4, clip 5: fewest samples is not the same as fastest. Costs measured on the grid of clip 4.
import {THREE,C} from '../stage.js';import {COUNT,ORDER,cost,total,winner} from './l4-race.sim.js';import {clock} from './l4-loop.js';
const X=i=>-1.84+i*.92,SEC=[.001,.01,.1,1,10,60],COP=[1,2,5,10,20,40],MS=[.01,.1,1,10,100],H=1.45;
export default function race(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(4.9,.06,2.1),C.table,[0,-.03,.2]);fl.castShadow=false;
  const B=ORDER.map((k,i)=>{const mk=c=>st.mesh(new THREE.BoxGeometry(.5,1,.5),c,[X(i),.5,0]);st.label(COUNT[k].name,[X(i),.02,.62]);st.label(COUNT[k].episodes+' episodes',[X(i),.02,.95]);return{g:mk(0x55595a),r:mk(C.red),l:st.label('',[X(i),1,0]),h:[0,0]}});
  const ring=st.mesh(new THREE.BoxGeometry(.8,.02,1.5),C.yellow,[0,.005,.42]);ring.castShadow=false;st.label('grey: collecting samples',[.62,.02,1.38]);st.label('red: computing',[1.75,.02,1.38]);
  const A=p=>[SEC[p.s],COP[p.c],MS[p.m]],vals=a=>({s:SEC.indexOf(a[0]),c:COP.indexOf(a[1]),m:MS.indexOf(a[2])});
  return{
    controls:[{id:'s',label:'Seconds per episode',min:0,max:5,step:1,value:4,fmt:v=>SEC[v]+' s'},{id:'c',label:'Robots in parallel',min:0,max:5,step:1,value:0,fmt:v=>COP[v]},{id:'m',label:'Time per update',min:0,max:4,step:1,value:2,fmt:v=>MS[v]+' ms'}],
    steps:[
      {text:'We solved the grid from clip 4 with five kinds of algorithm and counted what each needed. On one real arm (10 s per episode) collecting is slow. So the method with the fewest episodes wins.',set:vals([10,1,1])},
      {text:'The same task in a simulator: 0.01 s per episode. Now computing takes the time. The model-based method needed the fewest episodes, but it plans a lot, and it comes last.',set:vals([.01,1,1])},
      {text:'Run 40 simulators side by side. The method that wastes the most samples is now the fastest. Evolution can try 40 policies at once and does little computing. Wall clock time is not sample efficiency.',set:vals([.01,40,1])},
      {text:'A big network makes each update slow (10 ms). With one real arm, collecting and computing now both matter. Compare the grey and red parts before you choose.',set:vals([10,1,10])},
      {text:'Your turn. Find settings where policy gradient beats Q-learning. How many robots do you need at 10 s per episode? Why does adding more robots stop helping?',set:vals([10,1,1])}],
    update(p){const a=A(p),c=ORDER.map(k=>cost(k,...a)),m=Math.max(...c.map(v=>v[0]+v[1])),w=winner(...a);B.forEach((b,i)=>{b.t=[c[i][0]/m*H,c[i][1]/m*H];b.l.text(clock(c[i][0]+c[i][1]))});ring.position.x=X(ORDER.indexOf(w))},
    frame(dt){const k=Math.min(1,dt*7);for(const b of B){b.h=b.h.map((v,i)=>v+(b.t[i]-v)*k);const[g,r]=b.h;b.g.scale.y=Math.max(.004,g);b.g.position.y=g/2+.01;b.r.scale.y=Math.max(.004,r);b.r.position.y=g+r/2+.01;b.l.pos.y=g+r+.16}},
    live(p){const a=A(p),w=winner(...a),c=COUNT[w],[x,y]=cost(w,...a),n=Math.min(a[1],c.batch);return{big:[[c.name,'is the fastest here'],[clock(x+y),'on the clock'],[c.episodes,'episodes. The least anyone needed: 13'],[Math.round(100*x/(x+y))+'%','of its time spent on samples']],
      tex:String.raw`\text{time}=\underset{\text{samples}}{\frac{${c.episodes}\cdot ${a[0]}\text{ s}}{${n}}}+\underset{\text{updates}}{${c.updates.toLocaleString('en').replace(',','{,}')}\cdot ${a[2]}\text{ ms}}=\text{${clock(x+y)}}`,
      note:'Medians of 61 runs each on this one small grid. The order can differ on other tasks. Copies only help up to the number of episodes per update (1, 1, 10, 10, 40).'}}}}
race.view={eye:[.4,3.0,5.1],look:[0,.55,.1]};
