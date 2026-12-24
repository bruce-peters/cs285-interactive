// Lecture 1, clip 3: copying the data against optimizing over the same data.
import {THREE,C,rng,Arm} from '../stage.js';import {ramp} from '../kit.js';import * as S from './l1-stitch.sim.js';
const Q=.42,XY=s=>[(s%S.NX-4)*Q,((s/S.NX|0)-2.5)*Q];
export default function stitch(st,ui){
  st.table(4.6,3.2);const arm=new Arm(st);arm.grip=.004;const runs=st.group(),path=st.group(),T=[];
  for(let s=0;s<S.NX*S.NZ;s++){const[x,z]=XY(s),m=st.mesh(new THREE.BoxGeometry(Q-.03,.02,Q-.03),0xffffff,[x,.01,z]);m.castShadow=false;T.push(m)}
  const put=(t,s,dx,dz)=>{const[x,z]=XY(s);return st.label(t,[x+dx,.02,z+dz])};put('start',S.START,-.42,.12);put('goal: +1',S.GOAL,.1,.42);put('wrong bin: 0',S.WRONG,.12,-.38);put('other start',S.OTHER,-.1,-.36);const lx=st.label('runs cross here',[-.15,.02,.72]);
  const mark=(s,c)=>{const[x,z]=XY(s),m=st.mesh(new THREE.TorusGeometry(.15,.035,12,32),c,[x,.05,z]);m.rotation.x=-Math.PI/2};mark(S.GOAL,C.yellow);mark(S.START,C.ink);
  let D,N,V={},key='',seed=1,route=[],copy=0,res=[0,0];const flat=r=>r.map(s=>{const[x,z]=XY(s);return[x,.1,z]});
  const draw=p=>{route=p.how==='copy'?S.copyRun(N,rng(seed*37)):S.bestRun(N,V);path.wipe();st.line(route.map(s=>{const[x,z]=XY(s);return[x,.06,z]}),{color:C.red,width:5,parent:path})};
  let cur;const again=()=>{if(cur.how!=='copy')return flat(route);seed++;draw(cur);return flat(route)};
  return{
    controls:[{id:'how',type:'choice',label:'What to do with the recorded runs',value:'copy',options:[['copy','Copy the data'],['opt','Optimize over the data']]},{id:'b',label:'Runs to the goal, of 20',min:1,max:19,step:1,value:4},{id:'k',label:'Sweeps of optimization, k',min:0,max:12,step:1,value:12},{id:'cross',type:'toggle',label:'The two kinds of runs cross',value:true}],
    steps:[
      {text:'20 recorded runs (black). From our start, all of them went to the wrong bin. The 4 that reached the goal began at another corner. No run ever went from our start to the goal. The red line is one try of a robot that copies the runs.',set:{how:'copy',b:4,k:12,cross:true}},
      {text:'Copying repeats what was recorded, as often as it was recorded. Where the runs cross, 4 of 20 went to the goal, so the copy gets there 20% of the time. Drag <b>runs to the goal</b> up. The copy improves only as far as the data does.',set:{how:'copy',b:4,k:12,cross:true}},
      {text:'Optimize over the same 20 runs. It takes the first half of one kind of run and the second half of the other. That is a route nobody showed, and it works every time.',set:{how:'opt',b:4,k:12,cross:true}},
      {text:'How it works: start at the goal and pass its value back one step per sweep. Drag <b>sweeps</b> from 0 up. The yellow must reach the cell next to our start before the arm knows where to go.',set:{how:'opt',b:4,k:4,cross:true}},
      {text:'Now the two kinds of runs never meet. No amount of optimization helps, since the data has no link from our start to the goal. The robot would need to try new moves itself.',set:{how:'opt',b:4,k:12,cross:false}},
      {text:'Your turn. Let them cross again. Can copying ever match optimizing here? And what is the smallest number of sweeps that still works?',set:{how:'copy',b:10,k:5,cross:true}}],
    update(p,ch){if(p.how==='copy'&&!('how'in ch)&&'k'in ch)return ui.set({how:'opt'}); // copying has no sweeps
      cur=p;const k=p.b+'|'+p.cross;if(k!==key){key=k;D=S.data(p.cross,+p.b,rng(2));N=S.table(D);copy=S.copyChance(N);runs.wipe();const u=rng(6);for(const d of D){const a=(u()-.5)*.16,b=(u()-.5)*.16;st.line(d.map(s=>{const[x,z]=XY(s);return[x+a,.035,z+b]}),{width:1.8,opacity:.6,parent:runs})}lx.on=p.cross}
      V=S.sweep(N,+p.k);const opt=p.how==='opt';T.forEach((m,s)=>{const v=s===S.GOAL&&p.k>0?1:V[s]??0;m.material.color.setRGB(...(opt?ramp(v,C.yellow,0xf4f4f1):ramp(0,C.yellow,0xf4f4f1)))});draw(p);arm.play(flat(route),{next:again,pause:1.2})},
    frame(dt){arm.drive(dt)},
    live(p){const ok=S.bestRun(N,V).at(-1)===S.GOAL,v=V[S.START]??0;return p.how==='copy'?{big:[['0 of 20','recorded runs go from our start to the goal'],[Math.round(copy*100)+'%','of copied runs reach the goal',copy<.9],[p.cross?`${p.b} of 20`:'none','recorded runs lead to the goal from the crossing']],
        tex:String.raw`\pi(a\mid s)=\frac{\text{times the data did }a\text{ in }s}{\text{times the data was in }s}${p.cross?String.raw`\qquad\text{at the crossing: }\frac{${p.b}}{20}`:''}`}:
      {big:[['0 of 20','recorded runs go from our start to the goal'],[ok?'100%':'0%',ok?`of runs reach the goal, in ${route.length-1} moves`:'of runs reach the goal',!ok],[v.toFixed(2),'value of our start']],
        tex:String.raw`V(s)\leftarrow\max_{a\text{ in the data}}\big[r+0.9\,V(s')\big]\qquad V(\text{start})=${v>0?`0.9^{${route.length-2}}=${v.toFixed(2)}`:'0'}\ \text{ after }k=${p.k}`,
        note:ok&&!v?'Our start still has value 0, but the cell next to it does not. That is all the arm needs to pick the right move.':''}}}}
stitch.view={eye:[1.2,6,5.4],look:[0,.55,-.35]};
