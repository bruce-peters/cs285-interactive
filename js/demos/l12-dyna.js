// Lecture 12, clip 3. Dyna in a small grid: every real step is followed by K steps remembered by a learned model.
import {THREE,C,Arm,chart,rng} from '../stage.js';import {tiles,ramp} from '../kit.js';import {head} from './l6-pick.js';import {follow} from './l11-view.js';
import {NX,NZ,NS,DIRS,START,GOAL,wall,agent,step,episode,averager,maxQ,greedy} from './l12-dyna.sim.js';
const KS=[0,1,2,5,10,20,50],SZ=.43,Y=.27,SEED=4,MOVE=10,RUNS=18,WHO=['back','right','front','left'];
export default function dyna(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.013;const T=tiles(st,{nx:NX,nz:NZ,size:SZ}),G=st.group(),H=T.all.map(()=>head(st,G,C.ink,.045)),R=T.all.map(t=>{const m=st.mesh(new THREE.CylinderGeometry(.045,.045,.012,16),C.red,[t.x-.14,.075,t.z+.14]);m.castShadow=false;return m});
  const part=st.mesh(new THREE.BoxGeometry(.15,.15,.15),0x5a7f95,[0,.2,0]);st.label('start',[T.all[START].x,.02,1.28]);st.label('tray',[T.all[GOAL].x+.42,.06,T.all[GOAL].z]);
  let done=false,cur=null,A=null,setup=null,way=[],goal=[0,Y,0],wait=0,cache=new Map();const K=()=>KS[cur.k],at=s=>[T.all[s].x,Y,T.all[s].z];
  const avg=k=>{if(!cache.has(k))cache.set(k,averager(KS[k],RUNS,60,rng,MOVE));return cache.get(k)};
  function draw(){const W=wall(A.gap),n=Array(NS).fill(0);A.last.forEach(s=>n[s]++);T.all.forEach((t,s)=>{const w=W(s),v=-maxQ(A.Q,s),seen=A.Q[s*4]||A.Q[s*4+1]||A.Q[s*4+2]||A.Q[s*4+3];H[s].visible=!w&&s!==GOAL&&!!seen;R[s].visible=n[s]>0&&!w;R[s].scale.set(1+.35*Math.min(4,n[s]),1,1+.35*Math.min(4,n[s]));
      if(w)return void t.set({color:ramp(1,C.ink),h:.12,text:'\u200b'});if(s===GOAL)return void t.set({color:ramp(1),h:.05,text:'\u200b'});
      t.set({color:seen?ramp(.62*Math.exp(-v/7)+.05):ramp(0),h:.05,text:seen?v.toFixed(v<9.95?1:0):'\u200b'});if(seen)H[s].put(t.x,.07,t.z,DIRS[greedy(A.Q,s,()=>0)],.155)})}
  const fresh=(k,runs,moved)=>()=>{setup=()=>{A=agent(rng(SEED));for(let i=0;i<runs;i++)episode(A,KS[k]);if(moved)A.gap='left';A.last=[];home()}};
  // empty gripper back to the start, above the wall
  const home=()=>{const p=at(A.s);part.visible=false;way=[[arm.pos.x,.75,arm.pos.z],[p[0],.75,p[2]],p];goal=way.shift();wait=0};const last=()=>A.lens.length?A.lens.at(-1):null;
  return{
    controls:[{id:'k',label:'Imagined steps K',min:0,max:6,step:1,value:0,fmt:v=>KS[v]},{id:'fin',type:'button',go:1,label:'Finish this run',run:()=>{episode(A,K());home();draw()}},{id:'mv',type:'button',label:'Move the gap in the wall',run:()=>{A.gap=A.gap==='right'?'left':'right';draw()}},{id:'new',type:'button',label:'Forget everything',run:()=>{A=agent(rng(SEED));home();draw()}}],
    steps:[
      {text:'The arm carries a part to the yellow tray, one tile per step, and must pass the gap in the dark wall. Each step costs 1. The number on a tile is $-\\max_aQ(s,a)$: how many steps the arm still expects. This is plain Q-learning. It has just begun and explores. Press <b>Finish this run</b>.',set:{k:0},run:fresh(0,0)},
      {text:'After the first run, 144 steps long. Each real step changed one entry of $Q$ and was then thrown away. The start tile expects 1 more step, and the truth is 11. The second run will be almost as blind as the first.',set:{k:0},run:fresh(0,1)},
      {text:'Same arm, but after every real step it repeats 50 random steps out of its memory of "tile and move led to this tile". That memory is the learned model. Red dots show the tiles that were just updated. After one run of 109 steps, the start tile already expects 8.4.',set:{k:6},run:fresh(6,1)},
      {text:'The chart averages 60 arms. With $K=50$, the third run takes about 30 steps. Plain Q-learning still needs about 40 in run ten. The robot does nothing different in between. The gain comes from 50 cheap updates after each real step.',set:{k:6},run:fresh(6,10)},
      {text:'Now the gap has moved to the left end. The model does not know, and keeps teaching the old way. Press <b>Finish this run</b>. This arm needs 217 steps to unlearn it, then 20, then 16. In the chart, plain Q-learning is no slower in the first run, but it needs far more runs to recover.',set:{k:6},run:fresh(6,10,true)},
      {text:'Your turn. How much imagination is enough? Find the smallest $K$ with which the first five runs take fewer than 60 steps on average. The third number shows this average over 60 arms.',set:{k:1},run:fresh(1,0)}],
    update(p){cur=p;if(setup){setup();setup=null}if(!A)A=agent(rng(SEED));draw()},
    frame(dt){let d=follow(arm,goal,dt,part.visible?3.2:5);if(d<.02&&way.length){goal=way.shift();d=1}else if(d<.02)part.visible=true;part.position.set(arm.pos.x,arm.pos.y-Y+.2,arm.pos.z);wait-=dt;if(d<.02&&done){done=false;home()}else if(d<.02&&wait<=0){const end=step(A,K());wait=.12;if(end){goal=at(GOAL);done=true}else goal=at(A.s);draw();ui.refresh()}
      for(const k of[0,6,cur.k]){const a=avg(k);if(!a.done){const t=performance.now();do a.step();while(!a.done&&performance.now()-t<7);if(a.done)ui.refresh();break}}},
    live(p){const a=avg(p.k),l=last();return{big:[[String(A.n),`real steps in run ${A.lens.length+1}`],[l==null?'–':String(l),'steps in the last run, best is 11'],[a.done?(a.o.slice(0,5).reduce((x,y)=>x+y)/5).toFixed(0):'…',`average of runs 1 to 5 with K = ${KS[p.k]}`],[A.imagined.toLocaleString('en-US'),`imagined steps, ${A.real.toLocaleString('en-US')} real ones`]],
      tex:String.raw`Q(s,a)\leftarrow Q(s,a)+0.5\,\big[-1+\max_{a'}Q(s',a')-Q(s,a)\big]\quad\text{1 real},\ ${KS[p.k]}\text{ imagined}`}},
    plotLabel:'Real steps needed in each run, averaged over 60 arms, without and with imagined steps',
    plot(svg,p){const S=[],mv=A.gap==='left',cut=k=>{const o=avg(k).o;return(mv?o.slice(MOVE):o.slice(0,MOVE)).map((v,i)=>[i+1+(mv?MOVE:0),v])};if(avg(0).done)S.push({pts:cut(0),color:'currentColor',label:'K = 0',dots:1});if(avg(6).done)S.push({pts:cut(6),color:'var(--red)',label:'K = 50',dots:1});if(p.k&&p.k<6&&avg(p.k).done)S.push({pts:cut(p.k),color:'light-dark(#8a7400,#e0bf2e)',label:`K = ${KS[p.k]}`,dots:1});if(S.length)chart(svg,{x:mv?[MOVE+1,RUNS]:[1,MOVE],y:[0,mv?300:150],xl:mv?'run (the gap moved before run 11)':'run',yl:'real steps per run (average of 60 arms)',series:S})}}}
dyna.view={eye:[0,4.9,3.7],look:[0,.05,-.12]};
