// Lecture 23 clip 1: the same algorithm, the same settings, 20 different lucks.
import {THREE,C,rng,chart} from '../stage.js';import {OK,ITERS,seeds} from './l23-seeds.sim.js';
const N=20,LR=[.0003,.001,.003,.01,.03,.1,.3],X=t=>-2.15+4.1*t/ITERS,Z=i=>-1.45+2.9*i/(N-1),HH=v=>Math.min(v,6)/6*1.15+.02,avg=(L,a,b)=>L[0].map((_,t)=>L.slice(a,b).reduce((s,l)=>s+l[t],0)/(b-a));
export default function seedsDemo(st){
  const fl=st.mesh(new THREE.BoxGeometry(5.1,.06,3.5),0xc4c9c7,[.12,-.03,0]);fl.castShadow=false;st.line([[X(0),.012,-1.6],[X(0),.012,1.6]],{width:2});
  const lines=st.group(),ends=Array.from({length:N},(_,i)=>st.mesh(new THREE.SphereGeometry(.062,20,14),C.yellow,[X(ITERS)+.13,.06,Z(i)]));st.label('start of training',[X(0)+.1,.02,1.75]);st.label('end of training',[X(ITERS),.02,1.75]);st.label('height: distance from the hole',[X(ITERS*.5),.02,1.75]);const l1=st.label('one run',[X(0)-.12,.35,Z(N-1)]);const cache=new Map();let L,n=0;
  return{
    controls:[{id:'lr',label:'Learning rate',min:0,max:LR.length-1,step:1,value:3,fmt:v=>String(LR[v])},{id:'batch',label:'Runs per update',min:2,max:40,step:1,value:5},{id:'base',type:'toggle',label:'Use a baseline',value:false},{id:'task',type:'choice',label:'Robot',value:'A',options:[['A','Stiff arm'],['B','Soft arm']]}],
    steps:[
      {text:'An arm learns to move a peg over a hole with policy gradient. It tunes two numbers. Each red line is one full training run, all 20 with the same code and settings. Only the random seed differs. A yellow ball at the end: solved. Grey: not. Six out of twenty fail.',set:{lr:3,batch:5,base:false,task:'A'}},
      {text:'Look at the chart. The average of seeds 1 to 5 looks bad, and seeds 6 to 10 look perfect. If one group were called "ours" and the other "baseline", you would see a clear winner. It is the same method.',set:{lr:3,batch:5,base:false,task:'A'}},
      {text:'Now help it: more runs per update and a baseline, which lowers the noise in the gradient. All 20 seeds work. That stability cost four times the data per update.',set:{lr:3,batch:20,base:true,task:'A'}},
      {text:'Make the learning rate 10 times larger. Some runs learn fast, others fall apart. Now make it 10 times smaller than before: nothing breaks, and nothing is done in time. Only a narrow band works.',set:{lr:5,batch:20,base:true,task:'A'}},
      {text:'Another robot: a soft arm that moves only a third as far for the same command. The settings that solved the stiff arm 20 out of 20 times now solve it 0 times. This is why tuning belongs in the cost of RL.',set:{lr:3,batch:20,base:true,task:'B'}},
      {text:'Your turn. Find settings that solve the soft arm with all 20 seeds, with as few runs per update as you can. How many experiments did you need?',set:{lr:3,batch:5,base:true,task:'B'}}],
    update(p){const k=[p.lr,p.batch,p.base,p.task].join();if(!cache.has(k))cache.set(k,seeds({lr:LR[p.lr],batch:+p.batch,base:p.base,task:p.task},rng,N));L=cache.get(k);n=0;lines.wipe();L.forEach((l,i)=>{const ok=l.at(-1)<OK;n+=ok;st.line(l.filter((_,t)=>t%2===0).map((v,t)=>[X(t*2),HH(v),Z(i)]),{color:C.red,width:3,parent:lines});ends[i].material.color.setHex(ok?C.yellow:C.grey);ends[i].position.y=HH(l.at(-1))+.04})},
    live(p){const g=[0,5].map(a=>avg(L,a,a+5).at(-1).toFixed(1)+' cm'),s=L.map(l=>l.at(-1)).sort((a,b)=>a-b);return{big:[[`${n} of ${N}`,'seeds solve it (within 0.5 cm)',n<18],[g[0],'average error, seeds 1 to 5'],[g[1],'average error, seeds 6 to 10'],[((s[9]+s[10])/2).toFixed(2)+' cm','median error of all 20']],
      tex:String.raw`\theta\leftarrow\theta+${LR[p.lr]}\cdot\frac{1}{${p.batch}}\sum_{i=1}^{${p.batch}}\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,\big(\text{reward to go}${p.base?'-b_t':''}\big)`}},
    plot(svg){const m=Math.max(4,...[0,5].map(a=>Math.max(...avg(L,a,a+5))));chart(svg,{x:[0,ITERS],y:[0,Math.ceil(m)],xl:'updates',yl:'average error in cm',series:[{pts:avg(L,0,5).map((v,t)=>[t,v]),color:'var(--red)',label:'seeds 1 to 5'},{pts:avg(L,5,10).map((v,t)=>[t,v]),color:'currentColor',label:'seeds 6 to 10'}]})},
    plotLabel:'Average error during training for two groups of five seeds'}}
seedsDemo.view={eye:[-.9,3.8,5.2],look:[.1,-.02,.2]};
