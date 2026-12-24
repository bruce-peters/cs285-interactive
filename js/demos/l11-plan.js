// Lecture 11, clip 4. The same plan is run through every model of the ensemble, and the average reward decides.
import {THREE,C,Arm,chart,rng} from '../stage.js';
import {CM,START,GOAL,BELT,MUGS,T,truth,team,first,plan,roll,learn} from './l11-plan.sim.js';
const Y=.14,KS=[1,2,3,5,8,12],SEEDS=30;
export default function ensplan(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.0165;MUGS.forEach(m=>st.mug(...m));const mat=st.mesh(new THREE.PlaneGeometry(BELT[1]-BELT[0],2.8),0x8d9998,[(BELT[0]+BELT[1])/2,.003,0],{roughness:.95});mat.rotation.x=-Math.PI/2;mat.castShadow=false;
  const block=st.mesh(new THREE.BoxGeometry(.2,.24,.2),0x5a7f95,[0,.12,0]),ring=st.mesh(new THREE.TorusGeometry(.16,.02,12,40),C.yellow,[GOAL[0],.02,GOAL[1]]);ring.rotation.x=Math.PI/2;st.label('goal',[GOAL[0]+.02,.03,GOAL[1]+.4]);st.label('patch with unknown drag',[-.3,.02,1.32]);
  const fan=st.group(),real=st.group(),seen=st.group();let cur=null,runs=0,seed=1,D=[],M=[],pl=null,X=null,share=0,stats={},job=null,scost=null;
  const flat=(P,y)=>P.map(p=>[p[0],y,p[1]]);
  function make(){D=first(20,rng(4));for(let i=0;i<runs;i++){const m=team(D,cur.k,rng,seed),q=plan(m,rng,cur.cost);D=learn(D,q.A,rng(seed*7+i))}M=team(D,cur.k,rng,seed);pl=plan(M,rng,cur.cost);X=roll(truthModel.at,pl.A);const R=M.map(f=>roll(f.at,pl.A));share=R.filter(r=>r.hit).length/M.length;
    fan.wipe();real.wipe();seen.wipe();R.forEach(r=>st.line(flat(r.P,.03),{color:C.red,width:2,opacity:.7,parent:fan}));st.line(flat(X.P,.045),{color:C.ink,width:4.5,parent:real});D.forEach(([x],i)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(.012,.004,.09),new THREE.MeshStandardMaterial({color:i<20?C.ink:C.yellow}));m.position.set(x,.012,i<20?1.12:1.02);seen.add(m)});
    arm.play(stopAtMug(X).map(p=>[p[0],Y,p[1]]),{pause:1.2})}
  const truthModel={at:truth};
  // the arm stops where the block would touch a mug
  function stopAtMug(x){if(!x.hit)return x.P;const o=[x.P[0]];for(let i=1;i<x.P.length;i++){const a=x.P[i-1],b=x.P[i];for(let k=1;k<=20;k++){const p=[a[0]+(b[0]-a[0])*k/20,a[1]+(b[1]-a[1])*k/20];if(MUGS.some(m=>Math.hypot(p[0]-m[0],p[1]-m[1])<.34))return o;if(k%5===0)o.push(p)}}return o}
  return{
    controls:[{id:'k',label:'Models in the ensemble',min:1,max:12,step:1,value:1},{id:'cost',label:'Price of touching a mug',min:1,max:12,step:1,value:8,fmt:v=>v+''},
      {id:'add',type:'button',go:1,label:'Add this run and refit',disabled:()=>runs>=4,run:()=>{runs=Math.min(4,runs+1);make()}},{id:'other',type:'button',label:'Other random starts',run:()=>{seed=seed%30+1;runs=0;make()}}],
    steps:[
      {text:'Bring the block to the ring. On the grey patch something drags it sideways, and nobody knows how much. The arm only has data from the left end (black ticks). One learned model fills the hole with its own guess and plans a path through the gap (red). Black is the real run: it hits a mug.',set:{k:1,cost:8},run:()=>{seed=3;runs=0}},
      {text:'Now eight models. All fit the data on the left and each guesses differently on the patch. The same twelve moves are played through all eight, which gives eight red paths. The plan is scored by the <b>average</b> reward over the eight.',set:{k:8,cost:8},run:()=>{seed=3;runs=0}},
      {text:'With this score the gap is a bad idea, because some red paths hit a mug there and each hit costs 8. The planner goes around the mugs, where every model agrees that nothing bad can happen. No rule told it to be careful. Try <b>Other random starts</b>.',set:{k:8,cost:8},run:()=>{seed=3;runs=0}},
      {text:'The detour crossed the patch, so the arm has now measured the drag there. Press <b>Add this run and refit</b>. The red paths come together, the gap looks safe, and the planner takes the short way.',set:{k:8,cost:8},run:()=>{seed=3;runs=0}},
      {text:'A lower price for a hit makes the planner accept the risk. At price 1 it goes through the gap, although three of the eight models say that this path hits. The average is only as careful as the reward you write down.',set:{k:8,cost:1},run:()=>{seed=3;runs=0}},
      {text:'Your turn. The chart counts how often the very first run hits a mug over 30 random starts. How many models do you need before fewer than one run in four hits? Check with <b>Other random starts</b>.',set:{k:3,cost:8},run:()=>{seed=3;runs=0}}],
    update(p,ch){const c=cur&&cur.cost;cur=p;if(ch&&!('k'in ch&&'cost'in ch))runs=0;if(scost!==p.cost){scost=p.cost;if(!stats[p.cost])job={cost:p.cost,i:0,s:1,h:0,pts:[]};else job=null}make()},
    frame(dt){arm.drive(dt);block.position.set(arm.pos.x,arm.pos.y-Y+.12,arm.pos.z);
      if(job){const j=job,t=performance.now();while(performance.now()-t<9&&j.i<KS.length){const m=team(first(20,rng(4)),KS[j.i],rng,j.s),q=plan(m,rng,j.cost);j.h+=roll(truth,q.A).hit;if(++j.s>SEEDS){j.pts.push([KS[j.i],100*j.h/SEEDS]);j.i++;j.s=1;j.h=0}}if(j.i>=KS.length){stats[j.cost]=j.pts;job=null;ui.refresh()}}},
    live(p){return{big:[[X.hit?'hit a mug':'clear','the real run',X.hit],[`${Math.round(share*p.k)} of ${p.k}`,`model${p.k===1?' says':'s say'} that this plan hits`,share>.2],[X.hit?'–':(X.miss*CM).toFixed(1)+' cm','from the goal at the end'],[`${D.length-20}`,'drag readings from added runs']],
      tex:String.raw`J=\frac1N\sum_{i=1}^{N}\sum_{t=1}^{${T}}r(s_{t,i},a_t)=${pl.v.toFixed(2)},\qquad s_{t+1,i}=f_i(s_{t,i},a_t),\quad N=${p.k}`}},
    plotLabel:'How often the first run hits a mug, against the number of models',
    plot(svg,p){const s=stats[p.cost];chart(svg,{x:[1,12],y:[0,100],xl:'models in the ensemble',yl:'first runs that hit a mug (%), 30 random starts',mark:p.k,series:s?[{pts:s,color:'var(--red)',label:'hits',dots:1}]:[]})}}}
ensplan.view={eye:[0,5.4,4.9],look:[0,.15,-.35]};
