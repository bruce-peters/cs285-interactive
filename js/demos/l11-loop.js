// Lecture 11, clip 1. A learned model, a plan through it, and the real run. Versions 0.5, 1.0 and 1.5 of model-based RL.
import {THREE,C,Arm,chart,rng} from '../stage.js';
import {CM,START,GOAL,BELT,collect,fit,run,err} from './l11-loop.sim.js';
const Y=.15,MAXR=6;
export default function loop(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.0165;const belt=st.mesh(new THREE.PlaneGeometry(BELT[1]-BELT[0],2.88),0x99a3a2,[(BELT[0]+BELT[1])/2,.003,0],{roughness:.9});belt.rotation.x=-Math.PI/2;belt.castShadow=false;
  const marks=[...Array(9)].map((_,i)=>{const g=st.group();for(const s of[-1,1]){const m=new THREE.Mesh(new THREE.BoxGeometry(.3,.004,.05),new THREE.MeshStandardMaterial({color:0xe3e8e6,roughness:.9}));m.position.x=s*.12;m.rotation.y=s*.6;g.add(m)}g.position.set(.4,.006,-1.4+i*.32);return g});
  const block=st.mesh(new THREE.BoxGeometry(.2,.24,.2),0x5a7f95,[0,.12,0]),ring=st.mesh(new THREE.TorusGeometry(.16,.02,12,40),C.yellow,[GOAL[0],.02,GOAL[1]]);ring.rotation.x=Math.PI/2;
  st.label('goal',[GOAL[0]+.05,.03,GOAL[1]+.4]);const bl=st.label('running belt',[.4,.02,1.3]),dl=st.label('',[-1.1,.02,1.3]);
  const dots=st.group(),fresh=st.group(),plan=st.group(),real=st.group();
  let cur=null,key='',cache=new Map(),round=0,now=null,belts=0;
  // all rounds for one setting: the model, the noiseless run it leads to, and the data that the run adds
  const rounds=(v,mode,wide)=>{const k=[v,mode,wide].join();if(!cache.has(k)){let D=collect(wide?400:80,wide?1.85:-.45,v/CM,rng(3));const R=[];for(let i=0;i<=MAXR;i++){const f=fit(D),r=run(f,v/CM,{mpc:mode==='mpc'});R.push({...r,D,inside:err(f,D),along:err(f,r.D)});D=D.concat(run(f,v/CM,{mpc:mode==='mpc',u:rng(i+9)}).D)}cache.set(k,R)}return cache.get(k)};
  const flat=(P,y)=>P.map(s=>[s[0],y,s[1]]);
  function draw(){const R=rounds(cur.v,cur.mode,cur.wide);now=R[round];dots.wipe();fresh.wipe();plan.wipe();real.wipe();
    const n0=cur.wide?400:80;dots.add(new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position',new THREE.Float32BufferAttribute(now.D.slice(0,n0).flatMap(([s,,q])=>[s[0],.012,s[1],q[0],.012,q[1]]),3)),new THREE.LineBasicMaterial({color:C.ink,transparent:true,opacity:.6})));
    now.D.slice(n0).forEach(([s,,q])=>st.line([[s[0],.016,s[1]],[q[0],.016,q[1]]],{color:C.yellow,width:3,parent:fresh}));
    if(cur.mode==='mpc')now.plans.slice(1,-1).forEach(P=>st.line(flat(P,.03),{color:C.red,width:1.3,opacity:.5,parent:plan}));
    st.line(flat(now.plans[0],.035),{color:C.red,width:4,parent:plan});st.line(flat(now.X,.045),{color:C.ink,width:4,parent:real});
    dl.text(cur.wide?'400 random moves':'80 random moves');bl.text(cur.v?'running belt':'stopped belt');
    arm.play(now.X.map(s=>[s[0],Y,s[1]]),{pause:1.1})}
  return{
    controls:[{id:'mode',type:'choice',label:'How the model is used',value:'open',options:[['open','Plan once'],['mpc','Replan every move']]},
      {id:'v',label:'Belt drag per move',min:0,max:3,step:.2,value:2.2,fmt:v=>v.toFixed(1)+' cm'},
      {id:'wide',type:'toggle',label:'400 random moves, whole table',value:false},
      {id:'add',type:'button',go:1,label:'Add this run to the data and refit',disabled:()=>round>=MAXR,run:()=>{round=Math.min(MAXR,round+1);draw()}}],
    steps:[
      {text:'The arm must slide a block to the yellow ring in 14 moves. It is held softly, so the running belt drags it toward you. The arm was not told about the belt. It made 80 random moves on the left (black dashes) and fitted a model $f(s,a)$ to them.',set:{mode:'open',v:2.2,wide:false},run:()=>round=0},
      {text:'The plan is found inside the model. Red is where the model says the block goes. Black is where it really goes. The model is good on its own data and wrong on the belt, because no random move ever went there. The planner has left the data behind.',set:{mode:'open',v:2.2,wide:false},run:()=>round=0},
      {text:'Fix the data. Press <b>Add this run to the data and refit</b>. The moves on the belt (yellow) join the 80 random ones, the model is fitted again, and the plan bends to fight the belt. Press it three times and watch the miss. This is version 1.0.',set:{mode:'open',v:2.2,wide:false},run:()=>round=0},
      {text:'Fix the plan. The model is again the first, bad one, and the arm now plans again before every move. Thin red lines are the plans it dropped. Each plan is wrong in the same way, yet the block ends close to the ring, because every new plan starts from where the block really is.',set:{mode:'mpc',v:2.2,wide:false},run:()=>round=0},
      {text:'Or start with better data: 400 random moves spread over the whole table. The first plan now misses by 2.4 cm, where 80 moves on the left gave 8.4 cm. It took five times the data, and most of it lies in places the plan never visits. In a state with many numbers, random moves cannot cover everything.',set:{mode:'open',v:2.2,wide:true},run:()=>round=0},
      {text:'Your turn. The belt now drags 3 cm per move and the arm plans once. How many runs must you add before the miss is below 1 cm? Then find a setting that gets there with no added run.',set:{mode:'open',v:3,wide:false},run:()=>round=0}],
    update(p,ch){if(cur&&ch&&('v'in ch||'wide'in ch||'mode'in ch)&&!('v'in ch&&'mode'in ch))round=0;cur=p;draw()},
    frame(dt){arm.drive(dt);block.position.set(arm.pos.x,arm.pos.y-Y+.12,arm.pos.z);belts=(belts+dt*cur.v*.09)%.32;marks.forEach((m,i)=>m.position.z=-1.4+i*.32+belts)},
    live(p){const n=now.D.length,f=v=>v.toFixed(2);return{big:[[now.miss.toFixed(1)+' cm','from the goal at the end',now.miss>1],[f(now.inside)+' cm','model error per move, on its own data'],[f(now.along)+' cm','model error per move, on this run',now.along>3*now.inside],[`${round}`,'runs added']],
      tex:String.raw`\min_f\sum_{i=1}^{${n}}\|f(s_i,a_i)-s_i'\|^2\qquad\text{error on }p_{\pi_0}\text{: }${f(now.inside)}\text{ cm},\quad\text{on }p_{\pi_f}\text{: }${f(now.along)}\text{ cm}`}},
    plotLabel:'Miss at the goal after each added run, planning once and replanning',
    plot(svg,p){const a=rounds(p.v,'open',p.wide),b=rounds(p.v,'mpc',p.wide);chart(svg,{x:[0,MAXR],y:[0,Math.max(2,Math.ceil(Math.max(...a.map(r=>r.miss))))],xl:'runs added to the data',yl:'miss (cm)',mark:round,series:[{pts:a.map((r,i)=>[i,r.miss]),color:'var(--red)',label:'plan once',dots:1},{pts:b.map((r,i)=>[i,r.miss]),color:'currentColor',label:'replan',dots:1}]})}}}
loop.view={eye:[0,5,4.3],look:[0,.1,-.2]};
