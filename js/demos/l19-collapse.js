// Lecture 19 clip 4: policy gradient collapses on a decent grasp before it has tried the better one. An entropy bonus keeps it looking.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {P,N,STEPS,BEST,probs,H,succ,train,run} from './l19-collapse.sim.js';
const deg=i=>-80+20*i,Z=-.4,rad=i=>deg(i)*Math.PI/180,RUNS=40,Y=.17,ease=t=>t<0?0:t>1?1:t*t*(3-2*t);
export default function collapse(st,ui){
  st.table(4.6,3.1);const arm=new Arm(st),part=st.group(),add=(g,c,p)=>{const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:c,roughness:.5}));m.position.set(...p);m.castShadow=true;part.add(m)};
  add(new THREE.BoxGeometry(.34,.2,.17),0x4f6472,[0,.1,0]);add(new THREE.CylinderGeometry(.07,.07,.16,24),0x4f6472,[.13,.12,.12]);
  const box=(c,w)=>P.map(()=>{const m=st.mesh(new THREE.BoxGeometry(w,1,w),c);return m}),R=box(C.red,.2),T=box(C.yellow,.1),put=(m,i,r,h)=>{m.scale.y=Math.max(.004,h);m.position.set(Math.sin(rad(i))*r,m.scale.y/2,Z+Math.cos(rad(i))*r)};T.forEach((m,i)=>put(m,i,1.52,P[i]*.62));
  const lab=(t,i,r,y)=>st.label(t,[Math.sin(rad(i))*r,y,Z+Math.cos(rad(i))*r]);lab('decent: 70%',1,1.72,.62);lab('best: 95%',BEST,1.72,.78);st.label('yellow: true success',[1.35,.02,Z+1.75]);st.label('red: how often tried',[-1.35,.02,Z+1.75]);const res=st.label('',[0,.9,Z]);
  let log=[],sig='',cs='',cnt=null,left=0,seed=1,u=rng(5),t=9,a=1,ok=false,yaw=0,from=0,cur=Array(N).fill(1/N),n1=()=>{};const cache=new Map();
  const pick=()=>{const p=cur;let v=u(),j=0;const s=p.reduce((x,y)=>x+y);v*=s;while(j<N-1&&(v-=p[j])>0)j++;a=j;ok=u()<P[j];from=yaw;t=0;res.on=false};
  return{
    controls:[{id:'al',label:'Entropy bonus α',min:0,max:.5,step:.01,value:0,fmt:v=>(+v).toFixed(2)},{id:'lr',label:'Learning rate',min:.2,max:4,step:.1,value:1,fmt:v=>(+v).toFixed(1)},{id:'k',label:'Training step',min:0,max:STEPS,step:5,value:0},{id:'fade',type:'toggle',label:'Fade α to 0 during training',value:false},{id:'go',type:'button',label:'Same settings, new luck',run:()=>{seed++;sig='';ui.set({})}}],
    steps:[
      {text:'Nine ways to turn the gripper. Red: how often the policy tries each. Yellow: how often each works, which the policy does not know. It was trained on another part, so it leans to a decent grasp and rarely tries the best one, on the right.',set:{al:0,lr:1,k:0,fade:false}},
      {text:'Train with plain policy gradient. After 400 steps it is sure of itself, and wrong. Each success of the decent grasp made it more likely, so the best grasp was almost never tried. Drag <b>training step</b> to see it shrink.',set:{al:0,lr:1,k:400,fade:false}},
      {text:'Same start, same learning rate, with an entropy bonus of 0.1. Rare grasps now carry a bonus of $-\\alpha\\log\\pi(a)$, so they are never dropped. The best one gets found. Compare the 40 repeats.',set:{al:.1,lr:1,k:400,fade:false}},
      {text:'Too much of it. At 0.5 it always tries everything. The red bars even out, and the success rate drops far below the best grasp. The bonus is part of the goal now, so it pays to stay random.',set:{al:.5,lr:1,k:400,fade:false}},
      {text:'Your turn. Turn on <b>fade</b>: explore first, commit later. Find a setting where all 40 repeats end on the best grasp and the average success rate is at least 94%.',set:{al:.02,lr:1,k:400,fade:true}}],
    update(p){const s=[p.al,p.lr,p.fade,seed].join();if(s!==sig){sig=s;log=train(+p.al,+p.lr,rng(seed*31+5),true,p.fade)}const c=[p.al,p.lr,p.fade].join();if(c!==cs){cs=c;cnt=cache.get(c);if(!cnt){cnt={best:0,s:0,n:0,al:+p.al,lr:+p.lr,fade:p.fade};cache.set(c,cnt)}}if(t>=9)pick()},
    frame(dt,_,p){if(cnt&&cnt.n<RUNS){for(let i=0;i<4&&cnt.n<RUNS;i++){const r=run(cnt.n,cnt.al,cnt.lr,rng,cnt.fade);cnt.best+=r.best;cnt.s+=r.s;cnt.n++}ui.refresh()}
      const k=Math.min(1,dt*9);cur=cur.map((c,i)=>c+(log[+p.k][i]-c)*k);R.forEach((m,i)=>put(m,i,1.18,cur[i]*1.15));
      t+=dt*.9;const g=rad(a),hi=.95,w=ease((t-.1)/.7);yaw=from+(g-from)*w;let y=hi,gr=.036,lift=0;if(t<.9)y=hi;else if(t<1.7)y=hi+(Y-hi)*ease((t-.9)/.8);else if(t<2){y=Y;gr=.036-.0205*ease((t-1.7)/.25)}else if(t<2.8){y=Y+.42*ease((t-2)/.7);gr=.0155;lift=ok?y-Y:0;res.on=t>2.4}else if(t<3.5){y=Y+.42*(1-ease((t-2.8)/.6));gr=.0155;lift=ok?y-Y:0}else if(t<3.8){y=Y;gr=.0155+.0205*ease((t-3.5)/.25)}else if(t<4.6)y=Y+(hi-Y)*ease((t-3.8)/.8);else{t=0;pick()}
      if(t>=2&&t<3.5&&!ok)gr=.0155-.013*ease((t-2)/.2);res.text(ok?'lifted':'slipped');arm.tip(0,y,Z,{yaw,grip:gr});part.position.set(0,lift,Z);part.rotation.y=0},
    live(p){const q=log[+p.k],al=p.fade?+p.al*(1-p.k/STEPS):+p.al,F=v=>v.toFixed(2),r=j=>{const b=-al*Math.log(Math.max(q[j],1e-9));return `1+${F(Math.abs(b))}=${F(1+b)}`},done=cnt&&cnt.n===RUNS;
      return{big:[[Math.round(succ(q)*100)+'%','success rate at this step'],[F(H(q)),'entropy (even choice: 2.20)'],[done?cnt.best+' of '+RUNS:'...','repeats that end on the best grasp',done&&cnt.best<30],[done?Math.round(cnt.s/RUNS*100)+'%':'...','average final success of the repeats']],
        tex:String.raw`r-\alpha\log\pi(a):\qquad\text{decent: }${r(1)}\qquad\allowbreak{\text{best: }${r(BEST)}}`}},
    plot(svg,p){const X=log.map((_,i)=>i).filter(i=>i%5===0);chart(svg,{x:[0,STEPS],y:[0,1],xl:'training step',yl:'success rate, and chance to pick the best grasp',mark:+p.k,series:[{pts:X.map(i=>[i,succ(log[i])]),color:'currentColor',label:'success rate'},{pts:X.map(i=>[i,log[i][BEST]]),color:'var(--red)',label:'picks best'}]})},
    plotLabel:'Success rate and the chance to pick the best grasp during training'}}
collapse.view={eye:[.6,3.5,4.6],look:[0,.55,-.1]};
