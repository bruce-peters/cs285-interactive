// Lecture 23 clip 2: who puts the box back? A second task can do it.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {NX,NZ,START,GOAL,DIR,STEP,TOTAL,make,push,history} from './l23-resetfree.sim.js';
const D=.36,HB=.13,OF=.215,YL=.12,YU=.55,mix=(a,b,t)=>a+(b-a)*t;
export default function resetfree(st){
  st.table(4.5,3.1);const G=tiles(st,{nx:NX,nz:NZ,size:D,gap:.02}),at=(i,j)=>G.at(i,j),arm=new Arm(st);arm.grip=.001;const box=st.mesh(new THREE.BoxGeometry(HB*2,HB*2,HB*2),0x4f6472,[0,HB,0]);
  const ring=(c,p)=>{const m=st.mesh(new THREE.TorusGeometry(.17,.025,10,32),c,[p[0],.05,p[1]]);m.rotation.x=-Math.PI/2;return m};ring(C.yellow,at(...GOAL));const back=ring(0xffffff,at(...START));st.label('goal',[at(...GOAL)[0]+.42,.02,at(...GOAL)[1]]);const ls=st.label('start',[at(...START)[0]-.42,.02,at(...START)[1]]),lh=st.label('a person puts it back',[0,1,0]);lh.on=false;
  const cache={};let H,h,w,u=rng(3),ph=null,box0,sig='';const get=k=>cache[k]??=history(k,rng);
  // one push as a list of [duration, tip from, tip to, box from, box to]
  const plan=()=>{const s=[...w.s],r=push(w,u,.05,0),[bx,bz]=at(...s),d=DIR[r.a],p=[bx-d[0]*OF,bz-d[1]*OF],c=arm.pos,near=Math.hypot(c.x-p[0],c.z-p[1])<.03&&c.y<YL+.05,q=[];let A=[c.x,c.y,c.z];const go=(B,b0,b1,v=1.9)=>{q.push({A,B,b0,b1,T:Math.max(.04,Math.hypot(B[0]-A[0],B[1]-A[1],B[2]-A[2])/v),t:0});A=B};
    const b=[bx,HB,bz],[tx,tz]=at(...r.to);if(!near){if(A[1]<YU)go([A[0],YU,A[2]],b,b);go([p[0],YU,p[1]],b,b);go([p[0],YL,p[1]],b,b)}const e=[tx,HB,tz],moved=tx!==bx||tz!==bz;go([p[0]+(moved?d[0]*D:0),YL,p[1]+(moved?d[1]*D:0)],b,e,1.1);
    if(r.human){go([A[0],YU+.3,A[2]],e,e);const[nx,nz]=at(...w.s);q.push({A,B:A,b0:e,b1:[nx,HB,nz],T:1.3,t:0,hand:true})}return q};
  return{
    controls:[{id:'k',type:'choice',label:'Who resets',value:'human',options:[['human','A person, after every try'],['one','Nobody, one task'],['two','Nobody, two tasks']]},{id:'n',label:'Pushes so far',min:0,max:TOTAL,step:STEP,value:TOTAL,fmt:v=>(+v).toLocaleString('en-US')}],
    steps:[
      {text:'The arm learns to push a box to the yellow ring. It can only push, so it needs room behind the box. In a corner the box is stuck. In textbook RL each try starts fresh, and here a person does that. It works, and after 8,000 pushes that person has walked over 562 times.',set:{k:'human',n:8000}},
      {text:'Send the person home. Now the box stays where it ends up. The yellow tiles show where the box has been: mostly around the goal. From the usual start this run still fails. Of 40 repeats with other seeds, 5 worked.',set:{k:'one',n:8000}},
      {text:'Give it a second task: push the box back to the white ring. Each task sets up the other. The person only comes when the box is stuck: 59 times. The main task works, and from other places too. The same holds for all 40 repeats.',set:{k:'two',n:8000}},
      {text:'Go back in time to 2,000 pushes. Two tasks are not free: the learner has two things to learn from the same pushes, and at this point it still fails. It needed about 4,000.',set:{k:'two',n:2000}},
      {text:'Your turn. You get 4,000 pushes. A person costs 1 minute per visit, and the arm does 10 pushes per minute. Which setup is the cheapest that works, in minutes of a person’s time?',set:{k:'human',n:4000}}],
    update(p){H=get(p.k);h=H[Math.round(p.n/STEP)];const s=[p.k,p.n].join();if(s===sig)return;sig=s;const m=Math.max(1,...h.seen);G.all.forEach((t,i)=>t.set({color:ramp(Math.sqrt(h.seen[i]/m)*.95),h:.04}));back.visible=ls.on=p.k!=='one';
      w=make(p.k);w.Q=h.Q.map(q=>q.slice());u=rng(3);w.s=[...START];if(ph){box0=[...box.position.toArray()];const[nx,nz]=at(...w.s);const c=arm.pos;ph=[{A:[c.x,c.y,c.z],B:[c.x,YU+.3,c.z],b0:box0,b1:box0,T:.3,t:0},{A:[c.x,YU+.3,c.z],B:[c.x,YU+.3,c.z],b0:box0,b1:[nx,HB,nz],T:.6,t:0,lift:true}]}else{const[nx,nz]=at(...w.s);box.position.set(nx,HB,nz);arm.tip(nx-.3,YU,nz);ph=[]}},
    frame(dt){let left=dt;while(left>0){if(!ph.length)ph=plan();const q=ph[0],s=Math.min(left,q.T-q.t);q.t+=s;left-=s;const f=q.t/q.T,e=q.hand||q.lift?f*f*(3-2*f):f;arm.tip(mix(q.A[0],q.B[0],f),mix(q.A[1],q.B[1],f),mix(q.A[2],q.B[2],f));
        box.position.set(mix(q.b0[0],q.b1[0],e),mix(q.b0[1],q.b1[1],e)+(q.hand||q.lift?.45*Math.sin(Math.PI*e):0),mix(q.b0[2],q.b1[2],e));lh.on=!!q.hand;if(q.hand)lh.pos.set(box.position.x,box.position.y+.3,box.position.z);if(q.t>=q.T-1e-9)ph.shift();else break}},
    live(p){const q=v=>Math.round(v*100)+'%';return{big:[[h.help.toLocaleString('en-US'),'times a person had to come',h.help>100],[q(h.usual),'success from the usual start',h.usual<.5],[q(h.wide),'success from anywhere inside',h.wide<.5],[h.n?(h.n/Math.max(1,h.help)).toFixed(0):'0','pushes per visit of a person']],
      tex:String.raw`Q(s,a)\leftarrow Q(s,a)+0.3\,\big[r+0.95\max_{a'}Q(s',a')-Q(s,a)\big]\quad s_1=${p.k==='human'?String.raw`\text{start}`:String.raw`\text{last }s'`}`}},
    plot(svg,p){chart(svg,{x:[0,TOTAL],y:[0,1],xl:'pushes',yl:'success from the usual start',mark:+p.n,series:[{pts:H.map(x=>[x.n,x.usual]),color:'var(--red)',label:'usual start'}]})},plotLabel:'Success rate over training'}}
resetfree.view={eye:[1.1,4.7,4.9],look:[0,.62,-.45]};
