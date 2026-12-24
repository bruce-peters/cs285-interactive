// Lecture 4, clip 2: the three boxes. A puck should stop on the ring. Policy gradient against RL by backprop.
import {THREE,C,rng,chart} from '../stage.js';import {ball} from '../kit.js';import * as S from './l4-loop.sim.js';
const P0=[-2.05,.2],BOX=['1. Generate samples','2. Fit / estimate','3. Improve'],XB=[-1.45,0,1.45],ZB=1.62,cm=18.5;
export const clock=s=>s<1?s.toFixed(2)+' s':s<90?s.toFixed(0)+' s':s<600?(s/60).toFixed(1)+' min':s<5400?(s/60).toFixed(0)+' min':(s/3600).toFixed(1)+' h';
export default function loop(st,ui){
  const mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.7}),fl=st.mesh(new THREE.BoxGeometry(4.7,.06,3.7),C.table,[0,-.03,.35]);fl.castShadow=false;
  const ring=st.mesh(new THREE.TorusGeometry(.16,.035,12,40),C.yellow,[S.G[0],.03,S.G[1]]);ring.rotation.x=-Math.PI/2;st.label('goal',[S.G[0]+.42,.02,S.G[1]]);st.label('puck starts here',[P0[0]+.3,.02,P0[1]-.32]);const lm=st.label('aim, on average',[0,0,0]);
  const pads=XB.map((x,i)=>{const m=st.mesh(new THREE.BoxGeometry(1.3,.05,.52),0xffffff,[x,.02,ZB]);m.castShadow=false;st.label(BOX[i],[x,.02,ZB+.42]);return m}),tb=XB.map(x=>{const m=st.mesh(new THREE.BoxGeometry(.34,1,.3),0x55595a,[x,.1,ZB]);return m}),lt=XB.map(()=>st.label('',[0,0,0]));
  const old=st.group(),now=st.group(),fitg=st.group(),me=ball(st,[0,.07,0],{color:C.red,r:.085});let key='',fresh=0,A,box=0,rnd=0,time=[0,0,0],last=[0,0,0],u,t0=9,from=[0,0],to=[0,0],seed=1,how='pg',todo=0,logs={};
  const mean=a=>[S.M[0][0]*a[0]+S.M[0][1]*a[1]+S.B[0],S.M[1][0]*a[0]+S.M[1][1]*a[1]+S.B[1]],G=new THREE.CylinderGeometry(.05,.05,.04,18);
  const reset=()=>{A=S.start();u=rng(seed);box=0;rnd=0;time=[0,0,0];last=[0,0,0];from=to=mean(A.aim);old.wipe();now.wipe();fitg.wipe();todo=0;logs[how]=[[0,S.miss(A.aim)*cm]]};
  const cost=p=>{const c=S.COST[p.how];return[+p.n*c[0]/10**+p.sp,c[1],c[2]]};
  const dots=(g,D,c)=>D.forEach(d=>{const m=new THREE.Mesh(G,mat(c));m.position.set(d.s[0],.02,d.s[1]);m.userData.s=d.s;m.castShadow=true;g.add(m)});
  const next=p=>{const k=cost(p);if(box===0){old.wipe();dots(old,A.all.slice(-160),0xaeb3b0);now.wipe();fitg.wipe();S.generate(A,+p.n,u);dots(now,A.D,C.ink);t0=0}
    if(box===1){S.estimate(A,p.how);fitg.wipe();if(A.W)for(const d of A.D){const m=new THREE.Mesh(new THREE.TorusGeometry(.075,.012,8,24),mat(C.red));m.rotation.x=-Math.PI/2;m.position.set(d.a[0]*A.W[0][0]+d.a[1]*A.W[1][0]+A.W[2][0],.045,d.a[0]*A.W[0][1]+d.a[1]*A.W[1][1]+A.W[2][1]);fitg.add(m)}}
    if(box===2){from=mean(A.aim);S.improve(A,p.how);to=mean(A.aim);t0=0;rnd++}
    if(box===0)last=[0,0,0];time[box]+=k[box];last[box]=k[box];const did=box;box=(box+1)%3;if(did===2)(logs[p.how]??=[]).push([time[0]+time[1]+time[2],S.miss(A.aim)*cm]);return did};let shown=-1;
  return{
    controls:[{id:'how',type:'choice',label:'Algorithm',value:'pg',options:[['pg','Policy gradient'],['model','RL by backprop (learned model)']]},{id:'n',label:'Tries per round, N',min:5,max:50,step:5,value:20},{id:'sp',label:'Speed of box 1',min:0,max:4,step:1,value:0,fmt:v=>v==0?'1x (real arm)':(10**v).toLocaleString('en')+'x'},{id:'go',type:'button',label:'Next box',go:1,run:()=>{todo=0;shown=next(ui.p)}},{id:'ten',type:'button',label:'Run 5 rounds',run:()=>{todo=15}}],
    steps:[
      {text:'Every RL algorithm loops over three boxes. Here a robot slides a puck, and it should stop on the yellow ring. Press <b>Next box</b> three times. Black pucks are the tries of this round. The red ball is where the policy aims.',set:{how:'pg',n:20,sp:0},run:()=>{seed=1;fresh=1}},
      {text:'Policy gradient. Box 2 only averages the rewards, so it is instant. Box 3 takes one small step. So it needs many rounds: here are 5, press <b>Run 5 rounds</b> until the ball is on the ring. Note the clock.',set:{how:'pg',n:20,sp:0},run:()=>{seed=1;fresh=15}},
      {text:'RL by backprop. Box 2 fits a model of where the puck stops (red rings). Box 3 follows the gradient through that model as far as it likes. One or two rounds do it. The dark bars show where the time goes.',set:{how:'model',n:20,sp:0},run:()=>{seed=1;fresh=3}},
      {text:'Now box 1 is a simulator at 10,000 times real speed. Tries cost nothing, and fitting the model takes nearly all the time. The best algorithm depends on which box is slow for you.',set:{how:'model',n:20,sp:4},run:()=>{seed=1;fresh=3}},
      {text:'Your turn. Get the miss under 3 cm in the least time on the real arm (1x). Then do it at 10,000x. Which algorithm wins each time? The chart keeps both.',set:{how:'pg',n:10,sp:0},run:()=>{seed=2;logs={};fresh=0;key=''}}],
    update(p){const k=p.how+'|'+p.sp;if(k!==key||fresh){if(k.slice(-1)!==key.slice(-1))logs={};key=k;how=p.how;reset();shown=-1;todo=fresh;fresh=0}},
    frame(dt,t,p){t0+=dt;if(todo>0&&t0>(todo>3?.12:.75)){todo--;shown=next(p);ui.refresh()}
      const s=Math.min(1,t0/.7),e=1-(1-s)**3;now.children.forEach(m=>m.position.set(P0[0]+(m.userData.s[0]-P0[0])*(shown===0?e:1),.02,P0[1]+(m.userData.s[1]-P0[1])*(shown===0?e:1)));const q=shown===2?[from[0]+(to[0]-from[0])*e,from[1]+(to[1]-from[1])*e]:mean(A.aim);me.position.set(q[0],.09,q[1]);lm.pos.set(q[0],.3,q[1]-.12);
      const T=last[0]+last[1]+last[2]||1;pads.forEach((m,i)=>m.material.color.setHex(i===shown?C.yellow:0xffffff));tb.forEach((m,i)=>{const h=Math.max(.004,.75*last[i]/T);m.scale.y+=(h-m.scale.y)*Math.min(1,dt*8);m.position.y=.045+m.scale.y/2;lt[i].on=last[i]>0;lt[i].text(clock(last[i]));lt[i].pos.set(XB[i]+.42,.12+m.scale.y*.5,ZB)})},
    live(p){const f=v=>v.toFixed(2),T=time[0]+time[1]+time[2],ms=S.miss(A.aim)*cm,b=shown<0?0:shown;
      return{big:[[rnd,'rounds done'],[ms.toFixed(1)+' cm','miss of the average push',ms>3],[A.tries,'tries on the '+(p.sp==0?'real arm':'simulator')],[clock(T),'clock (toy times)']],
      tex:b===0?String.raw`\text{Box 1:}\quad a^i\sim\pi_\theta(a),\quad i=1,\dots,${p.n}`:b===1?(p.how==='pg'?String.raw`\text{Box 2:}\quad J(\theta)\approx\frac1N\sum_i r^i=${f(A.J??0)}`:String.raw`\text{Box 2:}\quad \min_\phi\sum_i\lVert f_\phi(a^i)-s'^i\rVert^2`):(p.how==='pg'?String.raw`\text{Box 3:}\quad\theta\leftarrow\theta+\alpha\nabla_\theta J(\theta)`:String.raw`\text{Box 3:}\quad\max_\theta\; r\big(f_\phi(\pi_\theta)\big)\ \text{ by backprop through }f_\phi\text{ and }r`),
      note:'Changing the algorithm or the speed starts over. Toy times: one real try 10 s, fitting the model 20 s, a gradient step 0.1 s.'}},
    plotLabel:'Miss in cm against time on the clock, for the algorithms you ran',
    plot(svg,p){const s=Object.entries(logs).filter(([,v])=>v.length>1),m=Math.max(1,...s.map(([,v])=>v.at(-1)[0]));chart(svg,{x:[0,m],y:[0,40],xl:'seconds on the clock',yl:'miss, cm',series:[...s.map(([k,v])=>({pts:v,color:k==='pg'?'currentColor':'var(--red)',label:k==='pg'?'policy gradient':'with a model',dots:1})),{pts:[[0,3],[m,3]],color:'#9aa',dash:1,label:'3 cm'}]})}}}
loop.view={eye:[.2,4.6,5.2],look:[0,-.05,.45]};
