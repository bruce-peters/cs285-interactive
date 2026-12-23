// Clip 3: LQR. The bowl is the cost-to-go V_t. Its left-right axis is the same as the arm's, so the ball on the bowl sits under the gripper.
import {THREE,C,Arm,chart} from '../stage.js';import {surface,ramp,ball,every} from '../kit.js';
import {T,DT,P0,solve,forward,value,cost} from './l10-lqr.sim.js';
const U=5.4,ZR=-.75,Z=v=>1.05+v*.62,V2=z=>(z-1.05)/.62,Rs=[.0001,.0003,.001,.003,.01,.03,.1,.3,1],HS=.95,n2=v=>Math.abs(v)<.005?'0':v.toFixed(2);
export default function lqr(st,ui){
  st.table(4.4,3.9,2.95);const arm=new Arm(st);arm.grip=.02;
  const cube=st.mesh(new THREE.BoxGeometry(.2,.2,.2),C.red,[0,.1,ZR]);st.line([[-1.9,.012,ZR+.16],[1.9,.012,ZR+.16]],{color:C.grey,width:2});
  const bowl=surface(st,{x:[-1.9,1.9],z:[.42,1.68],n:44});const gl=st.group(),path=st.group(),b=ball(st,[0,0,0],{r:.075}),lg=st.label('goal g',[0,.04,1.98]);
  st.label('position p →',[-1.3,.02,2.0]);st.label('speed v',[-2.05,.05,1.5]);const lv=st.label('',[0,0,0]);
  let B=null,run=null,key='',J=0,anim=0,cur=null,peak=0,set=0;
  const h=(t,p,v)=>.02+HS*Math.min(1.6,Math.max(0,value(B,t,Rs[cur.r],+cur.g)(p,v)));
  function paint(t){const f=value(B,t,Rs[cur.r],+cur.g);bowl.set((x,z)=>.02+HS*Math.min(1.6,Math.max(0,f(x/U,V2(z)))),(x,z,y)=>ramp(1-Math.min(1,(y-.02)/1.1),C.yellow,0xf6f6f3))}
  function place(p){const t=p.t-1,fw=p.pass==='f',[q,v]=run.X[fw?t:0];arm.tip(q*U,.16,ZR);cube.position.set(q*U,.1,ZR);const y=h(t,q,v);b.position.set(q*U,y+.05,Z(v));lv.text(fw?`x at t = ${p.t}`:'start x₁');lv.pos.set(q*U-.05,y+.36,Z(v));path.wipe();
    if(fw&&t>0)st.line(run.X.slice(0,t+1).map(([a,w])=>[a*U,h(t,a,w)+.03,Z(w)]),{color:C.red,width:4,parent:path})}
  const tick=every(.075,()=>{if(!anim)return;const t=cur.t+anim;if(t<1||t>T){anim=0;return}busy=true;ui.set({t});busy=false});let busy=false,go=0;
  return{
    controls:[{id:'pass',type:'choice',label:'Which pass',value:'b',options:[['b','Backward pass: find K and k'],['f','Forward pass: move the arm']]},{id:'t',label:'Time step t',min:1,max:T,step:1,value:T,fmt:v=>`${v} of ${T}`},
      {id:'r',label:'Price of effort, r',min:0,max:Rs.length-1,step:1,value:4,fmt:v=>Rs[v]},{id:'g',label:'Goal position g',min:-.3,max:.3,step:.05,value:.2,fmt:v=>Math.round(v*100)+' cm'}],
    steps:[
      {text:'Start at the end. At the last step $T=40$ no future is left, so the cost-to-go $V_T$ is just the cost of standing in the wrong place: a shallow trough around the goal. Effort would buy nothing, so the best action is $u_T=0$ and both gains are 0.',set:{pass:'b',t:T,r:4,g:.2}},
      {text:'Now the backward pass. Watch $t$ run from 40 to 1. Each step adds one more step of cost, so the bowl gets steeper, and the gains grow until they settle. All of this happens before the arm moves.',set:{pass:'b',t:T,r:4,g:.2},run:()=>go=-1},
      {text:'Forward pass. We know $x_1$, so apply $u_t=K_tx_t+k_t$ and step forward. The ball is the state on the bowl, right in front of the gripper: left-right is position, front-back is speed. It rolls down to the goal.',set:{pass:'f',t:1,r:4,g:.2},run:()=>go=1},
      {text:'Make effort 10 times cheaper. The gains go up and the arm gets there sooner with a harder push. $K$ is a pair of PD gains: the first acts on position, the second on speed. LQR picks both from the cost, so you do not hand-tune them.',set:{pass:'f',t:1,r:2,g:.2},run:()=>go=1},
      {text:'Drag the <b>goal</b> and compare the gain chart. $K_t$ does not change at all. Only the offset $k_t$ does, because the goal appears only in the linear part $c_t$ of the cost.',set:{pass:'f',t:1,r:4,g:-.1},run:()=>go=1},
      {text:'Your turn. The arm may not go above 8 m/s². Find the cheapest effort price $r$ that respects this, and see how long the arm takes to settle within 1 cm.',set:{pass:'f',t:1,r:0,g:.2},run:()=>go=1}],
    update(p,ch){cur=p;const k=p.r+'|'+p.g;if(k!==key){key=k;const r=Rs[p.r],g=+p.g;B=solve(r,g);run=forward(B);J=cost(run,r,g);peak=Math.max(...run.U.map(Math.abs));const X=run.X;set=X.findIndex((_,i)=>X.slice(i).every(y=>Math.abs(y[0]-g)<.01));gl.wipe();st.line([[g*U,.03,ZR+.16],[g*U,.03,1.72]],{color:C.yellow,width:5,parent:gl});lg.pos.x=g*U;if(ch&&!('pass'in ch)&&p.pass==='f'&&!busy){anim=1;p.t=1}}
      if(ch&&'t'in ch&&!busy)anim=0;if(ch&&'pass'in ch&&!('t'in ch)){p.t=p.pass==='f'?1:T;go=p.pass==='f'?1:-1}if(go){anim=go;go=0}if(st.paused&&anim&&!busy){const t=anim>0?T:1;anim=0;busy=true;ui.set({t});busy=false;return}paint(p.t-1);place(p)},
    frame(dt){tick(dt)},
    live(p){const t=p.t-1,b=B[t],Q=b.Q,K=b.K[0],[x,v]=run.X[p.pass==='f'?t:0],u=run.U[t],m=v=>v.toFixed(1);
      return{big:p.pass==='b'?[[n2(-K[0]),'position gain −K₁'],[n2(-K[1]),'speed gain −K₂'],[n2(b.k[0]),'offset k'],[value(B,t,Rs[p.r],+p.g)(P0,0).toFixed(2),'V at the start state']]:[[m(peak)+' m/s²','hardest push of the run',peak>8],[set>=0?(set*DT).toFixed(2)+' s':'not in 2 s','to settle within 1 cm',set<0],[J.toFixed(2),'total cost of the run'],[value(B,0,Rs[p.r],+p.g)(P0,0).toFixed(2),'V₁(x₁), known before it moved']],
        tex:p.pass==='b'?String.raw`K_{${p.t}}=-Q_{uu}^{-1}Q_{ux}=-\tfrac{1}{${Q[2][2].toPrecision(3)}}\,[${Q[2][0].toPrecision(3)}\;\;${Q[2][1].toPrecision(3)}]=[${n2(K[0])}\;\;${n2(K[1])}],\quad k_{${p.t}}=-Q_{uu}^{-1}q_u=${n2(b.k[0])}`
          :String.raw`u_{${p.t}}=K_tx_t+k_t=(${n2(K[0])})(${n2(x)})+(${n2(K[1])})(${n2(v)})+(${n2(b.k[0])})=${n2(u)}\text{ m/s}^2`,note:''}},
    plotLabel:'Gains against time step',
    plot(svg,p){const a=B.map((b,i)=>[i+1,-b.K[0][0]]),c=B.map((b,i)=>[i+1,-b.K[0][1]]);chart(svg.closest('.live').querySelector(':scope>svg'),{x:[1,T],y:[0,Math.max(...a.map(q=>q[1]))*1.05],xl:'time step t',yl:'size of the gains',mark:+p.t,series:[{pts:a,color:'var(--red)',label:'position −K₁'},{pts:c,color:'currentColor',label:'speed −K₂',dash:1}]})}}}
lqr.view={eye:[1.1,5.6,6.6],look:[0,.78,-.2]};
