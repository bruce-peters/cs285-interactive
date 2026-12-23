// Clip 5: model-predictive control. The arm really does run iLQR at every control step here.
import {THREE,C,Arm,chart} from '../stage.js';import {every} from '../kit.js';
import {DT,problem,obstacles,fresh,shift,plan,real,trip,MUGS,A,B} from './l10-mpc.sim.js';
const CM=18.5,FULL=40,HS=[3,4,5,6,8,10,12,16,20,30,40],Y=.28,sec=v=>v===Infinity?'over 10 s':v.toFixed(2)+' s',names=['left goal','right goal'];
export default function mpc(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;MUGS.forEach(m=>st.mug(...m));
  const ring=st.mesh(new THREE.TorusGeometry(.13,.022,12,40),C.yellow,[0,.02,0]);ring.rotation.x=Math.PI/2;const lg=st.label('goal',[0,0,0]),say=st.label('',[0,0,0]);say.on=false;
  const now=st.group(),old=st.group(),trail=st.group();
  let x=[...A,0,0],prev=x,U=null,P=null,goal=1,k=0,plans=0,mode='go',wait=0,path=[x],last=null,cost=0,touched=false,cur=null,key='',curve=[],todo=[],past=[],acc=0,push=0,kicked=false,back=null;
  const T=()=>cur.mode==='open'?FULL:+cur.T,G=()=>goal?B:A,flat=(X,y)=>X.map(q=>[q[0],y,q[1]]);
  function begin(to){goal=to;k=0;since=null;plans=0;path=[x];past=[];touched=false;kicked=false;mode='go';wait=0;say.on=false;old.wipe();now.wipe();trail.wipe();P=problem(G(),obstacles,T());U=fresh(T());ring.position.set(G()[0],.02,G()[1]);lg.pos.set(G()[0]+(goal?.1:-.1),.03,G()[1]+.36);
    if(cur.mode==='open'){const s=plan(P,x,U,60);U=s.U;cost=s.J;plans=1;st.line(flat(s.X,.035),{color:C.red,width:4,parent:now})}}
  function restart(){back=[x[0],x[1]];mode='home';wait=0;say.on=false;now.wipe();old.wipe();trail.wipe()}
  function finish(text,bad){mode='rest';wait=0;last={text,bad};say.text(text);say.pos.set(x[0],1.35,x[1]);say.on=true;ui.refresh()}
  function step(){prev=x;if(st.paused&&mode==='rest')return; // paused: stop at the end of the first trip
    if(mode==='home'){wait+=DT;const e=Math.min(1,wait/.9),w=e*e*(3-2*e),z=back;x=[z[0]+(A[0]-z[0])*w,z[1]+(A[1]-z[1])*w,0,0];lift=.45*Math.sin(Math.PI*e);if(e>=1){lift=0;x=[...A,0,0];prev=x;begin(1)}return}
    if(mode==='rest'){wait+=DT;x=[x[0],x[1],0,0];if(wait>1.5){if(cur.mode==='open'||last.bad)restart();else begin(1-goal)}return}
    if(push){x=[x[0],x[1],x[2],x[3]+push];push=0;kicked=true}
    if(cur.mode!=='open'){const s=plan(P,x,U,1);U=s.U;cost=s.J;plans++;past.push(s.X);if(past.length>14)past.shift();old.wipe();past.slice(0,-1).forEach((X,i)=>i%2||st.line(flat(X,.02),{color:C.red,width:1.2,opacity:.4,parent:old}));now.wipe();if(s.X.length>1)st.line(flat(s.X,.035),{color:C.red,width:4,parent:now})}
    const r=real(P,x,cur.mode==='open'?U[k]??[0,0]:U[0],+cur.gain);x=r.x;touched||=r.hit;if(cur.mode!=='open')U=shift(U);k++;path.push(x);trail.wipe();st.line(flat(path,.05),{color:C.ink,width:3.5,parent:trail});
    const d=Math.hypot(x[0]-G()[0],x[1]-G()[1])*CM,v=Math.hypot(x[2],x[3]);if(d>=.11*CM)since=null;else since??=k;
    if(cur.mode==='open'){if(k>=FULL)finish(`${touched?'hit a mug, ':''}${d.toFixed(0)} cm from the goal`,d>4||touched)}
    else if(since!=null&&v<.12)finish(`there after ${(since*DT).toFixed(2)} s`,false);else if(k*DT>=10)finish(`still ${d.toFixed(0)} cm away after 10 s`,true)}
  let lift=0,go=0,since=null;const slow=every(.15,()=>ui.refresh());
  return{
    controls:[{id:'mode',type:'choice',label:'When to plan',value:'mpc',options:[['mpc','Replan every step (MPC)'],['open','Plan once, then replay']]},
      {id:'T',label:'How far ahead it plans',min:3,max:40,step:1,value:20,fmt:v=>(v*DT).toFixed(2)+' s'},{id:'gain',label:'Real push, share of commanded',min:.4,max:1,step:.1,value:1,fmt:v=>Math.round(v*100)+'%'},
      {id:'push',type:'button',go:1,label:'Shove the arm',disabled:()=>mode!=='go',run:()=>{push=x[1]>0?-2:2}}],
    steps:[
      {text:'Twenty times a second the arm looks at its state $x_t$, improves its plan with one iLQR step (thick red), runs only the first action, and drops the rest. Thin red lines are dropped plans. Black is where the gripper really went.',set:{mode:'mpc',T:20,gain:1},run:()=>go=1},
      {text:'Now give the arm a wrong model: it moves half as hard as the plan expects, like a tool that is twice as heavy. Plan the whole 2 second trip once and replay it. The black path leaves the plan and nothing corrects it.',set:{mode:'open',T:20,gain:.5},run:()=>go=1},
      {text:'Same wrong model, but replan at every step. Each plan is wrong in the same way. It still works, because the next plan starts from where the arm really is. This is the feedback that open-loop planning lacks.',set:{mode:'mpc',T:20,gain:.5},run:()=>go=1},
      {text:'Press <b>Shove the arm</b> while it moves. The next plan simply starts from the new state. Try it with <b>Plan once</b> too.',set:{mode:'mpc',T:20,gain:1},run:()=>go=1},
      {text:'Plan only 0.3 seconds ahead. The goal is out of reach within the plan, so going fast looks like wasted effort, and the arm creeps. Cost beyond the horizon is invisible to MPC.',set:{mode:'mpc',T:6,gain:1},run:()=>go=1},
      {text:'Your turn. Every extra step of horizon costs computing time in each control step. Find the shortest horizon that still makes the trip in under 2.4 s. The chart has the measured trip times.',set:{mode:'mpc',T:6,gain:1},run:()=>go=1}],
    update(p,ch){cur=p;const s=[p.mode,p.gain].join();if(s!==key){key=s;curve=[];todo=p.mode==='open'?[]:[...HS]}
      if(go||!P){go=0;if(st.paused){x=[...A,0,0];begin(1)}else if(P&&Math.hypot(x[0]-A[0],x[1]-A[1])>.05)restart();else begin(1)}
      else if(ch&&('mode'in ch||'gain'in ch&&p.mode==='open'))restart();
      else if(st.paused&&ch&&!('push'in ch)){x=[...A,0,0];begin(1)}
      else if(ch&&'T'in ch&&p.mode!=='open'&&mode!=='home'){const V=U.slice(0,T());while(V.length<T())V.push([0,0]);U=V;P=problem(G(),obstacles,T())}},
    frame(dt){if(todo.length){const h=todo.shift();curve.push([h*DT,Math.min(10,trip({T:h,gain:+cur.gain}).time)]);if(!todo.length)ui.refresh()}
      acc+=dt*(mode==='go'&&!st.paused?.6:1);while(acc>=DT){acc-=DT;step()}const w=acc/DT;arm.tip(prev[0]+(x[0]-prev[0])*w,Y+lift,prev[1]+(x[1]-prev[1])*w);if(!st.paused)slow(dt)},
    live(p){const o=p.mode==='open',u=(o?U?.[k]:P&&k?U?.[0]:null)??[0,0],m=v=>v.toFixed(1),h=T();
      return{big:[[(k*DT).toFixed(2)+' s','since this trip began'],[plans.toLocaleString(),o?'plan made':'plans made, all but the last dropped'],[`${h}`,'actions in each plan'],[last?last.text:'–','last finished trip',last?.bad]],
        tex:o?String.raw`u_1,\dots,u_{40}=\arg\min\textstyle\sum_{t=1}^{40}c(x_t,u_t),\qquad u_{${Math.min(40,k+1)}}=(${m(u[0])},\,${m(u[1])})`:String.raw`\min_{u_t,\dots,u_{t+${h-1}}}\textstyle\sum_{t'=t}^{t+${h-1}}c(x_{t'},u_{t'})=${m(cost)},\quad\text{run }u_t,\ \text{drop }${h-1}\text{ actions}`,
        note:o?'Plan once always plans the full 2 s trip.':''}},
    plotLabel:'Trip time against planning horizon',
    plot(svg,p){chart(svg.closest('.live').querySelector(':scope>svg'),{x:[0,2],y:[0,10],xl:'planning horizon (s)',yl:'time for the trip (s)',mark:p.mode==='open'?null:p.T*DT,series:curve.length===HS.length?[{pts:curve,color:'var(--red)',label:'MPC'}]:[]})}}}
mpc.view={eye:[1.1,6.9,4.9],look:[0,.72,-.6]};
