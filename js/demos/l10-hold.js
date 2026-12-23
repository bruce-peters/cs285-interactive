// Clip 4: noise does not change the LQR gains. A pole balanced on the gripper, on the real nonlinear pole model.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {every} from '../kit.js';
import {P,T,solve,run,spread,noiseCost,TRACK,FALL} from './l10-hold.sim.js';import {makePole,U,PY,ZR,ZP} from './l10-pole.js';
import {mv} from './l10-math.sim.js';
const Rs=[.0002,.0005,.002,.01,.05],deg=180/Math.PI,N=300;
export default function hold(st,ui){
  st.table();const arm=new Arm(st),pole=makePole(st,P.L);arm.grip=.0065;
  for(const s of[-1,1]){st.mesh(new THREE.BoxGeometry(.05,.5,.05),C.yellow,[s*TRACK*U,.25,ZP])}st.line([[-TRACK*U,.02,ZP],[TRACK*U,.02,ZP]],{color:C.grey,width:3});st.label('end of travel',[TRACK*U-.05,.72,ZP]);const msg=st.label('',[0,2.7,ZP]);msg.on=false;
  let B=null,x=[0,0,0,0],K=[[0,0,0,0]],u=0,t=0,out=null,wait=0,key='',ends=[],S=0,early=0,time=0,far=0,cur=null,noise=rng(11),back=null,fresh=0;
  const reset=()=>{back=x.slice();wait=0;t=0;out=null;msg.on=false};
  const tick=every(P.dt,()=>{if(!cur)return;
    if(back){wait+=P.dt;const k=Math.min(1,wait/.7),e=k*k*(3-2*k);x=[back[0]*(1-e),0,back[2]+(cur.lean/deg-back[2])*e,0];if(k>=1){back=null;wait=0;x=[0,0,cur.lean/deg,0]}return}
    if(out){wait+=P.dt;if(wait>1.6)reset();return}
    u=cur.fb==='on'?mv(K,x)[0]:0;x=P.f(x,[u]);x[3]+=cur.sigma*noise.normal();t+=P.dt;
    if(Math.abs(x[2])>FALL||Math.abs(x[0])>TRACK){out=1;msg.text(Math.abs(x[0])>TRACK?'ran out of travel':`fell after ${t.toFixed(1)} s`);msg.pos.set(x[0]*U,2.75,ZP);msg.on=true;x[0]=Math.max(-TRACK,Math.min(TRACK,x[0]))}
    else if(t>9)reset()});
  const show=every(.12,()=>ui.refresh());
  return{
    controls:[{id:'fb',type:'choice',label:'Controller',value:'off',options:[['off','Replay the plan: u = 0'],['on','Feedback: u = K x']]},
      {id:'sigma',label:'Random push, σ',min:0,max:.3,step:.02,value:.1,fmt:v=>(+v).toFixed(2)+' rad/s'},{id:'lean',label:'Starting lean',min:0,max:45,step:5,value:0,fmt:v=>v+'°'},{id:'r',label:'Price of effort, r',min:0,max:Rs.length-1,step:1,value:2,fmt:v=>Rs[v]}],
    steps:[
      {text:'The gripper holds a hinge with an 18 cm pole on it. The pole starts upright, so the plan for a world without noise is $u_t=0$. Replay that plan while small random pushes hit the pole. It falls in under a second.',set:{fb:'off',sigma:.1,lean:0,r:2},run:()=>fresh=1},
      {text:'Same noise, same LQR solution, but now use its feedback form $u_t=K_tx_t$ (the goal is 0, so $k_t=0$). The equation below shows the current state going in and the push coming out, 50 times a second.',set:{fb:'on',sigma:.1,lean:0,r:2},run:()=>fresh=1},
      {text:'Drag $\\sigma$. The pole wanders more, but the four numbers in $K$ do not move. Noise adds $\\frac12\\mathrm{tr}(V\\Sigma)$ to the cost at every step. No action can change that term, so the best action is the same as without noise.',set:{fb:'on',sigma:.2,lean:0,r:2}},
      {text:'You can no longer say where the arm will be, only how likely each place is. The chart compares 300 runs with the Gaussian that LQR predicts for 3 seconds in. That is the $p(x_t)$ on the slide.',set:{fb:'on',sigma:.1,lean:0,r:3}},
      {text:'Start leaning by 40 degrees. LQR was given a straight-line version of the pole, which is only right near upright. Here the arm needs more travel than it has. The rest of the clip fixes this by making a new linear model around the path.',set:{fb:'on',sigma:0,lean:40,r:2},run:()=>fresh=1},
      {text:'Your turn: a lean of 35 degrees also fails at this price of effort. Change $r$ until the arm catches the pole before it runs out of travel. Do the gains go up or down?',set:{fb:'on',sigma:0,lean:35,r:2},run:()=>fresh=1}],
    update(p,ch){cur=p;const k=[p.r,p.sigma,p.lean,p.fb].join();B=solve(Rs[p.r]);K=B[0].K;if(k!==key){key=k;const q=rng(21);ends=[];early=0;time=0;far=Math.min(TRACK*100,100*Math.max(...run(B,{sigma:0,lean:p.lean/deg,feedback:true},q).X.map(z=>Math.abs(z[0]))));for(let i=0;i<N;i++){const o=run(B,{sigma:+p.sigma,lean:p.lean/deg,feedback:p.fb==='on'},q);if(o.end){early++}else ends.push(o.X.at(-1)[0]*100);time+=o.U.length*P.dt/N}S=100*Math.sqrt(spread(B,+p.sigma).at(-1)[0][0])}
      if(fresh||ch&&('lean'in ch)){fresh=0;reset();back=st.paused?null:back;if(st.paused)x=[0,0,p.lean/deg,0]}},
    frame(dt){tick(dt);if(!st.paused)show(dt);arm.tip(x[0]*U,PY,ZR);pole.set(x[0],x[2])},
    live(p){const m=(v,d=1)=>v.toFixed(d),on=p.fb==='on',sd=ends.length?Math.sqrt(ends.reduce((a,v)=>a+v*v,0)/ends.length):0,k=K[0];
      return{big:[[Math.round(100*early/N)+'%',`of ${N} runs fail in 3 s`,early>N*.05],p.lean>0&&on?[m(far)+' cm',`travel used (limit ${TRACK*100} cm)`,far>=TRACK*100]:on?[m(sd)+' cm',`spread of the gripper at 3 s (LQR predicts ${m(S)})`]:[m(time)+' s','average time until it falls',true],[`${m(k[0],0)}, ${m(k[1],0)}, ${m(k[2],0)}, ${m(k[3],0)}`,'gains K: position, speed, lean, turning'],[m(noiseCost(B,+p.sigma),2),'cost added by noise alone, ½ Σ tr(VΣ)']],
        tex:on?String.raw`u=Kx=${m(k[0])}(${m(x[0],2)})+${m(k[1])}(${m(x[1],2)})+${m(k[2])}(${m(x[2],2)})+${m(k[3])}(${m(x[3],2)})=${m(u)}\text{ m/s}^2`:String.raw`u_t=0\ \text{ for all }t,\qquad \text{lean now}=${m(x[2]*deg,0)}^\circ`,note:''}},
    plotLabel:'Where the gripper is after 3 seconds, measured and predicted',
    plot(svg,p){const w=3,L=33,h=[];for(let a=-L;a<=L;a+=w)h.push([a,ends.filter(e=>Math.abs(e-a)<=w/2).length/N/w]);const g=[];if(S>.05)for(let a=-L;a<=L;a+=.5)g.push([a,Math.exp(-a*a/2/S/S)/S/Math.sqrt(2*Math.PI)]);
      const on=p.fb==='on'&&p.lean==0&&g.length,top=1.15*Math.max(...h.map(q=>q[1]),on?Math.max(...g.map(q=>q[1])):0,.01);chart(svg.closest('.live').querySelector(':scope>svg'),{x:[-L,L],y:[0,top],xl:'gripper position after 3 s (cm)',yl:'how likely',series:[{pts:h,color:'var(--red)',label:'300 runs',dots:1},...(on?[{pts:g,color:'currentColor',label:'LQR predicts',dash:1}]:[])]})}}}
hold.view={eye:[.9,2.6,7.4],look:[0,1.32,-.6]};
