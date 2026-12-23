// Clip 4: iterative LQR swings a pole up. Pick an iteration, pick a step size, and compare the quadratic model with the real cost.
import {THREE,C,Arm,chart} from '../stage.js';import {every} from '../kit.js';
import {swingUp,solve,forward,promised} from './l10-swing.sim.js';import {makePole,U,PY,ZR,ZP,PMAX} from './l10-pole.js';
const IT=20,A=[0,1/16,1/8,1/4,1/2,1],AN=['0','1/16','1/8','1/4','1/2','1'],Rs=[.005,.02,.05,.1,.3],f=v=>v>=9999?'over 9,999':v<10?v.toFixed(1):Math.round(v).toLocaleString();
export default function swing(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.0065;const cache={},g=st.group();let Q=null,H=null,pole=null,tr=null,s=0,phase='run',wait=0,from=null,cur={},q=[0,Math.PI],curve={real:[],model:[]},off=null;
  pole=makePole(st,.18);st.line([[-PMAX*U,.02,ZP],[PMAX*U,.02,ZP]],{color:C.grey,width:3});const msg=st.label('',[0,2.75,ZP]);msg.on=false;const lt=st.label('goal: upright',[.75,PY+1.02,ZP]);
  const goal=st.mesh(new THREE.TorusGeometry(.15,.02,12,32),C.yellow,[0,PY+.18*U,ZP]);
  const tips=(X,n=X.length)=>X.slice(0,n).map(x=>pole.tip(Math.max(-PMAX,Math.min(PMAX,x[0])),x[2]));
  function restart(){from=q.slice();phase='reset';wait=0;msg.on=false}
  const frameOf=k=>{const X=tr.X,i=Math.min(X.length-1,Math.floor(k)),j=Math.min(X.length-1,i+1),w=k-i;return[X[i][0]+(X[j][0]-X[i][0])*w,X[i][2]+(X[j][2]-X[i][2])*w]};
  return{
    controls:[{id:'i',label:'iLQR iterations done',min:0,max:IT-1,step:1,value:0},{id:'a',label:'Step size α for the next one',min:0,max:5,step:1,value:0,fmt:v=>AN[v]},{id:'r',label:'Price of effort, r',min:0,max:Rs.length-1,step:1,value:1,fmt:v=>Rs[v]}],
    steps:[
      {text:'The pole hangs down. We want it upright in 2 seconds, and the gripper can only move sideways. The first guess $\\hat u$ is to do nothing, which costs 1,480. This problem is not linear, so one LQR solve is not enough.',set:{i:0,a:0,r:1}},
      {text:'Build a linear-quadratic model around "do nothing", solve it, and take the full step $\\alpha=1$. The model promises a big drop. The real cost goes up instead, because the step went far beyond where the model is right. This is the picture on the slide.',set:{i:0,a:5,r:1}},
      {text:'Line search: halve $\\alpha$ until the real cost goes down. Here $\\alpha=1/2$ is enough. The chart has the cost for every $\\alpha$. Both curves leave the left end with the same slope, so a small enough step always helps.',set:{i:0,a:4,r:1}},
      {text:'Five iterations in. Each one makes a new linear model around the latest path (black), then takes a step (red). The swing gets bigger. Drag <b>iterations</b> to follow it. The slider picks the $\\alpha$ that line search chose.',set:{i:5,a:5,r:1}},
      {text:'After 19 iterations the arm pumps the pole and stops it upright. The model and the real cost now agree well near $\\alpha=0$, and there is almost nothing left to gain. Nobody told it to swing back first.',set:{i:19,a:4,r:1}},
      {text:'Your turn. Line search takes the first $\\alpha$ that helps, not the best one. Step through iterations 0 to 6 and find one where a smaller $\\alpha$ would have given a lower real cost.',set:{i:1,a:3,r:1}}],
    update(p,ch){if(!cache[p.r]){const P=swingUp({r:Rs[p.r]});cache[p.r]=[P,solve(P,{iters:IT})]}[Q,H]=cache[p.r];
      if(ch&&('i'in ch||'r'in ch)&&!('a'in ch)){const a=A.findIndex(v=>v===H[p.i].a);cur=p;ui.set({a:Math.max(0,a)});return}
      cur=p;const h=H[p.i],a=A[p.a];tr=a?forward(Q,h.X,h.U,h.B,a):{X:h.X,U:h.U,J:h.J};off=tr.X.findIndex(x=>!(Math.abs(x[0])<=PMAX));
      curve={real:[],model:[]};for(let k=0;k<=32;k++){const b=k/32;curve.real.push([b,Math.min(1e6,forward(Q,h.X,h.U,h.B,b).J||1e6)]);curve.model.push([b,h.J+promised(h.B,4,b)])}
      g.wipe();st.line(tips(h.X),{color:C.ink,width:2.5,parent:g});if(a)st.line(tips(tr.X,off<0?undefined:off+1),{color:C.red,width:4.5,parent:g});if(st.paused){q=frameOf(off<0?99:off);place()}else restart()},
    frame(dt){if(st.paused){phase='hold';wait=0;q=frameOf(off<0?99:off);msg.on=false;place();return} // paused: show where the run ends
      dt*=.8;if(phase==='reset'){wait+=dt;const k=Math.min(1,wait/.8),e=k*k*(3-2*k);let d=Math.PI-from[1];q=[from[0]*(1-e),from[1]+d*e];if(k>=1){phase='run';s=0}}
      else if(phase==='run'){s=Math.min(99,s+dt/Q.dt);const end=off<0?99:off;if(s>=end){s=end;phase='hold';wait=0;const x=tr.X[Math.floor(end)];msg.text(off>=0?'ran out of travel':Math.abs(x[2])<.2?'upright':'not upright');msg.on=true}q=frameOf(s)}
      else{wait+=dt;if(wait>1.3)restart()}place()},
    live(p){const h=H[p.i],a=A[p.a],want=h.J+promised(h.B,4,a);const peak=Math.max(...tr.U.map(u=>Math.abs(u[0])));
      return{big:[[f(h.J),`cost after ${p.i} iterations (black)`],a?[f(tr.J),'real cost after this step (red)',!(tr.J<h.J)]:['–','no step taken yet'],a?[f(Math.max(0,want)),'cost the quadratic model promised']:['–','choose α above 0'],[peak.toFixed(1)+' m/s²','hardest push of the gripper']],
        tex:String.raw`u_t=\hat u_t+\alpha\,k_t+K_t(x_t-\hat x_t),\ \ \alpha=${AN[p.a].replace(/1\/(\d+)/,'\\tfrac1{$1}')}:\qquad J:\ ${f(h.J)}\to ${f(tr.J)}`.replace(/(\d),(\d)/g,'$1{,}$2'),
        note:a?(tr.J<h.J?'The cost went down, so line search would accept this step.':'The cost did not go down, so line search would reject this step and halve α.'):''}},
    plotLabel:'Cost against step size alpha, real and quadratic model',
    plot(svg,p){const J=H[p.i].J,top=J*1.8;chart(svg.closest('.live').querySelector(':scope>svg'),{x:[0,1],y:[0,top],xl:'step size α',yl:'cost of the next path',mark:A[p.a],series:[{pts:curve.real.map(([x,y])=>[x,Math.min(top,y)]),color:'currentColor',label:'real cost'},{pts:curve.model.map(([x,y])=>[x,Math.max(0,y)]),color:'var(--red)',label:'quadratic model',dash:1}]})}};
  function place(){const p=Math.max(-PMAX,Math.min(PMAX,q[0]));arm.tip(p*U,PY,ZR);pole.set(p,q[1]);msg.pos.set(p*U,2.72,ZP)}}
swing.view={eye:[.9,2.6,7.4],look:[0,1.32,-.6]};
