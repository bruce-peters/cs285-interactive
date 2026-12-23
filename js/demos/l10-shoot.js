// Clip 3: shooting against collocation, and why plain gradient descent on the actions is slow.
import {THREE,C,Arm,chart} from '../stage.js';import {ball} from '../kit.js';
import {run,cost,target,lqr,descend,hessian,eig,F} from './l10-shoot.sim.js';
const T=20,GD=[0,1,3,10,30,100,200,300,500,1000,2000,3000,4000,5000],S=1/18.5,X=t=>-1.72+3.44*t/(T-1),f=v=>v<10?v.toFixed(2):v<100?v.toFixed(1):Math.round(v).toLocaleString();
export default function shoot(st){
  st.table();const arm=new Arm(st);arm.holdGlue();const best=lqr(T),H=hessian(T),[hi,lo]=eig(H),gd=descend(T,GD.at(-1));
  const P=(y,t,h=.03)=>[X(t),h,y*S],clampY=y=>Math.max(-22,Math.min(24,y));
  st.line(Array.from({length:77},(_,i)=>{const t=i/4;return[X(t),.008,12*Math.sin(2*Math.PI*t/(T-1))*S]}),{color:C.yellow,width:9});
  st.label('target curve',[X(14.3),.05,-1.0]);const la=st.label('',[0,0,0]),lb=st.label('',[0,0,0]);const g=st.group(),dots=Array.from({length:T},()=>ball(st,[0,0,0],{r:.05}));
  const pin=ball(st,[0,0,0],{color:C.yellow,r:.085});let now=null,cur={};
  const dot=(p,c,r=.06)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(r,16,12),new THREE.MeshStandardMaterial({color:c}));m.position.set(...p);g.add(m)};
  function draw(p){g.wipe();const t=+p.t-1,d=+p.d;la.on=lb.on=false;pin.visible=p.mode!=='gd';let U=best.U.slice(),XS=best.X.map(x=>x.slice()),gap=0;
    if(p.mode==='shoot')st.line(best.X.map((x,i)=>P(x[0],i,.024)),{color:C.ink,width:2.5,parent:g});
    if(p.mode==='shoot'){U[t]+=d;XS=run(U);la.text('x at the end');la.on=true}
    if(p.mode==='gd'){U=gd.all[GD[p.i]];XS=run(U)}
    if(p.mode==='col'){XS[t][0]+=d;gap=Math.abs(d)}
    const pts=XS.map((x,i)=>P(clampY(x[0]),i));
    if(p.mode==='col'){// where the dynamics say the point before leads to, and where the moved point leads to
      st.line(pts.slice(0,t+1).slice(0,-1).length>1?pts.slice(0,t):[pts[0],pts[0]],{color:C.red,width:4.5,parent:g});st.line(pts.slice(t+1).length>1?pts.slice(t+1):[pts[T-1],pts[T-1]],{color:C.red,width:4.5,parent:g});
      if(t>0){const q=P(best.X[t][0],t);st.line([pts[t-1],q],{color:C.red,width:4.5,parent:g});if(gap){st.line([q,pts[t]],{color:C.ink,width:6,parent:g});dot(q,C.ink,.05)}}
      if(t<T-1){const q=P(best.X[t+1][0]+d,t+1);st.line([pts[t],q],{color:C.red,width:4.5,parent:g});if(gap){st.line([q,pts[t+1]],{color:C.ink,width:6,parent:g});dot(q,C.ink,.05)}}
      if(gap){la.text('gaps: dynamics broken');la.on=true;la.pos.set(X(t+.5),.1,pts[t][2]+(d>0?.5:-.45))}}
    else st.line(pts,{color:C.red,width:4.5,parent:g});
    dots.forEach((b,i)=>b.position.set(...pts[i]));pin.position.set(X(t),.05,pts[t][2]);
    if(p.mode==='shoot')la.pos.set(X(T-1)+.05,.1,pts[T-1][2]+(pts[T-1][2]>1?-.3:.32));
    now={U,X:XS,J:cost(XS,U),gap,moved:XS.filter((x,i)=>Math.abs(x[0]-best.X[i][0])>1e-6).length,end:XS[T-1][0]-best.X[T-1][0]};
    arm.play(pts.map(q=>[q[0],.04,q[2]]),{once:true})}
  return{
    controls:[{id:'mode',type:'choice',label:'What you optimize over',value:'shoot',options:[['shoot','Shooting: actions'],['col','Collocation: states too'],['gd','Gradient descent on actions']]},
      {id:'t',label:'Change the variable at step t',min:1,max:T-1,step:1,value:1},{id:'d',label:'By how much, δ',min:-6,max:6,step:.2,value:0,fmt:v=>(v>0?'+':'')+(+v).toFixed(1)},
      {id:'i',label:'Gradient steps taken',min:0,max:GD.length-1,step:1,value:0,fmt:v=>GD[v].toLocaleString()}],
    steps:[
      {text:'The needle moves left to right in 20 steps, and each action $u_t$ pushes it sideways. The best actions (black path) follow the yellow target. Here the first action is off by 0.6. In shooting the states follow from the actions, so the whole path swings away.',set:{mode:'shoot',t:1,d:.6}},
      {text:'Make the same change to action 18, near the end. Only the last two points can move, and barely. So the cost is extremely sensitive to early actions and almost flat in late ones. Drag <b>step t</b> back to 1 and watch the curvature grow.',set:{mode:'shoot',t:18,d:.6}},
      {text:'Collocation also makes the states variables. Move $x_8$ by 6 cm and nothing else moves. The price is the two black gaps: a state no longer equals $f$ of the one before it. The optimizer has to close these gaps as constraints.',set:{mode:'col',t:8,d:6}},
      {text:'Back to shooting, now solved by gradient descent from zero actions, at a safe step size. After 100 gradient steps the path is still far off. The step size must be tiny for the touchy early actions, so everything else crawls.',set:{mode:'gd',i:5}},
      {text:'Your turn: how many gradient steps until the cost is below 5? LQR is a second-order method. One backward and one forward pass land on the exact answer, 0.99. That is what the rest of this clip derives.',set:{mode:'gd',i:7}}],
    update(p){cur=p;draw(p)},
    frame(dt){arm.drive(dt)},
    live(p){const t=+p.t,k=(T-t-.5);const big=[[f(now.J),`cost of the red path (best: ${f(best.J)})`,now.J>5]];
      if(p.mode==='shoot')return{big:[...big,[now.moved,`of ${T} points moved`],[Math.abs(now.end).toFixed(1)+' cm','shift at the end of the path',Math.abs(now.end)>5],[f(H[t-1][t-1]),`curvature of the cost in action ${t}`,H[t-1][t-1]>500]],tex:String.raw`x_{t+1}=f(x_t,u_t):\quad \frac{\partial y_T}{\partial u_{${t}}}=T-t-\tfrac12=${k},\qquad \delta=${(+p.d).toFixed(1)}\ \Rightarrow\ ${(k*p.d).toFixed(1)}\text{ cm}`,note:now.X.some(x=>x[0]>24||x[0]<-22)?'The picture stops at the edge of the table. The numbers do not.':''};
      if(p.mode==='col')return{big:[...big,[now.moved,`of ${T} points moved`],[now.gap.toFixed(1)+' cm','size of each gap in the dynamics',now.gap>0]],tex:String.raw`\min_{u,x}\sum_t c(x_t,u_t)\ \ \text{s.t.}\ \ x_t=f(x_{t-1},u_{t-1}):\qquad y_{${t}}-f(\cdot)=${(+p.d).toFixed(1)}\text{ cm}\neq 0`.replace(/=0\.0(.*)\\neq 0/,'=0$1'),note:'The cost only counts distance and effort. A broken constraint is not in it, so the solver must track it separately.'};
      return{big:[...big,[GD[p.i].toLocaleString(),'gradient steps taken'],[Math.round(hi/lo/1000)+',000','condition number: steepest curvature over flattest',true]],tex:String.raw`u\leftarrow u-\alpha\nabla_u J,\quad \alpha=\tfrac1{\lambda_{max}}=\tfrac1{${Math.round(hi)}},\qquad \frac{\lambda_{max}}{\lambda_{min}}=\frac{${Math.round(hi)}}{${lo.toFixed(3)}}`,note:now.J<5?`Below 5 after ${GD[p.i].toLocaleString()} steps. One LQR solve gives ${f(best.J)}.`:''}},
    plotLabel:'Chart for the chosen method',
    plot(svg,p){svg=svg.closest('.live').querySelector(':scope>svg');if(p.mode==='gd')return chart(svg,{x:[0,5000],y:[0,700],xl:'gradient steps',yl:'cost',mark:GD[p.i],series:[{pts:gd.J.filter((_,i)=>i<60||i%20===0).map((j,i)=>[i<60?i:(i-57)*20,j]),color:'var(--red)',label:'gradient'},{pts:[[0,best.J],[5000,best.J]],color:'currentColor',label:'one LQR pass',dash:1}]});
      const L=Array.from({length:T-1},(_,i)=>i+1);chart(svg,{x:[1,T-1],y:[0,T],xl:'step t of the variable you change',yl:'points of the path that move',mark:+p.t,series:[{pts:L.map(t=>[t,T-t]),color:'var(--red)',label:'shooting'},{pts:L.map(t=>[t,1]),color:'currentColor',label:'collocation',dash:1}]})}}}
shoot.view={eye:[.9,7,4.9],look:[0,.72,-.65]};
