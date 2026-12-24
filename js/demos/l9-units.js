// Clip 4: the same policy, seen as two weights (left) and as a spot on the table (right). Change the units of one weight.
import {THREE,C,chart} from '../stage.js';import {surface,ramp,arrow,ball} from '../kit.js';
import {SD,START,GOAL,R,aim,J,grad,fisher,plain,natural,kl,walk} from './l9-units.sim.js';
const LX=-1.75,HALF=.95,SW=1.8,RX=1.15,SR=.86,NN=10,Y=.03,cl=(v,m)=>Math.max(-m,Math.min(m,v)),u=v=>(+v).toFixed(1),m=(v,d=2)=>v.toFixed(d).replace('-','−');
const WL=d=>[LX+cl(d[0]*SW,HALF),Y,cl(d[1]*SW,HALF)],TB=a=>[RX+cl(a[0],1.5)*SR,Y,cl(a[1],1.15)*SR],inside=d=>Math.abs(d[0]*SW)<=HALF&&Math.abs(d[1]*SW)<=HALF;
export default function units(st,ui){
  st.mesh(new THREE.BoxGeometry(2*HALF+.1,.05,2*HALF+.1),0xeeeeea,[LX,-.03,0]).castShadow=false;
  for(let i=-3;i<=3;i++){const v=i*HALF/3.2;st.line([[LX+v,0,-HALF],[LX+v,0,HALF]],{width:i?1:2,color:i?0xc4c4be:C.grey});st.line([[LX-HALF,0,v],[LX+HALF,0,v]],{width:i?1:2,color:i?0xc4c4be:C.grey})}
  const top=J(GOAL);surface(st,{x:[RX-1.5*SR,RX+1.5*SR],z:[-1.15*SR,1.15*SR],n:40}).set(()=>0,(x,z)=>ramp(J([(x-RX)/SR,z/SR])/top*.75));
  const goal=st.mesh(new THREE.TorusGeometry(.09,.022,12,40),C.yellow,TB(GOAL));goal.rotation.x=Math.PI/2;
  ball(st,WL([0,0]),{color:C.ink,r:.045});ball(st,TB(START),{color:C.ink,r:.045});const G=st.group();
  st.label('the two weights',[LX,0,HALF+.17]);st.label('where the arm aims',[RX,0,1.15*SR+.13]);st.label('weight 1',[LX+HALF-.16,0,.12]);st.label('weight 2',[LX,0,-HALF-.05]);st.label('target',[...TB(GOAL)].map((v,i)=>v+[.0,.02,.2][i]));
  const ring=(f,c)=>{let run=[];const flush=()=>{if(run.length>1)st.line(run,{color:c,width:3.5,parent:G});run=[]};for(let i=0;i<=96;i++){const q=f(i/48*Math.PI);if(q)run.push(q);else flush()}flush()};
  return{
    controls:[{id:'w',type:'choice',label:'Show the step of',value:'both',options:[['plain','Plain gradient'],['nat','Natural gradient'],['both','Both']]},{id:'c',label:'Weight 2 moves the aim this many times as far',min:.2,max:6,step:.2,value:1,fmt:u},{id:'e',label:'KL limit ε of a natural step',min:.01,max:.4,step:.01,value:.05,fmt:v=>(+v).toFixed(2)},{id:'n',label:'Steps',min:1,max:NN,step:1,value:1}],
    steps:[
      {text:'An arm should learn to aim at the yellow ring. Its policy has two weights. Weight 1 moves the aim sideways. Weight 2 moves it toward or away from you, and a bit sideways. Left: the weights. Right: the table, brighter where the average reward is higher.',set:{w:'plain',c:1,e:.05,n:1}},
      {text:'The plain gradient takes the best step inside a circle around the <b>weights</b>. Here weight 2 is measured in units that make it 5 times as strong. The task is the same. But the small circle on the left is now a long oval on the table, and the arm jumps far too much. KL 0.89.',set:{w:'plain',c:5,e:.05,n:1}},
      {text:'The natural gradient takes the best step inside a limit on the <b>policy</b>: KL at most 0.05. On the table that is a circle. On the left it is a thin oval, because a small change of weight 2 already does a lot.',set:{w:'nat',c:5,e:.05,n:1}},
      {text:'Now the units are the other way round: weight 2 is weak. The oval on the left turns, and the red step on the table is exactly the same. Move the slider and watch: the red arrow on the right never moves. The black one does.',set:{w:'both',c:.4,e:.05,n:1}},
      {text:'Ten steps. The natural path goes straight to the ring, in any units. With a strong weight 2, the plain path zigzags across the valley.',set:{w:'both',c:5,e:.05,n:10}},
      {text:'Your turn. After 10 steps the natural gradient reaches a reward of 0.68. Find the units for which the plain gradient gets within 0.03 of that. On a real network, how would you know this number?',set:{w:'both',c:.6,e:.05,n:10}}],
    update(p){const c=+p.c,e=+p.e,n=+p.n;G.wipe();const F=fisher(c),rN=Math.sqrt(2*e)*SD;
      const draw=(mode,col)=>{const W=walk(c,e,mode,n),A=W.map(d=>aim(c,d));
        // limits of the first step: a circle in one picture is an oval in the other
        if(mode==='plain'){ring(q=>WL([R*Math.cos(q),R*Math.sin(q)]),col);ring(q=>TB(aim(c,[R*Math.cos(q),R*Math.sin(q)])),col)}
        else{ring(q=>{const d2=rN*Math.sin(q)/c,d=[rN*Math.cos(q)-.35*c*d2,d2];return inside(d)?WL(d):null},col);ring(q=>TB([START[0]+rN*Math.cos(q),START[1]+rN*Math.sin(q)]),col)}
        if(n===1){arrow(st,WL([0,0]),WL(W[1]),{color:col,r:.014,parent:G});arrow(st,TB(START),TB(A[1]),{color:col,r:.014,parent:G})}
        else for(const P of[W.filter(inside).map(WL),A.map(TB)]){P.forEach(q=>q[1]+=mode==='plain'?.015:.03);if(P.length>1)st.line(P,{color:col,width:4,parent:G});for(const q of P){const b=new THREE.Mesh(new THREE.SphereGeometry(.026,12,8),new THREE.MeshStandardMaterial({color:col}));b.position.set(...q);G.add(b)}}};
      if(p.w!=='nat')draw('plain',C.ink);if(p.w!=='plain')draw('nat',C.red)},
    live(p){const c=+p.c,e=+p.e,n=+p.n,g=grad(c,START),a=plain(c,START),b=natural(c,START,e),P=J(aim(c,walk(c,e,'plain',n).at(-1))),Q=J(aim(c,walk(c,e,'nat',n).at(-1))),F=fisher(c),v=q=>`(${q.map(x=>x.toFixed(2)).join(',\\,')})`,pred=g[0]*b[0]+g[1]*b[1],ok=n===NN&&Math.abs(e-.05)<1e-9&&Q-P<.03;
      return{big:[[kl(c,a).toFixed(2),'KL of the first plain step',kl(c,a)>.2],[kl(c,b).toFixed(2),'KL of the first natural step'],[P.toFixed(2),`reward after ${n} plain step${n>1?'s':''}`],[Q.toFixed(2),`reward after ${n} natural step${n>1?'s':''}`]],
        tex:String.raw`\nabla J=${v(g)},\quad F=\begin{pmatrix}${F[0][0].toFixed(1)}&${F[0][1].toFixed(1)}\\${F[1][0].toFixed(1)}&${F[1][1].toFixed(1)}\end{pmatrix},\quad \alpha F^{-1}\nabla J=${v(b)}`,
        note:ok?`Solved: with a factor of ${u(c)} the plain gradient is fine too. With 0.6 or 5 it falls behind, and nothing in a network tells you the right factor.`:n===1&&p.w!=='plain'?`One natural step: the gradient predicts a gain of ${pred.toFixed(3)}. The real gain is ${(Q-J(START)).toFixed(3)}.`:''}},
    plotLabel:'Average reward against steps for the plain and the natural gradient',
    plot(svg,p){const c=+p.c,e=+p.e,f=w=>walk(c,e,w,NN).map((d,i)=>[i,J(aim(c,d))]);chart(svg,{x:[0,NN],y:[0,.8],xl:'steps',yl:'average reward',mark:+p.n,series:[{pts:[[0,top],[NN,top]],color:'light-dark(#8a7400,#e0bf2e)',label:'best',dash:1},{pts:f('plain'),color:'currentColor',label:'plain'},{pts:f('nat'),color:'var(--red)',label:'natural'}]})}}}
units.view={eye:[-.17,4.15,2.45],look:[-.17,0,.08]};
