// Lecture 15, 2026 recording: two ways to keep a policy near the data, on one grasp position.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {bars} from '../kit.js';import * as S from './l15-kl.sim.js';
const sx=x=>x*.86,ZT=-.25,ZB=.75;
export default function kl(st){
  st.table(4.6,3.2);const arm=new Arm(st);arm.grip=.02;
  // the tool: a steel bar with a handle on the right that ends at 1.2 (past it the hand slips off)
  const cyl=(r,a,b,c)=>{const m=st.mesh(new THREE.CylinderGeometry(r,r,(b-a),24),c,[(a+b)/2,.1,ZT]);m.rotation.z=Math.PI/2};cyl(.05,sx(-1.45),sx(.4),0x8f979c);cyl(.09,sx(.4),sx(1.2),0x2f4858);
  const n=61,bb=bars(st,{n,x:[sx(-2),sx(2)],z:ZB,depth:.08,width:.8,height:1,color:C.ink}),bp=bars(st,{n,x:[sx(-2),sx(2)],z:ZB+.2,depth:.08,width:.8,height:1,color:C.red});
  st.label('black: where operators gripped',[sx(-.12),.34,ZB]);st.label('red: where the policy grips',[sx(-.12),.02,ZB+.55]);st.label('handle',[sx(.8),.02,ZT+.3]);st.label('nothing to hold',[sx(1.85),.02,ZT+.1]);
  const D=S.logs(150,rng(3)),Q=S.fit(D,rng(53)),half=p=>Array.from({length:n},(_,i)=>p[Math.min(S.N-1,2*i)]);let r,key='';
  const u=rng(12),next=()=>{let z=u()/S.dx,i=0;for(;i<S.N-1&&(z-=r.p[i])>0;i++);const x=sx(S.xs[i]);return[[x,.75,ZT],[x,.16,ZT],[x,.16,ZT],[x,.75,ZT]]};
  return{
    controls:[{id:'kind',type:'choice',label:'Keep the policy near the data with',value:'none',options:[['none','Nothing'],['fwd','Forward KL (add cloning)'],['rev','Reverse KL'],['sup','Support only']]},{id:'lam',label:'Strength of the constraint, λ',min:.02,max:1,step:.02,value:.2},{id:'any',type:'toggle',label:'Policy can take any shape',value:false}],
    steps:[
      {text:'Where should the hand hold this tool? Operators (black) mostly took the thin end, sometimes the handle. The handle is better. A critic $\\hat Q$ was fitted on their 150 grips. See the chart: past the end of the tool it was never tested, and it is wrong.',set:{kind:'none',lam:.2,any:false}},
      {text:'No constraint. The policy (red) goes where $\\hat Q$ is highest, which is past the end of the tool. The arm closes on air every time.',set:{kind:'none',lam:.2,any:false}},
      {text:'Forward KL: maximize $Q$ and also give a high chance to every grip in the log. A policy with one bump can only do that by spreading over both spots. Half its grips land where nobody ever gripped.',set:{kind:'fwd',lam:.5,any:false}},
      {text:'Reverse KL: stay where the data is, but you may drop parts of it. The policy picks the handle and leaves the other spot alone. Of the two, this one asks for the best behavior <i>inside</i> the data.',set:{kind:'rev',lam:.2,any:false}},
      {text:'Let the policy take any shape. Forward KL is fine again: two bumps, no grips in between. It still copies the mix of the operators, mostly the worse spot. The trouble in step 3 came from the shape of the policy.',set:{kind:'fwd',lam:.5,any:true}},
      {text:'Your turn. With one bump and reverse KL, find the $\\lambda$ where the policy earns the most. What happens above 0.4, and what happens below 0.05?',set:{kind:'rev',lam:.5,any:false}}],
    update(p){const k=[p.kind,p.lam,p.any].join('|');if(k===key)return;key=k;r=(p.any?S.free:S.bump)(p.kind,+p.lam,Q);const b=half(S.xs.map(S.beta)),q=half(r.p),m=Math.max(...q),mb=Math.max(...b);bb.set(b.map(v=>v/mb*.7));bp.set(q.map(v=>v/m*.7));arm.play(next(),{pause:.3,next})},
    frame(dt){arm.drive(dt)},
    live(p){return{big:[[r.think.toFixed(2),'reward it expects',r.think>r.get+.15],[r.get.toFixed(2),'reward it really gets',r.get<S.operator],[S.operator.toFixed(2),'reward of the operators'],[Math.round(r.o*100)+'%','of its grips are outside the data',r.o>.1]],
      tex:{none:String.raw`\max_\pi\ \mathbb E_{a\sim\pi}[\hat Q(a)]`,fwd:String.raw`\max_\pi\ \mathbb E_{a\sim\pi}[\hat Q(a)]+${(+p.lam).toFixed(2)}\;\mathbb E_{a\sim\pi_\beta}[\log\pi(a)]`,rev:String.raw`\max_\pi\ \mathbb E_{a\sim\pi}\big[\hat Q(a)+${(+p.lam).toFixed(2)}\,\log\pi_\beta(a)\big]+${(+p.lam).toFixed(2)}\,\mathcal H(\pi)`,sup:String.raw`\max_\pi\ \mathbb E_{a\sim\pi}[\hat Q(a)]\quad\text{with }\pi(a)\approx0\text{ where }\pi_\beta(a)\lt${S.EPS}`}[p.kind]}},
    plotLabel:'What the critic believes, and what is true, along the tool',
    plot(svg){chart(svg,{x:[-2,2],y:[-1,1.2],xl:'where the hand grips',yl:'reward',series:[{pts:S.xs.map(x=>[x,Q(x)]),color:'var(--red)',label:'critic Q'},{pts:S.xs.map(x=>[x,S.real(x)]),color:'currentColor',label:'true reward'}]})}}}
kl.view={eye:[.7,4.3,5.5],look:[0,.66,-.35]};
