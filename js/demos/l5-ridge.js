// Clip 6: the same climb with the plain and the natural gradient, on the exact return of a two-number policy (k, sigma).
import {THREE,C,chart} from '../stage.js';import {surface,ramp,arrow,ball} from '../kit.js';
import {J,BESTK,LIM,PLAIN,KL,grad,fisher,kl,move,climb} from './l5-ridge.sim.js';
const SC=2.45,N=60,X=k=>(k+1)*SC,Z=s=>(s-.33)*SC*1,H=(k,s)=>Math.max(.02,1.55+.255*J(k,s)),P3=(k,s,up=.03)=>[X(k),H(k,s)+up,Z(s)],m=v=>v.toFixed(2).replace('-','−');
export default function ridge(st,ui){
  const floor=st.mesh(new THREE.BoxGeometry(5.2,.08,2.6),C.table,[0,-.06,.15]);floor.castShadow=false;
  surface(st,{x:[X(LIM.k[0]),X(LIM.k[1])],z:[Z(LIM.s[0]),Z(LIM.s[1])],n:60}).set((x,z)=>H(x/SC-1,z/SC+.33),(x,z,h)=>ramp(Math.max(0,(h-.5)/1.05)**2*.85));
  st.line(Array.from({length:30},(_,i)=>P3(BESTK,.02+.58*i/29,.012)),{color:C.ink,width:2,opacity:.55});
  st.label('best gain',[X(BESTK),1.5,Z(.02)-.2]);st.label('low σ',[X(-1.85)-.3,1.35,Z(.02)]);st.label('high σ',[X(-1.85)-.3,.1,Z(.6)]);st.label('gain k = −1.85',[X(-1.85)+.35,.0,Z(.6)+.22]);st.label('k = −0.15',[X(-.15)-.1,.0,Z(.6)+.22]);
  const field=st.group(),trail=st.group(),dots=[ball(st,[0,0,0],{color:C.ink,r:.06}),ball(st,[0,0,0],{r:.06})];let made='',wait=false,n=N,T=[[],[]],K=[[],[]];
  const KS=[-1.7,-1.42,-1.14,-.86,-.34],SS=[.05,.17,.29,.41,.53];
  function drawField(f){if(made===f)return;made=f;field.wipe();for(const k of KS)for(const s of SS){
    if(f==='sets'){const F=fisher(k,s),E=(a,b)=>Array.from({length:49},(_,i)=>{const q=i/48*2*Math.PI,k2=Math.max(LIM.k[0],Math.min(LIM.k[1],k+a*Math.cos(q))),s2=Math.max(LIM.s[0],Math.min(LIM.s[1],s+b*Math.sin(q)));return P3(k2,s2,.02)});st.line(E(PLAIN,PLAIN),{color:C.ink,width:2.5,parent:field});st.line(E(Math.sqrt(2*KL/F[0]),Math.sqrt(2*KL/F[1])),{color:C.red,width:2.5,parent:field})}
    else{const d=move(k,s,f==='nat',1),L=Math.hypot(...d),q=[k+d[0]/L*.1,Math.max(.02,s+d[1]/L*.1)];arrow(st,P3(k,s,.05),P3(...q,.05),{color:f==='nat'?C.red:C.ink,r:.013,parent:field})}}}
  function drawTrail(){trail.wipe();const i=Math.floor(n);T.forEach((t,j)=>{const p=t.slice(0,i+1).map(q=>P3(...q,.045+.01*j));if(p.length>1)st.line(p,{color:j?C.red:C.ink,width:5,parent:trail});dots[j].position.set(...p.at(-1))})}
  return{
    controls:[{id:'f',type:'choice',label:'Drawn on the hill',value:'plain',options:[['plain','Plain gradient'],['nat','Natural gradient'],['sets','Limits of one step']]},{id:'k',label:'Starting gain k',min:-1.8,max:-.2,step:.05,value:-1.7,fmt:m},{id:'s',label:'Starting width σ',min:.05,max:.6,step:.01,value:.45,fmt:v=>(+v).toFixed(2)},{id:'go',type:'button',go:1,label:'Run 60 steps',run:()=>{n=0;wait=false;drawTrail()}}],
    steps:[
      {text:'Hold a gripper on a line while small bumps push it. It is $s$ off, and it moves by $a=ks$ plus noise of width $\\sigma$. So $\\theta$ is two numbers: the gain $k$ (left to right) and $\\sigma$ (low at the back). Height is $J(\\theta)$. The top is at the back of the "best gain" line. Arrows show the plain gradient, all equally long.',set:{f:'plain',k:-1.7,s:.45},run:()=>{n=0;wait=true}},
      {text:'Follow the plain gradient for 60 steps of equal length. It mostly just lowers $\\sigma$, because that is the steep direction. It hits the back wall with the gain still near −1.5, and then only creeps. The best is −0.62.',set:{f:'plain',k:-1.7,s:.45},run:()=>{n=0;wait=false}},
      {text:'A black circle holds all places one plain step can reach. It has the same size everywhere. Inside a red oval, the <i>policy</i> changes by at most a KL of 0.01. Near $\\sigma=0$ the ovals are very thin: there, a tiny change in $\\sigma$ is a big change in behaviour.',set:{f:'sets',k:-1.7,s:.45},run:()=>n=N},
      {text:'The natural gradient takes the best step inside the red oval. Its arrows lead toward the best gain from everywhere. In 60 steps the red path gets there, and the policy never changes by more than a KL of 0.01 per step.',set:{f:'nat',k:-1.7,s:.45},run:()=>{n=0;wait=false}},
      {text:'Start on the other side. Same story: red reaches the best gain, and black is still far from it when the 60 steps are over.',set:{f:'nat',k:-.25,s:.45},run:()=>{n=0;wait=false}},
      {text:'Your turn. Is there any start from which the <b>plain</b> gradient ends within 0.05 of the best gain? What does that tell you about how much luck it needs?',set:{f:'plain',k:-1.4,s:.6},run:()=>n=N}],
    update(p,ch){if(ch&&!('f'in ch&&'k'in ch)&&('k'in ch||'s'in ch))n=N;T=[climb(+p.k,+p.s,false,PLAIN,N),climb(+p.k,+p.s,true,KL,N)];K=T.map(t=>t.slice(1).map((q,i)=>kl(...t[i],...q)));drawField(p.f);drawTrail()},
    frame(dt){if(!wait&&n<N){const a=Math.floor(n);n=Math.min(N,n+dt*16);if(Math.floor(n)!==a){drawTrail();ui.refresh()}}},
    live(p){const i=Math.floor(n),[a,b]=T.map(t=>t[i]),g=grad(+p.k,+p.s),F=fisher(+p.k,+p.s),big=i?Math.max(...K[0].slice(0,i)):0,v=(q,d=2)=>`(${q.map(x=>x.toFixed(d)).join(',\\;')})`,off=Math.abs(T[0][N][0]-BESTK);
      return{big:[[m(a[0]),`gain k, plain (best is ${m(BESTK)})`,Math.abs(a[0]-BESTK)>.1],[m(b[0]),'gain k, natural',Math.abs(b[0]-BESTK)>.1],[i?big.toFixed(big<.1?3:2):'…','largest KL of one plain step',big>.05],[i?Math.max(...K[1].slice(0,i)).toFixed(3):'…','largest KL of one natural step'],[i,'steps']],
        tex:String.raw`\begin{aligned}\text{at the start, }\nabla_\theta J&=${v(g)},\quad F=\begin{pmatrix}${F[0].toFixed(2)}&0\\0&${F[1].toFixed(2)}\end{pmatrix}\\F^{-1}\nabla_\theta J&=${v(g.map((x,j)=>x/F[j]))}\end{aligned}`,
        note:i>=N&&off<.05?`Solved: it ends at ${m(T[0][N][0])}. But look where it started: ${m(+p.k)}. The gain was almost right before the first step.`:''}},
    plotLabel:'The gain k against steps taken, for the plain and the natural gradient',
    plot(svg,p){const i=Math.max(1,Math.floor(n)),s=t=>t.slice(0,i+1).map((q,j)=>[j,q[0]]);chart(svg,{x:[0,N],y:[-1.9,0],xl:'steps',yl:'gain k',series:[{pts:[[0,BESTK],[N,BESTK]],color:'light-dark(#8a7400,#e0bf2e)',label:'best',dash:1},{pts:s(T[0]),color:'currentColor',label:'plain'},{pts:s(T[1]),color:'var(--red)',label:'natural'}]})}}}
ridge.view={eye:[.55,3.5,3.9],look:[.05,.55,-.1]};
