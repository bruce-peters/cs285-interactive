// Lecture 20, clip 3: guided cost learning on a small table. The policy is improved only a little per round, and importance weights repair the average.
import {C,rng,chart} from '../stage.js';import {every} from '../kit.js';import {lanes,cup} from './l20-scene.js';import {W,MID,close,people,lazy,bestPsi,nearness} from './l20-one.sim.js';
const MAX=60;
export default function lazyDemo(st,ui){
  const S=lanes(st,{nx:W.nx,nz:W.nz,size:.17,lap:[7,13,6,8]}),demos=people(rng).mixed,best=bestPsi(demos),me=cup(st,C.red);st.label('start',[S.X(0),.06,S.Z(MID)-.2]);st.label('goal',[S.X(20)+.05,.06,S.Z(MID)-.2]);
  let A=null,p={},todo=0,hist=[],top=0,ph=0,want=0;
  const reset=()=>{A=lazy(demos,rng(1));if(+p.M!==30)A.look(+p.M);hist=[[0,0]];todo=0;top=0;ph=0};
  const one=()=>{A.round(+p.c,+p.M,p.use==='iw');hist.push([A.k,A.psi]);top=Math.max(top,A.psi)};
  const paint=()=>{const v=A.psi;S.paint((x,z)=>{const X=Math.floor(Math.max(0,Math.min(19.99,x))),Q=Math.floor(Math.max(0,Math.min(11.99,z))),fx=Math.max(0,Math.min(1,x-X)),fz=Math.max(0,Math.min(1,z-Q)),c=(i,j)=>close[W.at(i,j)],g=(c(X,Q)*(1-fz)+c(X,Q+1)*fz)*(1-fx)+(c(X+1,Q)*(1-fz)+c(X+1,Q+1)*fz)*fx;return Math.exp(-Math.max(0,v)*g/1.6)});
    S.clear();const w=A.e.w,m=Math.max(...w);A.S.forEach((s,i)=>{const f=p.use==='iw'?Math.sqrt(w[i]/m):.35;S.path(s.Z,{color:C.red,width:.8+6*f,opacity:p.use==='iw'?.25+.7*f:.6,h:.075+.001*i,i})});demos.forEach((Z,i)=>S.path(Z,{color:C.ink,width:3,opacity:.8,h:.115+.001*i,i:i*3+1}))};
  const tick=every(.11,()=>{if(todo>0){todo--;one();paint();ui.refresh()}});
  const go=n=>()=>{want=n;A=null};
  return{
    controls:[{id:'use',type:'choice',label:'How the model average is made',value:'plain',options:[['plain','Plain average'],['iw','Importance weights']]},{id:'c',label:'Policy step per round',min:.04,max:1,step:.04,value:.04,fmt:v=>Math.round(v*100)+'%'},{id:'M',label:'Paths drawn per round',min:5,max:60,step:5,value:30},
      {id:'r1',type:'button',label:'1 round',run(){todo++}},{id:'r20',type:'button',go:1,label:'20 rounds',run(){todo+=20}},{id:'new',type:'button',label:'Start over',run(){go(0)();ui.set({})}}],
    steps:[
      {text:'Black: six demonstrations. Red: 30 paths from a policy that starts out random. Each round it moves 4% of the way to the best one for the present reward, and then $\\psi$ takes a gradient step. Watch 10 rounds.',set:{use:'plain',c:.04,M:30},run:go(10)},
      {text:'The right answer is $\\psi=1.26$, but this run went up to 5. The policy lags behind and still walks near the laptop, so every step asks for more $\\psi$. Later it arrives, and $\\psi$ swings back too far.',set:{use:'plain',c:.04,M:30},run:go(60)},
      {text:'Same lazy policy, but each path now gets a weight: how likely the reward finds it, divided by how likely the policy drew it. Thick lines count more. $\\psi$ settles near 1.26 within about 10 rounds.',set:{use:'iw',c:.04,M:30},run:go(60)},
      {text:'The weights have a price. In round 2 only about 3 of the 30 paths carry the average. The policy hardly ever goes where the reward wants it, so a few lucky paths decide. Later more paths count.',set:{use:'iw',c:.04,M:30},run:go(2)},
      {text:'The other way out: let the policy go 100% of the way every round. Then the plain average is right as well, and all weights are equal. But this means solving a full RL problem for each small step on the reward. On a robot that is not affordable.',set:{use:'plain',c:1,M:30},run:go(40)},
      {text:'Your turn. You can only afford 10 paths per round. Find a setting where $\\psi$ never goes above 1.8 on the way (last number) and still ends near 1.26. How far does the policy have to move per round?',set:{use:'iw',c:.04,M:10},run:go(40)}],
    update(q,ch){p=q;if(!A){reset();todo=want}else if(ch&&'M'in ch&&A.S.length!==+p.M)A.look(+p.M);paint()},
    frame(dt){tick(dt);ph+=dt*5;if(ph>27)ph=0;const w=A.e.w;let b=0;if(p.use==='iw')w.forEach((v,i)=>{if(v>w[b])b=i});const a=S.pos(A.S[b].Z,ph,b);me.position.set(a[0],.08,a[1])},
    live(){const f=v=>v.toFixed(2),e=A.e,m=p.use==='iw'?e.weighted:e.plain,g=m-A.C;return{big:[[f(A.psi),`ψ after ${A.k} rounds (best: ${f(best)})`,A.k>4&&Math.abs(A.psi-best)>.6],[f(m)+' / '+f(A.truth),'closeness: estimate / exact value',Math.abs(m-A.truth)>1.5],[e.ess.toFixed(1),`of ${A.S.length} paths carry the weighted average`,p.use==='iw'&&e.ess<4],[f(top),'highest ψ on the way',top>1.8]],
      tex:p.use==='iw'?String.raw`\nabla_\psi\mathcal L\approx\frac{\sum_j w_jc_j}{\sum_j w_j}-\frac1N\sum_i c_i=${f(m)}-${f(A.C)}=${f(g)},\quad w_j=\frac{e^{r_\psi(\tau_j)}}{\prod_t\pi(a_t|s_t)}`:String.raw`\nabla_\psi\mathcal L\approx\frac1M\sum_j c_j-\frac1N\sum_i c_i=${f(m)}-${f(A.C)}=${f(g)}\qquad(c=\text{closeness of a path})`,note:''}},
    plotLabel:'The learned weight psi against rounds, with the best value',
    plot(svg){const x0=Math.max(0,A.k-MAX),h=hist.filter(q=>q[0]>=x0),t=Math.max(3,Math.ceil(Math.max(...h.map(q=>q[1]))+.2)),lo=Math.min(0,Math.floor(Math.min(...h.map(q=>q[1]))));chart(svg,{x:[x0,x0+MAX],y:[lo,t],xl:'rounds',yl:'learned ψ',series:[{pts:[[x0,best],[x0+MAX,best]],color:'currentColor',label:'best ψ',dash:1},{pts:h,color:'var(--red)',label:'this run'}]})}}}
lazyDemo.view={eye:[.7,3.6,2.9],look:[0,0,.08]};
