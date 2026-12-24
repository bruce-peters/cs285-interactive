// Lecture 20, clip 2: maximum likelihood for one reward weight. The model of the person is p(path) = exp(reward)/Z, computed exactly.
import {C,rng,chart} from '../stage.js';import {every} from '../kit.js';import {lanes,cup} from './l20-scene.js';import {W,MID,close,solve,likelihood,bestPsi,people,paths,nearness} from './l20-one.sim.js';
const TOP=6,N=16;
export default function likelihoodDemo(st,ui){
  const S=lanes(st,{nx:W.nx,nz:W.nz,size:.17,lap:[7,13,6,8]}),D=people(rng),me=cup(st,C.red),her=cup(st,C.ink);st.label('start',[S.X(0),.06,S.Z(MID)-.2]);st.label('goal',[S.X(20)+.05,.06,S.Z(MID)-.2]);
  let p={},s=null,l=null,k='',red=[],curve=[],target=null,ph=0,pend=false,tn=0;
  const cur=()=>D[p.who],line=()=>{curve=[];for(let q=0;q<=TOP+1e-9;q+=.15)curve.push([q,likelihood(cur(),q).L])};
  const step=()=>{const q=Math.max(0,Math.min(TOP,+p.psi+.35*l.g));ui.set({psi:+q.toFixed(3)})};
  const tick=every(.05,()=>{if(target==null)return;const d=target-p.psi;if(Math.abs(d)<.02){const t=target;target=null;ui.set({psi:+t.toFixed(3)})}else{const t=target;auto=true;ui.set({psi:+(+p.psi+d*.12).toFixed(3)});auto=false;target=t}});let auto=false;
  return{
    controls:[{id:'who',type:'choice',label:'Who gave the demonstrations',value:'careful',options:[['careful','Careful person'],['hurried','In a hurry'],['mixed','Careful, one slip']]},{id:'psi',label:'ψ, cost of closeness',min:0,max:TOP,step:.05,value:0,fmt:v=>(+v).toFixed(2)},
      {id:'s1',type:'button',label:'1 gradient step',run(){target=null;step()}},{id:'go',type:'button',go:1,label:'Go to the best ψ',run(){target=Math.max(0,Math.min(TOP,bestPsi(cur())))}}],
    steps:[
      {text:'A person carried a cup past a laptop six times (black). We want to know how much $\\psi$ she dislikes being near it. The reward is $-\\psi$ times closeness, plus small costs that we know. Red: 16 paths our model expects from her if $\\psi=0$. Many pass right over the laptop.',set:{who:'careful',psi:0}},
      {text:'With $\\psi=2$ the model expects a wide bow. Pale floor means: being here costs reward. The model does not say she takes <i>the best</i> path. It says that better paths are more likely: $p(\\tau)\\propto e^{r_\\psi(\\tau)}$.',set:{who:'careful',psi:2}},
      {text:'The slope of the log-likelihood is a comparison: how close to the laptop does the <b>model</b> go on average, and how close did <b>she</b> go? The model is still closer, so $\\psi$ must go up. Press <b>1 gradient step</b> a few times.',set:{who:'careful',psi:1}},
      {text:'The best $\\psi$ is where both are equally close to the laptop: slope 0, top of the curve. You have matched a feature average, and you did it by maximising a likelihood.',set:{who:'careful',psi:1},run(){pend=true}},
      {text:'Five careful paths and <b>one slip</b> right past the laptop. No $\\psi$ makes all six optimal. The likelihood can live with that. It settles near 1.3: she dislikes the laptop, but not so strongly that the slip is impossible.',set:{who:'mixed',psi:0},run(){pend=true}},
      {text:'Your turn. This person was in a hurry. Find her $\\psi$ by hand, using only the two closeness numbers, until the slope is between −0.15 and 0.15. Is her $\\psi$ exactly 0? Would you trust this $\\psi$ to plan for a full cup of coffee?',set:{who:'hurried',psi:3}}],
    update(q,ch){p=q;if(!auto&&ch&&'psi'in ch)target=null;s=solve(+p.psi);l=likelihood(cur(),+p.psi,s);red=paths(s.P,N,rng(12));
      if(k!==p.who){k=p.who;line()}S.paint((x,z)=>{const X=Math.floor(Math.max(0,Math.min(19.99,x))),Zz=Math.floor(Math.max(0,Math.min(11.99,z))),fx=Math.max(0,Math.min(1,x-X)),fz=Math.max(0,Math.min(1,z-Zz)),c=(i,j)=>close[W.at(i,j)],v=(c(X,Zz)*(1-fz)+c(X,Zz+1)*fz)*(1-fx)+(c(X+1,Zz)*(1-fz)+c(X+1,Zz+1)*fz)*fx;return Math.exp(-(+p.psi)*v/1.6)});
      S.clear();red.forEach((r,i)=>S.path(r.Z,{color:C.red,width:2,opacity:.6,h:.075+.001*i,i}));cur().forEach((Z,i)=>S.path(Z,{color:C.ink,width:4,h:.1+.001*i,i:i*3+1}));if(pend){pend=false;target=Math.max(0,Math.min(TOP,bestPsi(cur())))}},
    frame(dt){tick(dt);ph+=dt*4.5;if(ph>28)ph=0;const n=Math.floor(tn/28);tn+=dt*4.5;const a=S.pos(cur()[n%cur().length],ph,(n%cur().length)*3+1),b=S.pos(red[n%N].Z,ph,n%N);her.position.set(a[0],.08,a[1]);me.position.set(b[0],.06,b[1])},
    live(){const f=v=>v.toFixed(2);return{big:[[f(l.C),'closeness of the demonstrations'],[f(l.model),'closeness the model expects'],[(l.g>=0?'+':'−')+f(Math.abs(l.g)),'slope: model minus demonstrations',Math.abs(l.g)>.15],[f(l.L),'mean log-likelihood']],
      tex:String.raw`\mathcal L(\psi)=\frac1N\sum_i r_\psi(\tau_i)-\log Z=${f(l.r)}${l.logZ<0?'+':'-'}${f(Math.abs(l.logZ))}=${f(l.L)}`,note:''}},
    plotLabel:'Mean log-likelihood of the demonstrations against psi',
    plot(svg){const y=curve.map(c=>c[1]),m=Math.max(...y),lo=Math.max(Math.min(...y),m-18);chart(svg,{x:[0,TOP],y:[lo,m+.4],xl:'ψ',yl:'mean log-likelihood of the demonstrations',mark:+p.psi,series:[{pts:curve.filter(c=>c[1]>=lo),color:'var(--red)',label:'L(ψ)'}]})}}}
likelihoodDemo.view={eye:[.7,3.6,2.9],look:[0,0,.08]};
