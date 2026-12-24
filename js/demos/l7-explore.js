// Clip 3: online Q-learning with three ways to pick the action. A small prize nearby traps a policy that never tries anything else.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,bars,ball,ramp} from '../kit.js';import {head,wide} from './l6-pick.js';
import {NX,NZ,PRIZE,MOVES,G,START,rule,Learner} from './l7-explore.sim.js';
const NM=['right','left','back','front'],f=v=>v.toFixed(2);
export default function explore(st,ui){
  wide(st);
  const T=tiles(st,{nx:NX,nz:NZ,size:.56}),H=T.all.map(()=>head(st,T.group,C.red,.06)),me=ball(st,[0,0,0],{color:C.ink,r:.1}),B=bars(st,{n:4,x:[2.35,3.75],z:.35,width:.72,depth:.28,height:.95,color:C.red});T.group.position.x=-.75;
  NM.forEach((n,a)=>st.label(n,[B.x(a),-.08,.72]));st.label('chance of each move here',[3.05,1.2,.35]);
  let L,todo=0,runs=[],acc=0,k=0,rate=0;const reset=(s=1)=>{L=new Learner(rng(s));todo=0;runs=[];acc=0;hist=[]};let hist=[];reset();
  const x=p=>p.k==='eps'?+p.e:+p.t;
  const one=p=>{const t0=L.t,r=L.go(p.k,x(p),+p.a);acc+=r.r;if(L.t===0){runs.push(acc);acc=0;if(runs.length%5===0)hist.push([L.steps,mean()])}};
  const mean=()=>{const r=runs.slice(-60);return r.length?r.reduce((a,b)=>a+b,0)/r.length:null};
  const draw=p=>{T.all.forEach((c,s)=>{const e=PRIZE[s],h=H[s];if(e!=null){h.visible=false;return void c.set({color:ramp(e===1?1:.35),h:e===1?.14:.08,text:e===1?'1.0':'0.2'})}
      const q=L.Q[s],m=Math.max(...q);c.set({color:L.N[s]?ramp(m):[.62,.63,.62],h:.04,text:L.N[s]?f(m).replace('0.','.')+'\u200b':''});h.visible=m>0;if(m>0)h.put(c.x,.06,c.z,MOVES[q.indexOf(m)],.24)});
    const c=T.all[L.s];me.position.set(c.x-.17-.75,c.h+.1,c.z-.15);B.set(rule[p.k](L.Q[L.s],x(p)))};
  return{
    controls:[{id:'k',type:'choice',label:'How to pick the action',value:'greedy',options:[['greedy','Greedy'],['eps','ε-greedy'],['boltz','Boltzmann']]},{id:'st',type:'button',label:'One step',run(){one(ui.p);draw(ui.p)}},{id:'go',type:'button',go:true,label:'Run 2,000 steps',run(){todo+=2000}},{id:'new',type:'button',label:'Start over',run(){reset(++seed);draw(ui.p)}},
      {id:'e',label:'ε, for ε-greedy',min:0,max:1,step:.05,value:.3,fmt:f},{id:'t',label:'Temperature, for Boltzmann',min:.01,max:1,step:.01,value:.1,fmt:f},{id:'a',label:'Step size α',min:.05,max:1,step:.05,value:.3,fmt:f}],
    steps:[
      {text:'The ball starts between a small prize (0.2, two moves left) and the tray (1.0, four moves right). Tiles show $\\max_a Q$, grey tiles were never visited. Press One step a few times. Every step gives one transition and one small update.',run(){reset(seed=1)},set:{k:'greedy',e:.3,t:.1,a:.3}},
      {text:'Greedy, 4,000 steps. It stumbled on the small prize first. From then on that is the only move with $Q>0$, so it is always the argmax. It never learns that the tray exists.',run(){reset(seed=1);todo=4000},set:{k:'greedy',e:.3,t:.1,a:.3}},
      {text:'$\\epsilon$-greedy with $\\epsilon=0.5$: half of the moves are the best one, the other half is one of the other three. It finds the tray and the red heads turn around. But look at the black line in the chart: half of its moves are still wasted.',run(){reset(seed=1);todo=4000},set:{k:'eps',e:.5,t:.1,a:.3}},
      {text:'Boltzmann picks each move with chance proportional to $\\exp(Q/T)$. Early on all $Q$ are 0 and it tries everything. As one $Q$ pulls ahead it is picked more. A move that is nearly as good still gets tried, a clearly bad one hardly ever.',run(){reset(seed=1);todo=4000},set:{k:'boltz',e:.5,t:.1,a:.3}},
      {text:'The temperature has to fit the size of the rewards. With $T=0.01$ a lead of 0.1 in $Q$ already makes a move about 20,000 times as likely, and Boltzmann gets stuck just like greedy.',run(){reset(seed=1);todo=4000},set:{k:'boltz',e:.5,t:.01,a:.3}},
      {text:'Your turn, with ε-greedy only. Get it to learn the way to the tray and then earn more than 0.95 per run. You may change ε halfway. Which value first, and which later?',run(){reset(seed=2)},set:{k:'eps',e:.2,t:.1,a:.3}}],
    update(p){draw(p)},
    frame(dt,t,p){if(!todo)return;const n=Math.min(todo,Math.max(1,Math.round(1600*Math.min(dt,.05))));for(let i=0;i<n;i++)one(p);todo-=n;draw(p);if(!todo||++k%6===0)ui.refresh()},
    live(p){const l=L.last,m=mean(),g=L.greedy();return{big:[[g.r?g.r.toFixed(1):'nothing yet','what the argmax policy earns',g.r===.2],[m==null?'no runs yet':f(m),'earned per run while exploring'],[L.found.big+' / '+L.found.small,'runs that ended at the tray / small prize'],[L.steps.toLocaleString(),'steps']],
      tex:l?String.raw`Q(s,\text{${NM[l.a]}})\leftarrow ${f(l.old)}+${f(+p.a)}\big(\,${l.r}+0.95\cdot ${f(l.mx)}-${f(l.old)}\big)=${f(l.now)}`:String.raw`Q(s,a)\leftarrow Q(s,a)+\alpha\big(r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big)`}},
    plotLabel:'Reward per run while exploring, against steps',
    plot(svg){const X=Math.max(4000,L.steps);chart(svg,{x:[0,X],y:[0,1],xl:'steps',yl:'reward per run while exploring',series:[{pts:hist.length?hist:[[0,0]],color:'currentColor',label:hist.length?'earned':''},{pts:[[0,1],[X,1]],color:'light-dark(#8a7400,#e0bf2e)',label:'tray',dash:1},{pts:[[0,.2],[X,.2]],color:'var(--red)',label:'small prize',dash:1}]})}}}
let seed=1;
explore.view={eye:[.62,4.4,3.6],look:[.6,.22,.05]};
