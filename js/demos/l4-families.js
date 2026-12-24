// Lecture 4, clip 4: four families learn the same grid. What does each one store, and what survives when the goal moves?
import {C,rng,chart} from '../stage.js';import {ball} from '../kit.js';import * as G from './l4-grid.sim.js';import {gridView} from './l4-gridview.js';
const SLIP=.1,ORDER=['pg','q','ac','mb'],NAME={pg:'Policy gradient',q:'Value-based',ac:'Actor-critic',mb:'Model-based'},COL={pg:'currentColor',q:'#b08a00',ac:'#7a7f7c',mb:'var(--red)'};
const STORE={pg:'only the policy (arrows)',q:'only Q (heights). The policy is argmax Q',ac:'the policy (arrows) and its V (heights)',mb:'where moves lead (dark links), then plans'};
export default function families(st,ui){
  const V=gridView(st),me=ball(st,[0,0,0],{color:C.red,r:.075}),ls=st.label('start',[0,0,0]);let M=G.MAP,L={},log={},mark={},todo=0,path=[],ph=0,u=rng(5);
  const fresh=()=>{M=G.MAP;L={};log={};mark={};for(const k of ORDER){L[k]=G.FAMILIES[k](rng({pg:3,q:7,ac:3,mb:9}[k]));log[k]=[[0,G.success(M,SLIP,G.TMAX,L[k].policy())]]}todo=0};
  const round=k=>{L[k].round(M,SLIP);log[k].push([L[k].n,G.success(M,SLIP,G.TMAX,L[k].policy())])};
  const train=(k,n)=>{const e=L[k].n+n;while(L[k].n<e)round(k)};
  const move=()=>{M=M===G.MAP?G.MOVED:G.MAP;for(const k of ORDER){L[k].moved?.(M);mark[k]=L[k].n;log[k].push([L[k].n,G.success(M,SLIP,G.TMAX,L[k].policy())])}};
  const stored=k=>{const f=L[k];if(k==='pg')return null;if(k==='ac')return f.V;const v=new Float64Array(G.NS);for(let s=0;s<G.NS;s++)v[s]=Math.max(f.Q[s*4],f.Q[s*4+1],f.Q[s*4+2],f.Q[s*4+3]);return v};
  const links=f=>s=>{const o={};let z=0;for(let a=0;a<4;a++)for(let j=0;j<G.NS;j++){const c=f.C[(s*4+a)*G.NS+j];if(c){o[j]=Math.max(o[j]??0,Math.min(1,c/8))}}return Object.entries(o).map(([j,w])=>[+j,w])};
  const roll=k=>{const pi=L[k].policy();let s=G.START;path=[s];for(let t=0;t<G.TMAX&&!G.ends(M[s]);t++){const w=pi(t,s);let r=u(),a=0;while(a<3&&(r-=w[a])>=0)a++;s=G.step(M,s,a,SLIP,u);path.push(s)}ph=0};
  fresh();const later=f=>{fresh();f?.()};
  return{
    controls:[{id:'k',type:'choice',label:'Family',value:'pg',options:ORDER.map(k=>[k,NAME[k]])},{id:'go',type:'button',label:'Run 10 episodes',go:1,run:()=>{train(ui.p.k,10);ui.set({})}},{id:'hu',type:'button',label:'Run 250 episodes',run:()=>{train(ui.p.k,250);ui.set({})}},{id:'mv',type:'button',label:'Move the goal',run:()=>{move();ui.set({})}}],
    steps:[
      {text:'Policy gradient stores one thing: the policy (arrows). It plays 10 episodes, then makes the moves of the better ones more likely. 10 episodes do little. Press <b>Run 250 episodes</b>.',set:{k:'pg'},run:()=>later(()=>train('pg',10))},
      {text:'Value-based: it learns Q, the heights. There is no separate policy, it just takes the highest Q. It reuses all old data, so 40 episodes are enough here.',set:{k:'q'},run:()=>later(()=>train('q',40))},
      {text:'Actor-critic stores both: V (heights) tells the policy (arrows) which moves went better than expected. It needs about half the episodes of policy gradient here. This is after 100.',set:{k:'ac'},run:()=>later(()=>train('ac',100))},
      {text:'Model-based: it learns where each move leads (dark links) and plans in that model. The heights come from the plan. 20 episodes.',set:{k:'mb'},run:()=>later(()=>train('mb',20))},
      {text:'All four are trained, and then the goal moves. The model still knows how moves work, so it plans again without any new data. The others stored answers for the old goal. Switch between the families.',set:{k:'mb'},run:()=>later(()=>{train('mb',60);train('q',60);train('ac',300);train('pg',300);move()})},
      {text:'Your turn. How many new episodes does each family need to get back above 85%? Two of them need far more than the first time. Look at their arrows right after the move and say why.',set:{k:'q'},run:()=>later(()=>{train('mb',60);train('q',60);train('ac',300);train('pg',300);move()})}],
    update(p){const k=p.k,f=L[k],pi=f.policy();V.set({M,V:stored(k),pi:s=>pi(0,s),link:k==='mb'?links(f):null});roll(k);const q=V.xyz(G.START);ls.pos.set(q[0]-.5,q[1],q[2]+.1)},
    frame(dt,t,p){ph+=dt*2.6;const n=path.length;if(ph>n+2)roll(p.k);const k=Math.min(n-1,Math.floor(ph)),f=ph-Math.floor(ph),a=V.xyz(path[k]),b=V.xyz(path[Math.min(n-1,k+1)]),e=k<n-1?f*f*(3-2*f):0;me.position.set(a[0]+(b[0]-a[0])*e,a[1]+(b[1]-a[1])*e+.09+.1*Math.sin(Math.PI*e),a[2]+(b[2]-a[2])*e)},
    live(p){const f=L[p.k],s=log[p.k].at(-1)[1];return{big:[[f.n,'episodes played'],[Math.round(s*100)+'%','reach the goal',s<.5],[mark[p.k]!=null?f.n-mark[p.k]:'–','new episodes since the goal moved']],
      tex:{pg:String.raw`\theta\leftarrow\theta+\alpha\,\nabla_\theta\, E\Big[\sum_t r(s_t,a_t)\Big]`,q:String.raw`\text{fit }Q(s,a),\qquad \pi(s)=\arg\max_a Q(s,a)`,ac:String.raw`\text{fit }V(s),\qquad \theta\leftarrow\theta+\alpha\,\nabla_\theta\,E\big[Q(s_t,a_t)\big]`,mb:String.raw`\text{fit }p(s_{t+1}\mid s_t,a_t),\qquad\text{then plan with it}`}[p.k],note:`${NAME[p.k]} stores ${STORE[p.k]}.`}},
    plotLabel:'Chance to reach the goal against episodes played, for each family',
    plot(svg,p){const m=Math.max(40,...ORDER.map(k=>log[k].at(-1)[0]));chart(svg,{x:[0,m],y:[0,1],xl:'episodes played',yl:'chance to reach the goal',mark:mark[p.k],series:ORDER.filter(k=>log[k].length>1).map(k=>({pts:log[k],color:COL[k],label:NAME[k]}))})}}}
families.view={eye:[.6,4.4,3.7],look:[0,.12,.1]};
