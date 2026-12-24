// Clip 2: how often to refresh the target network. Red = network being trained, yellow = saved copy that makes the targets.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';import {Run,W,T} from './l8-target.sim.js';
const Ns=[1,3,10,30,100,300,1000],H=.115,n=21,S=[...Array(n)].map((_,i)=>-1+2*i/(n-1)),name=r=>r.soft?`τ = ${+(1-1/r.N).toFixed(3)}`:`N = ${r.N}`;
export default function target(st,ui){
  const red=bars(st,{n,x:[-3,3],z:.7,depth:.34,color:C.red}),yel=bars(st,{n,x:[-3,3],z:-1.1,depth:.34,color:C.yellow}),floor=st.mesh(new THREE.BoxGeometry(6.4,.06,3.4),C.table,[0,-.04,-.2]);floor.castShadow=false;
  st.line(S.map((s,i)=>[red.x(i),H*W.V[i*2],.9]),{width:6});const lines=st.group();
  st.label('true value',[-3,H*11+.22,.95]);st.label('network φ',[2.75,.12,1.25]);st.label("saved copy φ'",[-3.5,.5,-1.3]);const ly=st.label('target y',[-1.7,2.4,.7]);
  let run=null,prev=null,seed=1,sig='',acc=0,t=0,shown=[...S].fill(0),old=[...S].fill(0);
  const fresh=p=>{if(run&&run.t>200)prev=run;run=new Run(rng,{N:Ns[+p.N],soft:p.how==='soft',lr:+p.lr,seed});for(let i=0;i<(st.paused?T:60);i++)run.step()};
  const fit=(a,b,k)=>a.map((v,i)=>v+(Math.max(0,Math.min(27,b[i]))-v)*k);
  return{
    controls:[{id:'how',type:'choice',label:'How the target is updated',value:'hard',options:[['hard','Copy every N steps'],['soft','Polyak: a little every step']]},{id:'again',type:'button',label:'Run again, new seed',run:()=>{seed++;fresh(cur)}},
      {id:'N',label:'N (Polyak uses τ = 1 − 1/N)',min:0,max:6,step:1,value:0,fmt:v=>Ns[v].toLocaleString()},{id:'lr',label:'Step size α',min:.01,max:.1,step:.01,value:.1,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:"Red bars: the network now, one bar per position on the rail. Yellow bars: the copy that makes the targets. With $N=1$ there is no real copy, so every step moves the target too. It gets close within about 100 steps, then keeps lurching. Watch the red line in the chart.",set:{how:'hard',N:0,lr:.1},run:()=>seed=1},
      {text:'Copy every 30 steps instead. Between copies the yellow bars hold still, and red just fits the thin yellow line: ordinary regression. Then the line jumps. It learns more slowly than before (grey), but the lurching is much smaller.',set:{how:'hard',N:3,lr:.1}},
      {text:'Copy every 300 steps. Very steady, and far too slow. Each copy lets the values look one more step ahead. 3,000 steps give 10 copies, so rewards more than about 10 moves away are still missing.',set:{how:'hard',N:5,lr:.1}},
      {text:"Polyak averaging: move the copy a little on every step, $\\phi'\\leftarrow\\tau\\phi'+(1-\\tau)\\phi$. With $\\tau=0.967$ the copy is always about 30 steps behind. The yellow bars glide, so the target never jumps.",set:{how:'soft',N:3,lr:.1}},
      {text:'The slide says $\\tau=0.999$ works well. In this toy it is much too slow, because training is only 3,000 steps long. The right lag depends on how many steps you can afford.',set:{how:'soft',N:6,lr:.1}},
      {text:'Your turn. Every change starts a new run, and the chart keeps the last one in grey. Find a setting whose average error ends under 1.0. Then try to keep $N=1$ and calm it with a smaller step size.',set:{how:'hard',N:0,lr:.1}}],
    update(p){cur=p;const s=[p.how,p.N,p.lr,seed].join();if(s!==sig){sig=s;fresh(p)}},
    frame(dt){if(!run)return;acc+=dt*600;while(acc>=1){acc--;if(run.t<T)run.step()}
      const k=st.paused?1:Math.min(1,dt*18);shown=fit(shown,S.map(s=>run.value(run.net,s)),k);old=fit(old,S.map(s=>run.value(run.old,s)),k);red.set(shown.map(v=>v*H));yel.set(old.map(v=>v*H));
      const g=S.map((s,i)=>[red.x(i),H*Math.max(0,Math.min(27,run.goal(s))),.7]);lines.wipe();st.line(g,{color:C.yellow,width:5,parent:lines});ly.pos.y=g[4][1]+.3;t+=dt;if(t>.3&&!st.paused){t=0;ui.refresh()}},
    live(p){const l=run.late(),N=run.N;return{big:[[l.avg.toFixed(1),'average error, last 1,000 steps',l.avg>1.5],[l.peak.toFixed(1),'worst error, last 1,000 steps',l.peak>4],[run.t.toLocaleString(),'gradient steps, stops at 3,000'],run.soft?[`${N}`,'steps, about how old the target is']:[run.copies.toLocaleString(),`copies made, last one ${run.since} steps ago`]],
      tex:String.raw`y=r+${W.gamma}\max_{a'}Q_{\phi'}(s',a'),\qquad `+(run.soft?String.raw`\phi'\leftarrow ${+(1-1/N).toFixed(3)}\,\phi'+${+(1/N).toFixed(3)}\,\phi`:String.raw`\phi'\leftarrow\phi\ \text{ every }${N}\text{ step${N>1?'s':''}}`)}},
    plotLabel:'Value error against gradient steps, this run and the one before',
    plot(svg){chart(svg,{x:[0,T],y:[0,20],xl:'gradient steps',yl:'value error',series:[...(prev?[{pts:prev.err,color:'light-dark(#8b8b86,#9a9a94)',label:'last: '+name(prev)}]:[]),{pts:run.err,color:'var(--red)',label:name(run)}]})}}}
let cur=null;
target.view={eye:[-2.2,4.4,7.6],look:[.1,.75,-.2]};
