// Clip 4: reuse 100 old runs for a new policy. One column per old run, as tall as its share of the total importance weight.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';
import {RUNS,batch,curve,useful,fraction} from './l5-weights.sim.js';
const NAME={all:'\\prod_{t=1}^{T}',upto:'\\prod_{t\'=1}^{t}',one:''};
export default function weightsDemo(st,ui){
  const floor=st.mesh(new THREE.BoxGeometry(6.6,.08,6.6),C.table,[0,-.05,-.9]);floor.castShadow=false;
  const G=tiles(st,{nx:10,nz:10,size:.4,gap:.07}),bells=st.group(),BZ=-3.3,X=a=>a*.8;
  st.line([[-3,.0,BZ],[3,.0,BZ]],{width:3});st.label('100 old runs',[-1.6,.05,2.25]);const lo=st.label('old policy',[0,0,BZ]),ln=st.label('new policy',[0,0,BZ]);st.label('one step’s action →',[2.35,.02,BZ+.3]);const top=st.label('',[0,0,0]); // last, so this one moves if two labels meet
  const bell=(m,color,op)=>{const s=new THREE.Shape();s.moveTo(-3.2,0);for(let i=0;i<=100;i++){const x=-3.2+6.4*i/100;s.lineTo(x,1.25*Math.exp(-((x/.8-m)**2)/2))}s.lineTo(3.2,0);const q=new THREE.Mesh(new THREE.ShapeGeometry(s),new THREE.MeshBasicMaterial({color,transparent:true,opacity:op,side:THREE.DoubleSide,depthWrite:false}));q.position.z=BZ;return q};
  let seed=8,B=null,E=null,big=0,ed=null,H=new Array(RUNS).fill(.02),goal=H.slice();
  const order=Array.from({length:RUNS},(_,i)=>(i*37+11)%RUNS); // spread neighbours out
  return{
    controls:[{id:'mode',type:'choice',label:'Which ratios to multiply',value:'all',options:[['all','Whole run'],['upto','Up to step t'],['one','Only step t']]},{id:'d',label:'Shift of the new policy, in σ',min:0,max:1,step:.05,value:.5,fmt:v=>(+v).toFixed(2)},{id:'T',label:'Steps per run, T',min:1,max:40,step:1,value:1},{id:'again',type:'button',go:1,label:'New batch of old runs',run:()=>{seed++;ui.set({seed})}}],
    steps:[
      {text:'You recorded 100 runs with the old policy (black curve). After an update the policy has shifted a little (red). To reuse a run, weight it by how much more likely the new policy makes its actions. Each column is one run. Its height is its share of the weight. With 1-step runs, 100 are still worth about 80.',set:{mode:'all',d:.5,T:1},run:()=>seed=8},
      {text:'Same small shift, but each run now has 20 steps. The weight of a run is 20 ratios multiplied together. Most products shrink to almost nothing and a few get huge. One run now holds about a third of the weight, and 100 runs are worth only about 10.',set:{mode:'all',d:.5,T:20},run:()=>seed=8},
      {text:'Drag <b>T</b> slowly from 1 to 40. The chart shows how many runs the batch is really worth. The dashed curve is the formula for large batches, $e^{-Td^2}$. It shrinks by the same factor with every extra step: that is "exponential in $T$" on the slide.',set:{mode:'all',d:.3,T:10},run:()=>seed=8},
      {text:'Use causality. The action at step $t$ only needs the ratios up to $t$, because later actions cannot change how you got there. Early steps now keep healthy weights, so the batch is worth about 25 runs instead of 10. Late steps are still bad.',set:{mode:'upto',d:.5,T:20},run:()=>seed=8},
      {text:'Keep only the ratio of step $t$ itself. Now $T$ does not matter: 78 of 100 for any length. The price is that this ignores how the new policy changes which <i>states</i> you visit. That is only safe while the two policies are close.',set:{mode:'one',d:.5,T:20},run:()=>seed=8},
      {text:'Your turn. Runs of 40 steps, exact whole-run weights. How small must the shift be so that 100 old runs are still worth at least 50?',set:{mode:'all',d:.5,T:40},run:()=>seed=21}],
    update(p){const d=+p.d,T=+p.T;B=batch(d,T,p.mode,rng(seed));if(ed!==d){ed=d;E=curve(d,rng(12))}
      big=Math.max(...B.share);const at=B.share.indexOf(big);goal=B.share.map(s=>Math.min(2.7,.012+s*6));
      B.share.forEach((s,i)=>G.all[order[i]].set({color:ramp(Math.min(1,s/.06))}));const q=G.all[order[at]];top.pos.set(q.x,goal[at]+.18,q.z);top.text(Math.round(100*big)+'% of all the weight');top.on=big>.1;
      bells.wipe();bells.add(bell(0,C.ink,.3),bell(d,C.red,.5));lo.pos.set(-1.0,1.15,BZ);ln.pos.set(X(d)+1.0,1.15,BZ)},
    frame(dt){let k=1-Math.exp(-dt*9);for(let i=0;i<RUNS;i++){H[i]+=(goal[i]-H[i])*k;G.all[order[i]].set({h:H[i]})}},
    live(p){const d=+p.d,T=+p.T,u=useful(E,T,p.mode),w=p.mode==='one'?1:T;
      return{big:[[u.toFixed(0),'runs that 100 old runs are worth',u<20],[(100*big).toFixed(0)+'%','of the weight sits on one run',big>.2],[(100*fraction(d,w)).toFixed(fraction(d,w)<.095?1:0)+'%',p.mode==='upto'?'useful share at the last step, for very large batches':'useful share for very large batches']],
        tex:String.raw`\begin{aligned}w&=${NAME[p.mode]}\frac{\pi_{\theta'}(a_t|s_t)}{\pi_\theta(a_t|s_t)}\qquad \mathbb E_{\text{old}}[w]=1\\\mathbb E_{\text{old}}[w^2]&=e^{${p.mode==='one'?'':p.mode==='upto'?'t\\,':'T'}d^2}${p.mode==='upto'?String.raw`\;\text{ up to }\;`:'='}e^{${w}\cdot${d.toFixed(2)}^2}=${Math.exp(w*d*d)>=1e4?'\\text{over }10{,}000':Math.exp(w*d*d).toFixed(Math.exp(w*d*d)<10?2:0)}\end{aligned}`,
        note:p.mode==='all'&&T===40&&d>0&&u>=50?`Solved: a shift of ${d.toFixed(2)}σ per step. That is a tiny policy change, and it still costs you ${Math.round(100-u)} of the 100 runs.`:''}},
    plotLabel:'How many runs 100 old runs are worth, against the steps per run',
    plot(svg,p){const pts=m=>E.map((_,i)=>[i+1,useful(E,i+1,m)]);chart(svg,{x:[1,40],y:[0,100],xl:'steps per run, T',yl:'worth, out of 100 runs',mark:+p.T,series:[{pts:pts('one'),color:'light-dark(#8a7400,#e0bf2e)',label:'only step t'},{pts:pts('upto'),color:'currentColor',label:'up to step t'},{pts:pts('all'),color:'var(--red)',label:'whole run'},{pts:E.map((_,i)=>[i+1,100*fraction(+p.d,i+1)]),color:'var(--red)',label:'formula',dash:1}]})}}}
weightsDemo.view={eye:[2.6,4.7,6.6],look:[.05,.35,-.75]};
