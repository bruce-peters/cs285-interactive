// Lecture 15, clip 2: score a new policy from 100 runs of the old one, four ways.
import {C,rng,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import * as S from './l15-weights.sim.js';
const KINDS=['traj','step','dr','marg'],NAME={traj:'whole run',step:'per decision',dr:'doubly robust',marg:'state weights'},big=x=>x>=1e4?Math.round(x).toLocaleString('en-US'):x>=100?Math.round(x)+'':x.toFixed(1),HU=.2,CAP=8;
export default function weights(st){
  const G=tiles(st,{nx:10,nz:10,size:.36,gap:.04}),E=1.95,sq=y=>[[-E,y,-E],[E,y,-E],[E,y,E],[-E,y,E],[-E,y,-E]],truth=st.line(sq(0),{color:0xb59400,width:4}),est=st.line(sq(0),{color:C.red,width:4});truth.position.y=HU;
  const lt=st.label('truth',[-E,HU,E]),le=st.label('estimate',[E,0,E]);st.label('100 logged runs, one tile each',[-.2,0,E+.25]);
  const D=S.logs(100,40,rng(7));let r;const memo=new Map(),ch=(p,b)=>{const k=p+'|'+b;if(!memo.has(k)){const o={};for(const q of KINDS)o[q]=[];for(let T=1;T<=40;T++){const J=S.values(p,T).V[0][0],G=S.guess(p,T,b),W=S.marginal(p,T);for(const q of KINDS)o[q].push([T,S.spread(q,p,T,G,W).sd/10/J*100])}if(memo.size>30)memo.clear();memo.set(k,o)}return memo.get(k)};
  return{
    controls:[{id:'kind',type:'choice',label:'How to weigh the logged runs',value:'traj',options:[['traj','Whole run'],['step','Per decision'],['dr','Doubly robust'],['marg','State weights']]},{id:'T',label:'Picks in a run, T',min:1,max:40,step:1,value:5},{id:'p',label:'New policy goes fast, share of picks',min:.5,max:.9,step:.05,value:.8,fmt:v=>Math.round(v*100)+'%'},{id:'b',label:'Error in the learned Q (doubly robust only)',min:0,max:1,step:.1,value:.3,fmt:v=>Math.round(v*100)+'%'}],
    steps:[
      {text:'An arm picks parts, slow or fast. Fast picks earn more and jam the bin more often. The old policy flipped a coin each time. We have 100 of its runs and ask what a policy that goes fast 80% of the time would earn. Start with runs of one pick.',set:{kind:'traj',T:1,p:.8,b:.3}},
      {text:'Now 5 picks per run. Tile height is what one run says the new policy earns. The gold frame marks the truth. A run that happened to act like the new policy counts for more. The average (red frame) is not far off.',set:{kind:'traj',T:5,p:.8,b:.3}},
      {text:'Now 20 picks per run. The weight is a product of 20 ratios. A few lucky runs shoot up and the rest say about 0. You paid for 100 runs and use about one.',set:{kind:'traj',T:20,p:.8,b:.3}},
      {text:'Per decision: a reward only needs the ratios of the picks before it, not after. The error at 20 picks drops from about 230% to 55%. But look at the chart: it still grows exponentially with $T$.',set:{kind:'step',T:20,p:.8,b:.3}},
      {text:'State weights ask how often the new policy is <i>in</i> each situation, and the product is gone. Here we computed them from the known station. In real life they must be learned, and that is the hard part.',set:{kind:'marg',T:20,p:.8,b:.3}},
      {text:'Your turn. Use doubly robust at $T=20$. How wrong may the learned $Q$ be before it is no better than per decision? Then ask the easier question: move the new policy toward 50%.',set:{kind:'dr',T:20,p:.8,b:.3}}],
    update(p){const T=+p.T,q=+p.p,J=S.values(q,T).V[0][0],Gs=S.guess(q,T,+p.b),W=S.marginal(q,T),runs=D.map(R=>R.slice(0,T)),x=runs.map(R=>S.single(p.kind,R,q,T,Gs,W)/J),w=runs.map(R=>R.reduce((a,[,b])=>a*S.rho(q,b),1)),s=w.reduce((a,b)=>a+b);
      r={J,mean:x.reduce((a,b)=>a+b)/100*J,sd:S.spread(p.kind,q,T,Gs,W).sd/10/J,ess:s*s/w.reduce((a,b)=>a+b*b,0),W};
      G.all.forEach((t,i)=>{const h=Math.max(.02,Math.min(CAP,x[i]));t.set({h:h*HU,color:ramp(Math.min(1,Math.max(0,h-1)/4),C.red,0xf4f4f1),text:x[i]>=2.5?x[i].toFixed(x[i]<10?1:0)+'x':'',ink:h>3?'#fff':'#111'})});est.position.y=le.pos.y=Math.min(CAP,Math.max(0,r.mean/r.J))*HU;est.material.color.setHex(C.red)},
    live(p){const T=+p.T,a=(+p.p/.5).toFixed(1),e=r.sd*100;return{big:[[r.mean.toFixed(1),'estimate from these 100 runs',Math.abs(r.mean/r.J-1)>.2],[r.J.toFixed(1),'truth'],[e>=1000?'over 1,000%':e.toFixed(0)+'%','typical error with 100 runs',e>20],...(p.kind==='traj'?[[r.ess.toFixed(0),'runs that really count',r.ess<20]]:[])],
      tex:{traj:String.raw`\hat J=\tfrac1{100}\sum_i\Big(\prod_{t}\tfrac{\pi_\theta(a_t\mid s_t)}{\pi_\beta(a_t\mid s_t)}\Big)\sum_t r_t\qquad\text{largest weight: }${a}^{${T}}=${big((+p.p/.5)**T)}`,
        step:String.raw`\hat J=\tfrac1{100}\sum_i\sum_{t}\Big(\prod_{t'\le t}\tfrac{\pi_\theta}{\pi_\beta}\Big)r_t\qquad\text{largest weight: }${a}\text{ at pick 1},\ ${big((+p.p/.5)**T)}\text{ at pick }${T}`,
        dr:String.raw`\bar V_t=\hat V(s_t)+\rho_t\big(r_t+\bar V_{t+1}-\hat Q(s_t,a_t)\big)\qquad\hat Q\text{ is off by }${Math.round(p.b*100)}\%`,
        marg:String.raw`\hat J=\tfrac1{100}\sum_i\sum_t w(s_t,a_t)\,r_t\qquad w(\text{tidy, fast})=${r.W[0][1].toFixed(2)},\ w(\text{tidy, slow})=${r.W[0][0].toFixed(2)}`}[p.kind]}},
    plotLabel:'Typical error with 100 runs, by run length',
    plot(svg,p){const o=ch(+p.p,+p.b),clip=a=>{const i=a.findIndex(x=>x[1]>100);return i<0?a:a.slice(0,i+1).map(x=>[x[0],Math.min(100,x[1])])};chart(svg,{x:[1,40],y:[0,100],xl:'picks in a run, T',yl:'typical error, %',mark:+p.T,series:KINDS.map(k=>({pts:clip(o[k]),label:NAME[k],color:k===p.kind?'var(--red)':'currentColor',dash:k!==p.kind}))})}}}
weights.view={eye:[3,4.1,4.5],look:[0,.2,.12]};
