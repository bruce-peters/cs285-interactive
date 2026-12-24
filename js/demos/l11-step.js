// Lecture 11, 2026 part. How far may the policy move on a learned model before the model is tried in the real world again?
import {C,Arm,chart,rng} from '../stage.js';import {board} from './l11-view.js';
import {GRID,ROUNDS,SD,truth,reach,rounds,EDGE,real} from './l11-step.sim.js';
export default function step(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;const b=board(st,{x:[-1,1],y:[-.25,1.25]}),model=st.group(),dots=st.group(),pol=st.group();b.line(GRID.map(x=>[x,truth(x)]),{color:C.ink,width:3.5,opacity:.55});
  st.label('slow',[-1.6,.02,1.38]);st.label('fast',[1.6,.02,1.38]);st.label('higher score',[-1.35,.02,-1.28]);st.label('faster than this, the part tips over',[b.X(.52),.02,b.Z(1.12)]);const lim=st.label('yellow bar: allowed step',[0,.02,1.38]);
  let cur=null,R=null,i=0,seed=1,best=Math.max(...GRID.map(real)),avg=null,key='';
  const opts=()=>({rule:cur.rule,eps:cur.eps,lam:cur.lam});
  function calc(){R=rounds(opts(),ROUNDS,rng(seed));const k=[cur.rule,cur.rule==='trust'?cur.eps:0,cur.rule==='doubt'?cur.lam:0].join();if(k!==key){key=k;avg=Array(ROUNDS+1).fill(0);let c=0;for(let s=1;s<=20;s++)rounds(opts(),ROUNDS,rng(s)).forEach((q,j)=>{avg[j]+=q.real/20;if(j&&q.real<.3)c++});avg.tips=c/20}}
  function draw(){const q=R[i],M=q.M;model.wipe();dots.wipe();pol.wipe();b.line(GRID.map((x,j)=>[x,M[j][0]]),{color:C.red,width:4,parent:model,y:.03});for(const s of[-2,2])b.line(GRID.map((x,j)=>[x,M[j][0]+s*M[j][1]]),{color:C.red,width:1.5,opacity:.55,parent:model,y:.025});
    q.D.forEach(([x,y],j)=>b.dot(x,y,{parent:dots,r:.026,color:j>=q.D.length-8&&i?C.yellow:C.ink}));st.line(GRID.filter(x=>Math.abs(x-q.at)<3*SD).map(x=>b.at(x,-.25+.3*Math.exp(-((x-q.at)**2)/(2*SD*SD)),.03)),{color:C.red,width:4,parent:pol});
    lim.on=cur.rule==='trust';if(lim.on){const r=reach(cur.eps),l=Math.max(-1,q.at-r),h=Math.min(1,q.at+r);st.line([b.at(l,-.12,.035),b.at(h,-.12,.035)],{color:C.yellow,width:6,parent:pol})}
    const z=Math.max(-.2,q.real);arm.play([b.at(q.at-SD,truth(q.at-SD),.08),b.at(q.at,truth(q.at),.08),b.at(Math.min(1,q.at+SD),truth(Math.min(1,q.at+SD)),.08)],{pause:.8})}
  return{
    controls:[{id:'rule',type:'choice',label:'How far may the policy move',value:'free',options:[['free','Anywhere'],['trust','Trust region'],['doubt','Pay for doubt']]},{id:'eps',label:'Trust region ε',min:.25,max:8,step:.25,value:1,fmt:v=>v.toFixed(2)},{id:'lam',label:'Price of doubt λ',min:0,max:4,step:.25,value:1,fmt:v=>v.toFixed(2)},
      {id:'go',type:'button',go:1,label:'Next round',disabled:()=>i>=ROUNDS,run:()=>{i=Math.min(ROUNDS,i+1);draw()}}],
    steps:[
      {text:'The arm slides a part to its place. Faster scores higher, until the part tips over. The grey line is the truth. The policy is the small red bell at the bottom: it tries speeds close to its center. Eight tries (black) gave a model, the thick red line, with its two-std band.',set:{rule:'free',eps:1,lam:1},run:()=>{i=0;seed=1}},
      {text:'Press <b>Next round</b>. The policy may go anywhere, so it goes where the model promises the most: far to the right, where the model has no data and just continues its slope. In the real world the part tips over. The new tries are yellow.',set:{rule:'free',eps:1,lam:1},run:()=>{i=0;seed=1}},
      {text:'With a <b>trust region</b> the new policy must stay close to the one that made the data: $D_{KL}(\\pi_f\\|\\pi_\\beta)\\le\\varepsilon$. The yellow bar is the allowed step. Press <b>Next round</b> eight times. It climbs, looks, and climbs again.',set:{rule:'trust',eps:1,lam:1},run:()=>{i=0;seed=1}},
      {text:'A tiny step is safe and slow. With $\\varepsilon=0.25$ the policy is still far from the top after twelve rounds. In the chart, compare with the large step $\\varepsilon=4$, which climbs in four rounds and tips parts over more often.',set:{rule:'trust',eps:.25,lam:1},run:()=>{i=ROUNDS;seed=1}},
      {text:'Another way: <b>pay for doubt</b>. The planner maximizes the mean minus $\\lambda$ times the spread of the model. No fixed limit is needed. Steps are large where the model is sure and small where it is not.',set:{rule:'doubt',eps:1,lam:1},run:()=>{i=0;seed=1}},
      {text:'Your turn. Find a setting that averages at least 0.60 over the rounds with fewer than 0.2 tipped rounds. The two numbers on the right are averages over 20 repeats.',set:{rule:'trust',eps:.5,lam:1},run:()=>{i=ROUNDS;seed=1}}],
    update(p,ch){const old=cur;cur=p;if(ch&&!('rule'in ch&&'eps'in ch))i=Math.max(1,i);calc();draw()},
    frame(dt){arm.drive(dt)},
    live(p){const q=R[i],m=avg.slice(1).reduce((a,v)=>a+v,0)/ROUNDS,k=i?(q.at-R[i-1].at)**2/(2*SD*SD):0;return{big:[[`${i} of ${ROUNDS}`,'rounds done'],[q.real.toFixed(2),`real score now (best ${best.toFixed(2)})`,q.real<.3],[m.toFixed(2),'average score over all rounds'],[avg.tips.toFixed(2),'rounds with tipped parts, per run',avg.tips>=.2]],
      tex:p.rule==='doubt'?String.raw`\max_\pi\ E_\pi\big[\hat r(a)-${p.lam}\,u(a)\big]\qquad\text{last move: }D_{KL}=${k.toFixed(2)}`:p.rule==='trust'?String.raw`\max_\pi\ E_\pi[\hat r(a)]\ \text{ with }D_{KL}(\pi_f\|\pi_\beta)=${k.toFixed(2)}\le${p.eps}`:String.raw`\max_\pi\ E_\pi[\hat r(a)]\qquad\text{last move: }D_{KL}(\pi_f\|\pi_\beta)=${k.toFixed(2)}`,
      note:i&&q.said!=null?`The model promised ${q.said.toFixed(2)} for this policy.`:''}},
    plotLabel:'Average real score after each round',
    plot(svg,p){chart(svg,{x:[0,ROUNDS],y:[0,.8],xl:'round',yl:'real score (average of 20 repeats)',mark:i,series:[{pts:avg.map((v,j)=>[j,v]),color:'var(--red)',label:'this setting'},{pts:[[0,best],[ROUNDS,best]],color:'currentColor',label:'best possible',dash:1}]})}}}
step.view={eye:[0,5.9,4.1],look:[0,.1,-.25]};
