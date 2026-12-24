// Guest talk 1: train a policy straight from "I liked this one better", and compare it with what a reward model plus RL would give.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';
import {K,SPEED,REF,LIKE,LREF,ask,table,step,softmax,best,stats,implicit,LR,sig} from './g1-dpo.sim.js';
export const BS=[5,2,1,.5,.2],NS=[20,200,2000,20000],TS=[0,1,3,10,30,100,300,1200];
const W=[-2.1,2.1],H=2.15,ZR=-.75,ZP=.25,INK='currentColor',GOLD='light-dark(#8a7400,#e0bf2e)';
export default function dpo(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(4.7,.05,2.6),0xc6caca,[0,-.025,-.1]);fl.castShadow=false;
  const back=bars(st,{n:K,x:W,z:ZR,depth:.2,height:H,color:C.ink}),pol=bars(st,{n:K,x:W,z:ZP,depth:.3,height:H,color:C.red,width:.62}),want=Array.from({length:K},(_,i)=>st.mesh(new THREE.BoxGeometry(.25,.028,.36),C.yellow,[pol.x(i),0,ZP]));
  back.set(REF);st.label('before training',[W[0]+.3,.72,ZR]);st.label('trained policy',[W[0]+.3,.36,ZP]);const lw=st.label('reward model + RL',[0,0,ZP]);
  for(const i of[0,3,7,11,14])st.label(SPEED(i).toFixed(1)+' m/s',[pol.x(i),.02,ZP+.55]);
  let p={},th=LREF,D=[],now=REF.slice(),goal=REF,key='',memo=new Map(),opt=REF,s={};
  const run=(n,b,w)=>{const k=[n,b,w].join();if(!memo.has(k)){const d=ask(n,rng(1)),c=table(d),o=[LREF];let t=LREF.slice(),i=0;for(const T of TS){for(;i<T;i++)t=step(t,c,b,LR(b),w);o.push(t)}o.shift();memo.set(k,{d,o});if(memo.size>24)memo.delete(memo.keys().next().value)}return memo.get(k)};
  return{
    controls:[{id:'b',label:'Weight of the KL, β',min:0,max:BS.length-1,step:1,value:2,fmt:v=>BS[v]},{id:'n',label:'Comparisons',min:0,max:NS.length-1,step:1,value:2,fmt:v=>NS[v].toLocaleString()},{id:'t',label:'Gradient steps',min:0,max:TS.length-1,step:1,value:0,fmt:v=>TS[v].toLocaleString()},{id:'w',type:'toggle',label:'Weight each pair by how wrong it is',value:true}],
    steps:[
      {text:'A robot hands over parts at one of 15 speeds. Black: how often the policy picks each one before training, mostly slow. Red: the policy we will train, still the same. A person compared 2,000 pairs of its handovers and picked the better one each time. They like about 0.8 m/s, but never say so.',set:{b:2,n:2,t:0,w:true}},
      {text:'Ten gradient steps on the DPO loss. Each step makes the preferred speed of a pair more likely and the other one less likely. The red bars move towards 0.8 m/s. No reward model was trained, and no RL was run.',set:{b:2,n:2,t:3,w:true}},
      {text:'1,200 steps. The yellow marks are the policy you would get from a perfect reward model and then RL with a KL penalty. The red bars land close to them. Both methods solve the same problem, and this one is a plain supervised loss.',set:{b:2,n:2,t:7,w:true}},
      {text:'Look at the chart below. The policy carries a reward inside: $\\beta\\log(\\pi_\\theta/\\pi_{ref})$. We never fitted a reward, yet the red line follows what the person really likes. It is roughest at the high speeds, which were hardly ever compared.',set:{b:2,n:2,t:7,w:true}},
      {text:'Now drop the factor that weights each pair by how wrong the model still is. Pairs that are already right keep pushing. Almost all probability ends on one speed. The paper reports the same kind of collapse for language models.',set:{b:2,n:2,t:7,w:false}},
      {text:'Your turn. Only 20 comparisons now. At $\\beta=0.2$ the policy does 89% of its handovers at one speed, on very thin evidence. Which $\\beta$ keeps that number below 50%? What does it cost in how much the person likes it?',set:{b:4,n:0,t:7,w:true}}],
    update(q){p=q;const b=BS[+q.b],r=run(NS[+q.n],b,!!q.w);D=r.d;th=r.o[+q.t];goal=softmax(th);opt=best(b);s=stats(goal);want.forEach((m,i)=>{m.position.y=opt[i]*H;m.visible=opt[i]>.004});const j=opt.indexOf(Math.max(...opt));lw.pos.set(pol.x(j)+.75,opt[j]*H+.22,ZP)},
    frame(dt){let m=0;now=now.map((v,i)=>{const d=goal[i]-v;m=Math.max(m,Math.abs(d));return v+d*Math.min(1,dt*7)});pol.set(now)},
    live(q){const b=BS[+q.b],f=v=>(Math.abs(v)<.005?0:v).toFixed(2),r=implicit(th,b),[w,l]=D[0],a=r[w]-r[l];
      return{big:[[f(s.like),'how much the person likes it (0 = before training)',s.like<-.01],[f(s.kl),'KL from the policy before training',s.kl>1.7],[s.speed.toFixed(2)+' m/s','average handover speed'],[Math.round(Math.max(...goal)*100)+'%','on the most common speed',Math.max(...goal)>.7]],
        tex:String.raw`-\log\sigma\Big(${b===1?'':b}\log\tfrac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}-${b===1?'':b}\log\tfrac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}\Big)=-\log\sigma\big(${f(r[w])}-${r[l]<-.005?`(${f(r[l])})`:f(r[l])}\big)=${f(Math.log1p(Math.exp(-a)))}`,
        note:`The equation is the loss of the first pair: ${SPEED(w).toFixed(1)} m/s was preferred over ${SPEED(l).toFixed(1)} m/s. `+(q.w?`It pushes with weight σ(${f(-a)}) = ${f(sig(-a))}.`:'It pushes with full strength, however well it is already fitted.')}},
    plotLabel:'The reward hidden in the policy, compared with what the person likes, for each speed',
    plot(svg,q){const b=BS[+q.b],r=implicit(th,b),m=r.reduce((s,v,i)=>s+v*REF[i],0),c=v=>Math.max(-3,Math.min(3,v)),L=11;chart(svg,{x:[.1,SPEED(L)],y:[-3,3],xl:'handover speed, m/s',yl:'reward, shifted to 0 on average',series:[{pts:LIKE.slice(0,L+1).map((v,i)=>[SPEED(i),v]),color:GOLD,label:'person likes'},{pts:r.slice(0,L+1).map((v,i)=>[SPEED(i),c(v-m)]),color:'var(--red)',label:'inside the policy'}]})}}}
dpo.view={eye:[.3,2.3,4.3],look:[0,.72,0]};
