// Clip 3: how reward-to-go and a baseline shrink the noise in a real policy gradient. theta = w, the point the arm steers to.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {arrow,ball,every} from '../kit.js';
import {S0,GOAL,W0,rollout,credit,grad,meanCredit} from './l5-reach.sim.js';
const T=20,AL=.02,RUNS=5000,BATCHES=160,X=t=>-1.8+3.6*(t+.5)/T,HB=.026,FZ=1.52;
const add=(a,b,k=1)=>[a[0]+k*b[0],a[1]+k*b[1]],inside=w=>[Math.max(-1.9,Math.min(1.9,w[0])),Math.max(-1.25,Math.min(1.25,w[1]))];
// Two gradients per run: one from the raw credit, one from the average credit. Any baseline size mixes the two.
function pool(w,seed){const u=rng(seed),R=Array.from({length:RUNS},()=>rollout(w,T,u)),out={};
  for(const k of['all','go']){const Q=R.map(r=>credit(r.R,k==='go')),m=meanCredit(Q),A=R.map((r,i)=>grad(r,Q[i])),B=R.map(r=>grad(r,m));out[k]={Q,m,A,B};
    let g=[0,0],aa=0,ab=0,bb=0,mb=[0,0];for(let i=0;i<RUNS;i++){g=add(g,A[i],1/RUNS);mb=add(mb,B[i],1/RUNS);aa+=(A[i][0]**2+A[i][1]**2)/RUNS;ab+=(A[i][0]*B[i][0]+A[i][1]*B[i][1])/RUNS;bb+=(B[i][0]**2+B[i][1]**2)/RUNS}
    out[k].var=b=>aa-2*b*ab+b*b*bb-((g[0]-b*mb[0])**2+(g[1]-b*mb[1])**2);out[k].mean=b=>add(g,mb,-b)}
  // the run drawn thick: the one that strays most from the average, among the first 30
  const D=out.go,dev=i=>D.Q[i].reduce((a,c,t)=>a+Math.abs(c-D.m[t]),0),big=Array.from({length:30},(_,i)=>i).reduce((a,i)=>dev(i)>dev(a)&&Math.min(...D.Q[i].map((c,t)=>c-D.m[t]))<-.4&&Math.max(...D.Q[i].map((c,t)=>c-D.m[t]))>.4?i:a,3);
  return{R,big,...out,true:out.go.mean(1),J:R.reduce((a,r)=>a+r.R.reduce((x,y)=>x+y),0)/RUNS}}
let first=null;
export default function reach(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;
  const pin=st.mesh(new THREE.TorusGeometry(.13,.035,12,32),C.yellow,[GOAL[0],.03,GOAL[1]]);pin.rotation.x=-Math.PI/2;st.label('goal',[GOAL[0]+.32,.05,GOAL[1]]);st.label('start',[S0[0],.05,S0[1]+.2]);
  const me=ball(st,[0,.05,0],{r:.06}),lw=st.label('w',[0,0,0]),tru=arrow(st,[0,0,0],[0,0,1],{color:C.ink,r:.026}),lines=st.group(),bars=st.group(),trail=st.group();
  const I=new THREE.InstancedMesh(new THREE.SphereGeometry(.03,10,8),new THREE.MeshStandardMaterial({color:C.red}),BATCHES),M=new THREE.Matrix4();I.frustumCulled=false;st.scene.add(I);
  st.line([[-1.95,-.02,FZ],[1.95,-.02,FZ]],{width:3});st.label('credit for each action of one run',[-.6,-1.3,FZ+.05]);st.label('step 1',[X(0)-.1,.12,FZ]);st.label('step 20',[X(19)+.05,.12,FZ]);
  let w=[...W0],P=null,left=0,n=0,cur=null,w2=null,P2=null;const l2=st.label('no tricks',[0,0,0]);
  const reset=(auto=0,duel=false)=>{w=[...W0];P=first??=pool(W0,1);left=auto;n=0;trail.wipe();w2=duel?[...W0]:null;P2=duel?P:null;l2.on=false};
  const batch=(q,b,N,u)=>{let g=[0,0];for(let i=0;i<N;i++){const k=Math.floor(u()*RUNS);g[0]+=(q.A[k][0]-b*q.B[k][0])/N;g[1]+=(q.A[k][1]-b*q.B[k][1])/N}return g};
  function draw(p){const q=P[p.k],b=+p.b,u=rng(5),r=P.R[P.big];lines.wipe();bars.wipe();
    for(let i=0;i<9;i++)st.line(P.R[30+i].S.map(s=>[s[0],.03,s[1]]),{color:C.red,width:1.2,opacity:.35,parent:lines});st.line(r.S.map(s=>[s[0],.035,s[1]]),{color:C.red,width:4,parent:lines});
    if(!arm.job||arm.job.done||!n)arm.play(r.S.map(s=>[s[0],.1,s[1]]),{pause:1.2});
    for(let t=0;t<T;t++){const v=(q.Q[P.big][t]-b*q.m[t])*HB,m=new THREE.Mesh(new THREE.BoxGeometry(.12,Math.max(.012,Math.abs(v)),.08),new THREE.MeshStandardMaterial({color:v>0?C.yellow:C.ink,roughness:.6}));m.position.set(X(t),-.02+v/2,FZ);bars.add(m)}
    me.position.set(w[0],.06,w[1]);lw.pos.set(w[0]-.2,.06,w[1]+.22);
    for(let i=0;i<BATCHES;i++){const e=add(w,batch(q,b,+p.N,u),AL);I.setMatrixAt(i,M.makeTranslation(Math.max(-2.3,Math.min(2.3,e[0])),.04,Math.max(-2,Math.min(1.45,e[1]))))}I.instanceMatrix.needsUpdate=true;
    const e=add(w,P.true,AL);tru.move([w[0],.13,w[1]],[e[0],.13,e[1]])}
  function step(){const p=cur,o=w;w=inside(add(w,batch(P[p.k],+p.b,+p.N,rng(900+n)),AL));n++;st.line([[o[0],.045,o[1]],[w[0],.045,w[1]]],{color:C.red,width:4,parent:trail});P=pool(w,2+n);
    if(w2){const a=w2;w2=inside(add(w2,batch(P2.all,0,+p.N,rng(700+n)),AL));P2=pool(w2,60+n);st.line([[a[0],.05,a[1]],[w2[0],.05,w2[1]]],{color:C.ink,width:3,parent:trail});l2.on=true;l2.pos.set(w2[0],.1,w2[1]-.2)}draw(p)}
  const tick=every(.3,()=>{if(left>0){left--;step();ui.refresh()}});
  return{
    controls:[{id:'k',type:'choice',label:'Credit for each action',value:'all',options:[['all','Credit: all rewards of the run'],['go','Credit: rewards from step t on']]},{id:'b',label:'Baseline (1 = the average)',min:0,max:2,step:.05,value:0,fmt:v=>(+v).toFixed(2)+'×'},{id:'N',label:'Runs per batch, N',min:5,max:1000,step:5,value:20},
      {id:'go',type:'button',go:1,label:'Take 15 steps',run:()=>{left=15}}],
    steps:[
      {text:'The policy steers toward the red point $w$ in 20 noisy steps, and pays its distance to the goal at every step. So $\\theta=w$. The black arrow is the true gradient step. Each red dot is where one batch of 20 runs would move $w$. They land all over the table.',set:{k:'all',b:0,N:20},run:()=>reset()},
      {text:'The bars in front show the credit each action of the thick run gets. A moment ago every action got the whole total. Now an action only answers for the rewards from its own step on. That is <b>reward-to-go</b>. The bars shrink toward step 20, and the variance drops to 30%.',set:{k:'go',b:0,N:20},run:()=>reset()},
      {text:'Subtract the average credit at each step, and nearly all of what is left disappears. A bar now says "better or worse than usual". The dots collapse onto the tip of the true step. Same runs, same average answer.',set:{k:'go',b:1,N:20},run:()=>reset()},
      {text:'The chart shows the variance for every size of baseline. It is a parabola, as on the "Analyzing variance" slide. Here the baseline is 2× the average, and that is as bad as none at all. Drag it back and find the lowest point. In this task that is almost exactly the average.',set:{k:'go',b:2,N:20},run:()=>reset()},
      {text:'Does it matter for learning? Both trails take 15 steps with 20 runs per step. Black uses no tricks and jumps around. Red uses both, and walks almost straight to a good $w$, a bit past the goal so the arm gets there sooner.',set:{k:'go',b:1,N:20},run:()=>reset(15,true)},
      {text:'Your turn. No tricks again. How many runs per batch until the noise is smaller than the gradient (under 1×)? Then turn both tricks on and find out how few runs do the same job.',set:{k:'all',b:0,N:20},run:()=>reset()}],
    update(p){cur=p;draw(p)},
    frame(dt){tick(dt);arm.drive(dt)},
    live(p){const b=+p.b,sd=Math.sqrt(P[p.k].var(b)/p.N),L=Math.hypot(...P.true),v0=P.all.var(0),r=P[p.k].var(b)/v0,q=P[p.k],i=1,c=q.Q[P.big][i],m=b*q.m[i];
      return{big:[[(sd/L).toFixed(sd/L<1?2:1)+'×','noise, as a multiple of the true gradient',sd/L>1],[r>.995?'100%':(100*r).toFixed(r<.1?1:0)+'%','of the variance you get with no tricks'],[P.J.toFixed(1).replace('-','−'),'true average return J(θ)'],[n,'steps taken']],
        tex:String.raw`\begin{aligned}&\nabla_\theta J\approx\tfrac1{${p.N}}\textstyle\sum_i\sum_t\nabla_\theta\log\pi_\theta(a_{i,t}|s_{i,t})\Big(\sum_{t'=${p.k==='go'?'t':'1'}}^{T}r(s_{i,t'},a_{i,t'})${b?'-b_t':''}\Big)\\&\text{step 2 of the thick run: }${c.toFixed(1)}${b?`-(${m.toFixed(1)})=${(c-m).toFixed(1)}`:''}\end{aligned}`,
        note:w2&&n?`After ${n} steps the average return is ${P2.J.toFixed(1)} with no tricks and ${P.J.toFixed(1)} with both.`.replace(/-/g,'−'):p.k==='all'&&!b&&!n&&sd<L?`Solved: about ${p.N} runs per batch. With both tricks, 5 runs are already enough.`:''}},
    plotLabel:'Variance of the gradient against the size of the baseline',
    plot(svg,p){const v0=P.all.var(0),f=k=>Array.from({length:41},(_,i)=>[i/20,P[k].var(i/20)/v0]);chart(svg,{x:[0,2],y:[0,1.05],xl:'baseline, as a multiple of the average',yl:'variance (1 = no tricks)',mark:+p.b,series:[{pts:f('all'),color:'currentColor',label:'all rewards',dash:p.k!=='all'},{pts:f('go'),color:'var(--red)',label:'reward-to-go',dash:p.k!=='go'}]})}}}
reach.view={eye:[1.1,5.7,6.2],look:[.05,.12,-.12]};
