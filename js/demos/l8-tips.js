// Clip 6: eight training runs that differ only in their seed. Rows are seeds, time runs left to right, height is how good the policy is.
import {THREE,C,rng,chart} from '../stage.js';import {ramp} from '../kit.js';import {Seed,SEEDS,T,EVERY,SMALL,SPIKE} from './l8-tips.sim.js';
const K=T/EVERY+1,W=6,D=.56,H=1.15,DS=[0,.5,1,3,10],hows={low:'5% fixed',sched:'start high',high:'50% fixed'};
export default function tips(st,ui){
  const x=i=>-W/2+W*(i+.5)/K,z=k=>(k-(SEEDS-1)/2)*D,floor=st.mesh(new THREE.BoxGeometry(W+.2,.06,D*SEEDS+.2),C.table,[0,-.035,0]);floor.castShadow=false;
  const m=new THREE.InstancedMesh(new THREE.BoxGeometry(W/K*.98,1,D*.5),new THREE.MeshStandardMaterial({color:0xffffff,roughness:.7}),K*SEEDS);m.castShadow=m.receiveShadow=true;m.frustumCulled=false;st.scene.add(m);
  const M=new THREE.Matrix4(),col=new THREE.Color(),posts=[[1,'big bin'],[SMALL,'small bin']].map(([h,t])=>{st.line([[W/2+.12,H*h,z(0)-.2],[W/2+.12,H*h,z(SEEDS-1)+.2]],{width:4});return st.label(t,[W/2+.35,H*h+.05,z(SEEDS-1)+.2])});
  st.label('seed 1',[-W/2-.3,.05,z(0)]);st.label('seed 8',[-W/2+1.1,.02,z(SEEDS-1)+.5]);st.label('training time',[.9,.02,z(SEEDS-1)+.55]);
  let S=[],first=1,sig='',c=null,acc=0,clock=0,last=null,name='',push=0,P=null;
  const mean=()=>Array.from({length:S[0].hist.length},(_,i)=>[i*EVERY,S.reduce((a,s)=>a+s.hist[i],0)/SEEDS]),label=p=>`${hows[p.how]}, ${DS[+p.delta]?'Huber '+DS[+p.delta]:'squared'}`;
  const fresh=()=>{if(S.length&&S[0].hist.length>5)last={pts:mean(),name};S=Array.from({length:SEEDS},(_,i)=>new Seed(rng,first+i));name=label(P);c={how:P.how,delta:DS[+P.delta],glitch:+P.glitch}},end=s=>{const h=s.hist.slice(-10);return h.reduce((a,b)=>a+b)/h.length};
  const paint=()=>{S.forEach((s,k)=>{for(let i=0;i<K;i++){const v=s.hist[i]??0,h=Math.max(.01,H*v),j=k*K+i;M.makeScale(1,s.hist[i]==null?.001:h,1).setPosition(x(i),h/2,z(k));m.setMatrixAt(j,M);m.setColorAt(j,col.setRGB(...ramp(.15+.85*v,C.red)))}});m.instanceMatrix.needsUpdate=true;m.instanceColor.needsUpdate=true};
  return{
    controls:[{id:'how',type:'choice',label:'Exploration',value:'low',options:[['low','5% random, fixed'],['sched','Start random, reduce'],['high','50% random, fixed']]},{id:'again',type:'button',label:'8 new seeds',run:()=>{first+=10;fresh()}},
      {id:'glitch',label:'Bad reward readings',min:0,max:.05,step:.005,value:0,fmt:v=>(100*v).toFixed(1)+'%'},{id:'delta',label:'Loss',min:0,max:4,step:1,value:0,fmt:v=>DS[v]?'Huber, δ = '+DS[v]:'squared error'}],
    steps:[
      {text:'A gripper on a rail learns with a small DQN. A small bin is near, a big bin is a bit further. Each row is one full training run of the same code with a different random seed, and height is how good its policy is. Six of these eight find the big bin. Two settle for the small one.',set:{how:'low',glitch:0,delta:0},run:()=>first=1},
      {text:'Start with fully random moves and reduce them to 5% over the first half. Now all eight find the big bin. Then press “8 new seeds”: another eight may do clearly worse with the same code. One run tells you little, so compare averages over several seeds.',set:{how:'sched',glitch:0,delta:0}},
      {text:`Add a fault: 2% of reward readings are off by ${SPIKE}. With squared error the gradient is as large as the error, so one bad reading can throw the whole network. Every row turns jagged and the average collapses.`,set:{how:'sched',glitch:.02,delta:0}},
      {text:'Same faults with the Huber loss, $\\delta=1$. It is squared for small errors and a straight line beyond $\\delta$, so no sample can push harder than 1. All eight learn again. Clipping gradients does a similar job.',set:{how:'sched',glitch:.02,delta:2}},
      {text:'Your turn. Set bad readings to 4%. Find a $\\delta$ that still works, then one that is too large to help. Check your answer on new seeds before you believe it.',set:{how:'sched',glitch:.04,delta:4}}],
    update(p){P={...p};const s=[p.how,p.glitch,p.delta].join();if(s!==sig){sig=s;fresh()}else if(!S.length)fresh()},
    frame(dt){acc+=dt*1800;const n=Math.floor(acc);acc-=n;if(S[0].t<T)for(const s of S)for(let i=0;i<n&&s.t<T;i++)s.step(c);paint();clock+=dt;if(clock>.35&&!st.paused){clock=0;ui.refresh()}},
    live(p){const e=S.map(end),a=e.reduce((x,y)=>x+y)/SEEDS,d=DS[+p.delta],f=v=>v.toFixed(2);return{big:[[f(a),'average score now, 1 is perfect',a<.5],[`${e.filter(v=>v>.8).length} of 8`,'seeds above 0.8'],[`${f(Math.min(...e))} to ${f(Math.max(...e))}`,'worst seed to best seed'],[S[0].t.toLocaleString(),'robot steps per seed']],
      tex:d?String.raw`L(x)=\begin{cases}x^2/2&|x|\le ${d}\\ ${d}\,|x|-${d*d}/2&\text{otherwise}\end{cases}\qquad x=Q_\phi-y=${SPIKE}\ \Rightarrow\ \text{push }${d}`:String.raw`L(x)=x^2/2\qquad x=Q_\phi-y=${SPIKE}\ \Rightarrow\ \text{push }${SPIKE}`}},
    plotLabel:'Average score of the eight seeds against robot steps',
    plot(svg){const a=mean();chart(svg,{x:[0,T],y:[0,1],xl:'robot steps',yl:'average score, 8 seeds',series:[...(last?[{pts:last.pts,color:'light-dark(#8b8b86,#9a9a94)',label:'last setting'}]:[]),{pts:a,color:'var(--red)',label:'this setting'}]})}}}
tips.view={eye:[-1.3,6.4,5.4],look:[.15,.1,.1]};
