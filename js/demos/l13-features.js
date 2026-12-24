// 2026 page: bonuses with known features. One-step case of a low-rank MDP: ridge regression plus the elliptical bonus (LinUCB), against one count per spot.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {surface,ramp} from '../kit.js';import {NX,NZ,SX,SPOTS,truth,BEST,linucb} from './l13-features.sim.js';
export const T=200,RUNS=24;const HX=(NX-1)/2*SX,HZ=(NZ-1)/2*SX,H=.72,CAP=1.45,cache=new Map();
const curve=(kind,b)=>{const k=kind+b;if(!cache.has(k))cache.set(k,{n:0,sum:new Float64Array(T+1),kind,b});return cache.get(k)};
export const work=c=>{const l=linucb({kind:c.kind,beta:c.b},rng(c.n+1));for(let t=1;t<=T;t++){l.step();c.sum[t]+=l.regret}c.n++};
// root sign without \sqrt, whose svg clashes with the chart styles in the live panel
const root=x=>String.raw`\surd\overline{\,${x}\,}`;
export default function features(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;const PARK=[0,1.6,-1.15];arm.tip(...PARK);
  const low=surface(st,{x:[-HX,HX],z:[-HZ,HZ],n:42}),up=surface(st,{x:[-HX,HX],z:[-HZ,HZ],n:42,opacity:.38});low.position.y=.03;up.position.y=.04;up.receiveShadow=false;up.material.depthWrite=false;
  const dots=st.group(),best=SPOTS.reduce((a,s)=>truth(...s)>truth(...a)?s:a);const ring=st.mesh(new THREE.TorusGeometry(.12,.02,10,32),C.ink,[best[0],.06+H*BEST,best[1]]);ring.rotation.x=-Math.PI/2;ring.castShadow=false;
  st.label('best spot',[best[0]+.2,.06+H*BEST+.42,best[1]]);let A=null,p={},sig='',todo=0,go=null,next=0,S=null,start=0,tick=0;
  const read=(k,x,z)=>{const a=(x+HX)/SX,b=(z+HZ)/SX,i=Math.min(NX-2,Math.max(0,Math.floor(a))),j=Math.min(NZ-2,Math.max(0,Math.floor(b))),f=a-i,g=b-j,q=(i,j)=>k(S[j*NX+i]);return(1-f)*(1-g)*q(i,j)+f*(1-g)*q(i+1,j)+(1-f)*g*q(i,j+1)+f*g*q(i+1,j+1)};
  const est=s=>Math.max(0,Math.min(1.1,s[0])),opt=s=>Math.max(0,Math.min(CAP,s[0]+ +p.beta*s[1]));
  function paint(){S=A.all();next=A.pick();low.set((x,z)=>H*read(est,x,z),(x,z,h)=>ramp(h/H,C.red));up.set((x,z)=>H*read(opt,x,z)+.004,(x,z,h)=>ramp(.35+.65*h/H/CAP));
    dots.wipe();A.n.forEach((n,k)=>{if(!n)return;const[x,z]=SPOTS[k],m=new THREE.Mesh(new THREE.SphereGeometry(.03+.012*Math.min(5,Math.sqrt(n)),14,10),new THREE.MeshStandardMaterial({color:C.ink}));m.position.set(x,.05+H*est(S[k]),z);dots.add(m)})}
  function fresh(){A=linucb({kind:p.kind,beta:+p.beta},rng(1));for(let i=0;i<start;i++)A.step();go=null;arm.job=null;todo=0;paint()}
  function press(){const k=next,[x,z]=SPOTS[k];go={k};arm.play([[x,1.25,z],[x,.08+H*est(S[k]),z],[x,1.25,z],PARK],{once:true,pause:0})}
  function land(){A.tell(go.k,truth(...SPOTS[go.k])+.1*A.noise());go=null;paint();ui.refresh()}
  return{
    controls:[{id:'kind',type:'choice',label:'What a try teaches',value:'shared',options:[['shared','Shared features φ(s)'],['table','One count per spot']]},{id:'beta',label:'Bonus weight β',min:0,max:2,step:.1,value:.5,fmt:v=>(+v).toFixed(1)},
      {id:'one',type:'button',go:1,label:'Next try',disabled:()=>!!go,run(){if(!go)press()}},{id:'many',type:'button',label:'20 tries',run(){if(!go)todo+=20}}],
    steps:[
      {text:'The arm looks for the best spot to press on this part. The lower sheet is its estimate of success, and red means high. The yellow sheet on top adds the bonus. The arm always tries the highest yellow point. Press <b>Next try</b>: the yellow sheet drops in the whole neighbourhood.',set:{kind:'shared',beta:.5},run(){sig='';start=3}},
      {text:'After 30 tries on 135 spots, the yellow sheet is low nearly everywhere and the arm keeps to the best hill. Each spot is described by 24 smooth features, so one try also says something about its neighbours.',set:{kind:'shared',beta:.5},run(){sig='';start=30}},
      {text:'Same 30 tries, but every spot has its own count. A try says nothing about the spot next to it. So the arm settles on a spot that is only fairly good. With a larger $\\beta$ it would have to test all 135 spots one by one.',set:{kind:'table',beta:.5},run(){sig='';start=30}},
      {text:'Your turn. The chart averages 24 runs of 200 tries. Find a $\\beta$ that keeps the average regret of shared features under 12. Then look at 0 and at 2, and say what goes wrong at each end.',set:{kind:'shared',beta:1.5},run(){sig='';start=30}}],
    update(q,ch){p=q;const s=q.kind+q.beta;if(s!==sig){if(sig)start=30;sig=s;fresh()}},
    frame(dt){if(!A)return;if(todo>0&&!go){const n=Math.min(todo,Math.max(1,Math.round(dt*20)));for(let i=0;i<n;i++)A.step();todo-=n;paint();ui.refresh()}
      if(arm.job){arm.drive(dt);if(go&&arm.job.i>=arm.job.way.length-2)land();if(arm.job.done)arm.job=null}
      const q=[curve('shared',+p.beta),curve('table',+p.beta)].filter(c=>c.n<RUNS).sort((a,b)=>a.n-b.n)[0];if(q)work(q);if((tick+=dt)>.4){tick=0;if(q)ui.refresh()}},
    live(q){const[e,w]=S[next],f=v=>(Math.abs(v)<.005?0:v).toFixed(2),b=+q.beta,n=A.n[next],c=curve(q.kind,b);let used=0;A.n.forEach(v=>used+=v>0);
      return{big:[[A.t,'tries so far'],[`${used} of ${SPOTS.length}`,'spots tried'],[A.regret.toFixed(1),'regret in this run'],[c.n?(c.sum[T]/c.n).toFixed(0):'...',`average regret after 200 tries (${c.n} runs)`,c.n&&c.sum[T]/c.n>30]],
      tex:q.kind==='shared'?String.raw`\hat w^\top\!\phi(s)+\beta\,${root('\\phi(s)^\\top\\Lambda^{-1}\\phi(s)')}=${f(e)}+${b.toFixed(1)}\times${f(w)}=${f(e+b*w)}`:String.raw`\hat r(s)+\frac{\beta}{${root('N(s)+1')}}=${f(e)}+\frac{${b.toFixed(1)}}{${root(n+'+1')}}=${f(e+b*w)}`,
      note:`These are the numbers of the next spot, the highest yellow point. It counts as ${(1/(w*w)).toFixed(1)} tries, though this exact spot was tried ${n} ${n===1?'time':'times'}.`}},
    plotLabel:'Average regret against tries, at the chosen β',
    plot(svg,q){const S=[['shared','shared features'],['table','one count per spot']].map(([k,l])=>[curve(k,+q.beta),l,k]).filter(([c])=>c.n);if(!S.length)return void(svg.innerHTML='');
      chart(svg,{x:[0,T],y:[0,Math.max(...S.map(([c])=>c.sum[T]/c.n))*1.05],xl:'tries',yl:'average regret',mark:Math.min(T,A.t),series:S.map(([c,l,k])=>({pts:Array.from({length:41},(_,i)=>[i*5,c.sum[i*5]/c.n]),color:k===q.kind?'var(--red)':'currentColor',label:l,dash:k!==q.kind}))})}}}
features.view={eye:[.9,4.7,5],look:[0,.55,-.35]};
