// Clip 4: N real rewards, then a guess. Yellow = rewards the arm really collected, red = the network's guess for the rest.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';import {NX,NZ,G,GOAL,MUGS,START,TRUE,good,attempt,target,stats} from './l8-nstep.sim.js';
const CELL=.45,OX=-.35,Y=.3,U=.21;
export default function nstep(st,ui){
  st.table(5.4,2.9);const grid=tiles(st,{nx:NX,nz:NZ,size:CELL});grid.group.position.set(OX,0,.1);const xz=s=>{const[x,z]=grid.at(s%NX,Math.floor(s/NX));return[x+OX,z+.1]};
  grid.all.forEach((t,s)=>t.set({h:.02,color:ramp(s===GOAL[1]*NX+GOAL[0]?1:0,C.yellow)}));for(const[i,j]of MUGS){const[x,z]=xz(j*NX+i);st.mug(x,z).scale.setScalar(.8)}
  const part=xz(GOAL[1]*NX+GOAL[0]);st.label('part',[part[0]+.1,.05,part[1]-.36]);
  const arm=new Arm(st),path=st.group();arm.tip(...[xz(START[1]*NX+START[0])].map(([x,z])=>[x,Y,z])[0],{grip:.02});
  const post=(x,c)=>{const m=st.mesh(new THREE.BoxGeometry(.24,1,.24),c,[x,0,.95]);m.up2=(a,h)=>{h=Math.max(.004,h);m.scale.y=h;m.position.y=a+h/2};return m},xs=[1.85,2.25,2.6],one=[post(xs[0],C.yellow),post(xs[0],C.red)],avg=[post(xs[1],C.yellow),post(xs[1],C.red)],tru=post(xs[2],C.ink);tru.up2(0,U*TRUE);
  st.label('this one',[xs[0]-.12,.02,1.32]);st.label('average',[xs[1]+.05,.02,1.32]);st.label('true Q',[xs[2]+.1,U*TRUE+.16,.95]);
  const spot=st.mesh(new THREE.TorusGeometry(.13,.028,12,32),C.red,[0,.07,0]);spot.rotation.x=Math.PI/2;const lp=st.label('guess from here',[0,0,0]);
  let runs=[],key='',i=0,P=null,now=null,mean=null,curve=[],shown=[0,0,0,0];
  const play=(again)=>{const t=now=target(runs[i],+P.N,+P.k,P.cut),used=runs[i].slice(0,t.m),pts=[xz(used[0].s),...used.map(q=>xz(q.n))].filter((p,j,a)=>!j||p[0]!==a[j-1][0]||p[1]!==a[j-1][1]);path.wipe();
    const f=(a,y)=>a.map(([x,z])=>[x,y,z]);const rest=runs[i].slice(t.m);if(rest.length)st.line(f([xz(rest[0].s),...rest.map(q=>xz(q.n))],.04),{color:C.grey,width:2,parent:path});st.line(f(pts,.055),{color:C.yellow,width:8,parent:path});
    for(const q of used.slice(1))if(!good(q.s,q.a)){const[x,z]=xz(q.s),b=new THREE.Mesh(new THREE.SphereGeometry(.06,16,12),new THREE.MeshStandardMaterial({color:C.ink}));b.position.set(x,.07,z);path.add(b)}
    const[x,z]=xz(t.end);spot.position.x=x;spot.position.z=z;x>.7?lp.pos.set(x+.55,.04,z+.12):lp.pos.set(x+.05,.04,z+.36);return f(pts.length>1?pts:[pts[0],pts[0]],Y)};
  const go=()=>arm.play(play(),{pause:1.2,next:()=>{i=(i+1)%60;const p=play();ui.refresh();return p}});
  return{
    controls:[{id:'N',label:'N, real rewards used',min:1,max:25,step:1,value:1},{id:'k',label:'How trained the network is',min:0,max:1,step:.05,value:0,fmt:v=>Math.round(v*100)+'%'},{id:'eps',label:'Random moves in the data',min:0,max:.6,step:.05,value:.4,fmt:v=>Math.round(v*100)+'%'},{id:'cut',type:'toggle',label:'Stop at the first move our policy would not make',value:false}],
    steps:[
      {text:'The task is to hold the gripper over the part. Each step pays up to 1, and bumping a mug costs 1. We want the target $y$ for the first move. With $N=1$ it is one real reward (yellow) plus the network’s guess (red) for everything after it (thin grey). This network is untrained and guesses 0, so $y$ is almost nothing.',set:{N:1,k:0,eps:.4,cut:false}},
      {text:'Use 20 real rewards. The guess now matters much less, because it is multiplied by $\\gamma^{20}=0.12$. The average target climbs from 0.1 to nearly 4. This is why $N$-step returns speed up early training.',set:{N:20,k:0,eps:.4,cut:false}},
      {text:'Now say the network is fully trained. With $N=20$ the average target is about 5.1 and the truth is 6.7. The logged arm made random moves (black dots) that our greedy policy would not make, and those worse rewards are baked into $y$.',set:{N:20,k:1,eps:.4,cut:false}},
      {text:'Same trained network, $N=1$. The target is exact. The random moves come after the one reward we use, so they never enter it. One step is always valid with old data. Longer returns are only right for data from the current policy.',set:{N:1,k:1,eps:.4,cut:false}},
      {text:'One fix from the slides: end the sum at the first move our policy would not make, and let the network guess from there. Now $N=20$ is exact too. The price is short returns: about 3 steps on average here, so an untrained network gets little help.',set:{N:20,k:1,eps:.4,cut:true}},
      {text:'Your turn. Fix off, 40% random moves. How trained must the network be before $N=1$ gives a smaller error than $N=20$? Then halve the random moves and see how that point shifts.',set:{N:20,k:.5,eps:.4,cut:false}}],
    update(p,ch){P={...p};if(key!==String(p.eps)){key=String(p.eps);const u=rng(4);runs=Array.from({length:800},()=>attempt(u,+p.eps));i=0}
      mean=stats(runs,+p.N,+p.k,p.cut);let r=0,g=0;for(const q of runs){const t=target(q,+p.N,+p.k,p.cut);r+=t.real/runs.length;g+=t.guess/runs.length}mean.real=r;mean.guess=g;curve=[1,2,3,5,7,10,13,16,20,25].map(N=>[N,stats(runs,N,+p.k,p.cut).err]);go()},
    frame(dt){arm.drive(dt);const k=st.paused?1:Math.min(1,dt*7),w=[now.real,now.guess,mean.real,mean.guess];shown=shown.map((v,j)=>v+(Math.max(0,w[j])-v)*k);one[0].up2(0,U*shown[0]);one[1].up2(U*shown[0],U*shown[1]);avg[0].up2(0,U*shown[2]);avg[1].up2(U*shown[2],U*shown[3])},
    live(p){const f=v=>v.toFixed(1),m=now.m;return{big:[[f(mean.mean),'average target over 800 attempts',Math.abs(mean.mean-TRUE)>.5],[f(TRUE),'true Q of that first move'],[f(mean.err),'typical error of one target',mean.err>1],[p.cut?f(mean.m):p.N,p.cut?'real rewards used on average':'real rewards used']],
      tex:String.raw`y=\underbrace{\textstyle\sum_{t'=t}^{t+${m-1}}${G}^{\,t'-t}\,r_{t'}}_{${f(now.real)}}+\underbrace{${G}^{${m}}\max_{a}Q_{\phi'}(s_{t+${m}},a)}_{${f(now.guess)}}=${f(now.y)}\quad\text{(this attempt)}`}},
    plotLabel:'Typical error of the target against N',
    plot(svg,p){chart(svg,{x:[1,25],y:[0,Math.max(2,...curve.map(c=>c[1]))],xl:'N',yl:'typical error of the target',mark:+p.N,series:[{pts:curve,color:'var(--red)',label:'error'}]})}}}
nstep.view={eye:[.35,4,5.6],look:[.25,.55,-.35]};
