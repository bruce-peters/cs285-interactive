// Lecture 12, clip 2. Practice a new policy inside a learned model: long imagined runs, short ones, and short ones that branch off real states.
import {THREE,C,Arm,chart,rng} from '../stage.js';import {ball} from '../kit.js';
import {T,X0,ROUTE,data,fit,roll,world,averager} from './l12-branch.sim.js';
const NS=[2,5,10,20,60],M=26,Y=.2,SEED=10; // a data set whose error is close to the average
export default function branch(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.0165;const part=st.mesh(new THREE.BoxGeometry(.2,.2,.2),0x5a7f95,[X0,.1,0]),past=st.group(),imag=st.group(),truth=st.group();
  st.label('start',[X0-.02,.02,.32]);st.label('real runs of the old policy',[-.05,.02,1.3]);const nl=st.label('route the new policy wants',[.1,.02,-.55]);
  st.line(Array.from({length:40},(_,i)=>{const x=X0+i/39*3.3;return[x,.012,ROUTE.now(x)]}),{color:C.yellow,width:3});
  let cur=null,seed=SEED,D=null,f=null,key='',cache=new Map();const flat=(P,y)=>P.map(s=>[s[0],y,s[1]]),n=()=>NS[cur.n],ready=p=>{const a=cache.get(p.n);return a?.done?a.o:null};
  function draw(){const k=[cur.n,seed].join();if(k!==key){key=k;const u=rng(seed*7+cur.n);D=data(n(),u);f=fit(D);past.wipe();D.slice(0,12).forEach(r=>st.line(flat(r.X,.02),{color:C.ink,width:n()>5?1.2:2,opacity:.6,parent:past}));arm.play(D[0].X.map(s=>[s[0],Y,s[1]]),{pause:.8})}
    imag.wipe();truth.wipe();const u=rng(seed+50);
    if(cur.from==='start'){const P=roll(f,[X0,0],cur.k),Q=roll(world,[X0,0],cur.k);st.line(flat(Q,.03),{color:C.ink,width:5,parent:truth});st.line(flat(P,.04),{color:C.red,width:5,parent:imag});truth.add(ball(st,[Q.at(-1)[0],.07,Q.at(-1)[1]],{color:C.ink,r:.07}));imag.add(ball(st,[P.at(-1)[0],.07,P.at(-1)[1]],{color:C.red,r:.07}))}
    else for(let i=0;i<M;i++){const t=Math.floor((i+u())/M*T),s=D[Math.floor(u()*n())].X[t],K=Math.min(cur.k,T-t);if(K<1)continue;st.line(flat(roll(f,s,K),.04),{color:C.red,width:3,parent:imag});const b=ball(st,[s[0],.045,s[1]],{color:C.yellow,r:.045});truth.add(b)}}
  return{
    controls:[{id:'from',type:'choice',label:'Where imagined runs begin',value:'start',options:[['start','Begin at the start'],['branch','Branch off real states']]},{id:'k',label:'Imagined steps k',min:1,max:T,step:1,value:T},{id:'n',label:'Real runs in the data',min:0,max:4,step:1,value:0,fmt:v=>NS[v]},{id:'again',type:'button',go:1,label:'New real runs',run:()=>{seed++;draw()}}],
    steps:[
      {text:'The old policy carried a part along the thin black lines. From these two runs the arm learned a model of where each move ends. The new policy wants the yellow route. It practices inside the model: the red line, all 40 steps. Thick black is what the same policy would really do.',set:{from:'start',k:T,n:0},run:()=>seed=SEED},
      {text:'The balls mark where red and black end. The chart shows this gap, averaged over many data sets: 0.7 cm after 8 steps, almost 9 cm after 40. That is far more than five times as much. Each imagined step starts from a state that is already wrong, and the run drifts into places without data.',set:{from:'start',k:T,n:0},run:()=>seed=SEED},
      {text:'So imagine only 8 steps. Now red and black agree. But the new policy never practices steps 9 to 40, which is most of the job. More short runs from the start do not help. They all cover the same corner.',set:{from:'start',k:8,n:0},run:()=>seed=SEED},
      {text:'Branch instead. Pick a random state from the real runs (yellow) and imagine 8 steps from there. The error stays small and every part of the job is covered. The price: these states belong to the <b>old</b> policy, about 4 cm from where the new one would go.',set:{from:'branch',k:8,n:0},run:()=>seed=SEED},
      {text:'With one imagined step the model is nearly exact, but the new policy practices only where the old one was. Longer runs give it time to walk to its own states. In the chart the model error rises with $k$ and the distance to the new route falls.',set:{from:'branch',k:1,n:0},run:()=>seed=SEED},
      {text:'Your turn. Branch off real states. Bring the model error to 1 cm or less and the distance to 3.5 cm or less at the same time. How many real runs do you need, and which $k$?',set:{from:'branch',k:3,n:0},run:()=>seed=SEED}],
    update(p){cur=p;draw()},
    frame(dt){arm.drive(dt);part.position.set(arm.pos.x,arm.pos.y-Y+.1,arm.pos.z);if(!cache.has(cur.n))cache.set(cur.n,averager(n(),rng));const a=cache.get(cur.n);if(!a.done){const t0=performance.now();do a.step();while(!a.done&&performance.now()-t0<8);if(a.done)ui.refresh()}},
    live(p){const a=ready(p),f1=v=>v.toFixed(1)+' cm',S=p.from==='start',e=a&&(S?a.start:a.branch)[p.k],o=a&&(S?0:a.off[p.k]);return{big:[[a?f1(e):'…','model error at the end of an imagined run',e>3],[a?f1(o):'…','from where the new policy really goes',o>3],[S?p.k===T?'all 40':`1 to ${p.k}`:'all 40','time steps practiced',S&&p.k<T],[String(n()*T),'real steps in the data']],
      tex:S?String.raw`s_1=\text{start},\quad \hat s_{t+1}=f(\hat s_t,\pi_\theta(\hat s_t)),\quad t=1,\dots,${p.k}`:String.raw`s\sim\mathcal D,\quad \hat s_{t+1}=f(\hat s_t,\pi_\theta(\hat s_t))\ \text{ for }k=${p.k}\text{ step${p.k>1?'s':''}}`,note:'Both distances are averages over 24 data sets.'}},
    plotLabel:'Model error and distance to the new route against the number of imagined steps',
    plot(svg,p){const a=ready(p);if(!a)return;const S=p.from==='start',pts=v=>v.map((y,k)=>[k,y]).slice(1);chart(svg,{x:[1,T],y:[0,12],xl:'imagined steps k',yl:'cm',mark:p.k,series:S?[{pts:pts(a.start),color:'var(--red)',label:'model error'}]:[{pts:pts(a.branch),color:'var(--red)',label:'model error'},{pts:pts(a.off),color:'currentColor',label:'off the new route'}]})}}}
branch.view={eye:[0,5,4.3],look:[0,.1,-.2]};
