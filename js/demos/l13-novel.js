// Clip 4: three novelty scores on the same visited gripper positions. RND trains a real small network in the browser.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {surface,ramp} from '../kit.js';import {X,Z,rnd,hasher,counts,classify} from './l13-novel.sim.js';
const NI=36,NJ=22,H=.62,gx=i=>X[0]+(X[1]-X[0])*i/NI,gz=j=>Z[0]+(Z[1]-Z[0])*j/NJ;
export const first=u=>Array.from({length:12},()=>[Math.max(-1.7,-1.1+.32*u.normal()),.1+.32*u.normal()]);
export default function novel(st,ui){
  const tb=st.table();const arm=new Arm(st);arm.grip=.004;const PARK=[0,1.55,-1.15];arm.tip(...PARK);const sf=surface(st,{x:X,z:Z,n:72}),dots=st.group();sf.position.y=.02;
  let D=[],net=null,avg=1,p={},V=null,phi=null,sig='',tick=0,top=[0,0],pend=null;const pin=st.mesh(new THREE.ConeGeometry(.06,.17,20),C.yellow);pin.rotation.x=Math.PI;const lb=st.label('most novel spot',[0,0,0]);
  const val=(x,z)=>p.how==='rnd'?Math.min(1.25,net.error(x,z)/avg):p.how==='hash'?1/Math.sqrt((V.get(phi(x,z))||0)+1):Math.max(0,(classify(D,[x,z])-.5)*2);
  const G=new Float64Array((NI+1)*(NJ+1)),read=(x,z)=>{const a=(x-X[0])/(X[1]-X[0])*NI,b=(z-Z[0])/(Z[1]-Z[0])*NJ,i=Math.min(NI-1,Math.max(0,Math.floor(a))),j=Math.min(NJ-1,Math.max(0,Math.floor(b))),f=a-i,g=b-j,q=(i,j)=>G[j*(NI+1)+i];return p.how==='hash'?1/Math.sqrt((V.get(phi(x,z))||0)+1):(1-f)*(1-g)*q(i,j)+f*(1-g)*q(i+1,j)+(1-f)*g*q(i,j+1)+f*g*q(i+1,j+1)};
  function paint(){let m=-1;V=phi?counts(D,phi):null;for(let j=0;j<=NJ;j++)for(let i=0;i<=NI;i++){const v=val(gx(i),gz(j));G[j*(NI+1)+i]=v;if(v>m+1e-9&&i>0&&j>0&&i<NI&&j<NJ){m=v;top=[gx(i),gz(j)]}}
    sf.set((x,z)=>H*read(x,z),(x,z,h)=>ramp(h/H));dots.children.forEach((d,i)=>{d.position.y=.04+H*read(...D[i])});const y=H*m;pin.position.set(top[0],y+.13,top[1]);lb.pos.set(top[0],y+.5,top[1])}
  function dot(q){const m=new THREE.Mesh(new THREE.SphereGeometry(.035,14,10),new THREE.MeshStandardMaterial({color:C.ink}));m.position.set(q[0],.05,q[1]);dots.add(m)}
  function reset(){dots.wipe();D=first(rng(3));D.forEach(dot);retrain();arm.job=null;pend=null}
  function retrain(){net=rnd(rng(4));let s=0,n=0;for(let i=0;i<=NI;i+=3)for(let j=0;j<=NJ;j+=3){s+=net.error(gx(i),gz(j));n++}avg=s/n;net.train(D,+p.it||0)}
  function visit(q){pend=q;const x=q[0],z=q[1];arm.play([[x,1.05,z],[x,.1+H*read(x,z),z],[x,1.05,z],PARK],{once:true,pause:0})}
  function land(){D.push(pend);dot(pend);if(p.how==='rnd')net.train(D,Math.max(40,Math.min(400,+p.it)));pend=null;paint();ui.refresh()}
  let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6||pend)return;const b=cv.getBoundingClientRect(),r=new THREE.Raycaster();r.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=r.intersectObject(sf)[0];if(h)visit([Math.max(-1.75,Math.min(1.75,h.point.x)),Math.max(-1.05,Math.min(1.05,h.point.z))])});
  return{
    controls:[{id:'how',type:'choice',label:'Novelty score',value:'rnd',options:[['rnd','Random network (RND)'],['hash','Hash counts'],['ex2','Classifier (EX2)']]},
      {id:'it',label:'Training steps on the visited data',min:0,max:600,step:20,value:400},{id:'k',label:'Bits in the hash code, k',min:1,max:14,step:1,value:7},{id:'go',type:'button',go:1,label:'Visit the most novel spot',disabled:()=>!!pend,run(){if(!pend)visit(top)}}],
    steps:[
      {text:'The robot has visited 12 spots (black dots). A fixed random network $f^\\star$ gives every spot four numbers. A second network $\\hat f$ has not been trained yet, so its error is high nearly everywhere, visited or not. Height is the error.',set:{how:'rnd',it:0},run(){sig=''}},
      {text:'Now train $\\hat f$ to copy $f^\\star$, but only on the visited spots. The error drops there and nearby, and stays high elsewhere. So the leftover error says "I have not been here". No density and no counting needed.',set:{how:'rnd',it:400},run(){sig=''}},
      {text:'Use the error as a bonus. Press <b>Visit the most novel spot</b> a few times. Each visit adds a training point, and the hill at that spot sinks. You can also click any spot. Low error in an unvisited place can happen by luck.',set:{how:'rnd',it:400},run(){sig=''}},
      {text:'Same data, but with counts of a short code. Each bit says on which side of a random line the spot lies, so all spots in one patch share a count. Try $k=2$: more than half of the table looks visited. Try $k=14$: the patches are small, and most new spots look completely new.',set:{how:'hash',k:7},run(){sig=''}},
      {text:'EX2 trains a small classifier for each spot: this spot against all visited ones. If the classifier finds that easy, the spot is new. The height shows how sure it is. It is kept simple on purpose, so it cannot just memorise one point.',set:{how:'ex2'},run(){sig=''}},
      {text:'Your turn. Bring the novelty at the most novel spot below 0.2. Always visiting the peak takes 8 visits here. Can you beat that by clicking your own spots? It can be done, but it is hard, because the peak is already a good guide.',set:{how:'rnd',it:400},run(){sig=''}}],
    update(q,ch){const was=p.how,had=p.it;p=q;phi=q.how==='hash'?hasher(+q.k,rng(21)):null;if(!sig){sig='1';reset()}else if(q.how==='rnd'&&(+q.it!==+had||was!==q.how))retrain();paint()},
    frame(dt){if(arm.job){arm.drive(dt);if(pend&&arm.job.i>=arm.job.way.length-2)land();if(arm.job.done)arm.job=null}},
    live(q){const f=v=>v.toFixed(2),t=top,o=net.guess(...t),s=net.target(...t),e=net.error(...t),m=val(...t),mean=D.reduce((a,d)=>a+val(...d),0)/D.length,a=v=>'('+v.map(x=>x.toFixed(1)).join(',\\,')+')';let tex;
      if(q.how==='rnd')tex=String.raw`\mathcal E(s)=\lVert\hat f_\theta(s)-f^\star(s)\rVert^2=\lVert${a(o)}-${a(s)}\rVert^2=${e.toFixed(1)}`;
      else if(q.how==='hash'){const n=V.get(phi(...t))||0;tex=String.raw`\phi(s)=\texttt{${phi(...t)}},\quad N(\phi(s))=${n}+1\;\Rightarrow\;\mathcal B=\frac{1}{\surd\overline{\,${n+1}\,}}=${f(1/Math.sqrt(n+1))}`}
      else{const d=classify(D,t);tex=String.raw`D_s(s)=${f(d)}\;\Rightarrow\;p(s)\propto\frac{1-D_s(s)}{D_s(s)}=\frac{${f(1-d)}}{${f(d)}}=${f((1-d)/d)}`}
      return{big:[[D.length,'spots visited'],[f(mean),'average novelty at visited spots'],[f(m),'novelty at the most novel spot'],...(q.how==='hash'?[[V.size,`patches seen, of ${patches(phi)} on the table`]]:[])],tex,note:q.how==='rnd'?'The equation is for the most novel spot. Novelty is this error divided by the average error before training.':'The equation is for the most novel spot.'}},
    plotLabel:'Target and trained network along the middle of the table',
    plot(svg,q){svg.style.display=q.how==='rnd'?'':'none';if(q.how!=='rnd')return;const P=[],Q=[];let lo=0,hi=0;for(let i=0;i<=60;i++){const x=X[0]+(X[1]-X[0])*i/60,a=net.target(x,0)[1],b=net.guess(x,0)[1];P.push([x,a]);Q.push([x,b]);lo=Math.min(lo,a,b);hi=Math.max(hi,a,b)}chart(svg,{x:X,y:[lo,hi],xl:'left to right, along the middle',yl:'one of the four outputs',series:[{pts:P,color:'currentColor',label:'random target'},{pts:Q,color:'var(--red)',label:'trained copy'}]})}}}
const patches=phi=>{const s=new Set();for(let i=0;i<=90;i++)for(let j=0;j<=55;j++)s.add(phi(X[0]+(X[1]-X[0])*i/90,Z[0]+(Z[1]-Z[0])*j/55));return s.size};
novel.view={eye:[.9,4.9,5],look:[0,.55,-.45]};
