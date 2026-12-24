// Lecture 14, clip 2: Skew-Fit. The robot invents its own goals, and rare states get a larger weight when the goal model is fitted.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp,every} from '../kit.js';import {NX,NZ,D,X0,Z0,N,UNI,cell,mid,H,leftover,skewfit} from './l14-skew.sim.js';
const MAXR=60,CM=18.5,cm=v=>+(v/CM);
export default function skew(st,ui){
  const tb=st.table(4.2,2.9,1.45);tb.position.y=-.085;const sf=surface(st,{x:[X0,X0+NX*D],z:[Z0,Z0+NZ*D],n:72}),dots=new THREE.InstancedMesh(new THREE.SphereGeometry(1,12,8),new THREE.MeshStandardMaterial({color:C.red,roughness:.5}),220);dots.castShadow=true;st.scene.add(dots);
  const lb=st.label('start',[0,0,0]),M=new THREE.Matrix4(),q0=new THREE.Quaternion();let A=null,p={},seed=1,hist=[],todo=0,sig='',ref=new Map(),pick=[];
  const reset=()=>{A=skewfit(rng(seed));hist=[[0,H(A.p)]];todo=0;sig='';pick=[];chooseDots();lb.pos.set(A.start[0]-.02,.12,A.start[1]+.36)};
  const chooseDots=()=>{const n=A.buf.length,k=Math.min(220,n),u=rng(A.k+7);pick=[];for(let i=0;i<k;i++)pick.push(n<=220?i:Math.floor(u()*n))};
  const hOf=v=>Math.min(1.1,.2*Math.sqrt(v*N)); // square root scale: the same everywhere = 0.2 high
  const paint=()=>{const P=A.p,flat=p.view==='w';sf.set((x,z)=>flat?0:hOf(P[cell(x,z)]),(x,z,h)=>flat?ramp(0,C.yellow,0xf4f4f0):ramp(Math.min(1,.06+h*1.9),C.yellow,0xf4f4f0));
    const wm=Math.max(...pick.map(i=>A.w[i])),u=rng(3);dots.count=pick.length;pick.forEach((i,k)=>{const s=A.buf[i],[x,z]=mid(s),r=flat?.01+.075*Math.cbrt(A.w[i]/wm):.02;M.compose(new THREE.Vector3(x+(u()-.5)*D*.8,(flat?0:hOf(P[s]))+r*.8,z+(u()-.5)*D*.8),q0,new THREE.Vector3(r,r,r));dots.setMatrixAt(k,M)});dots.instanceMatrix.needsUpdate=true};
  const miss=()=>cm(+p.miss),one=()=>{A.round(+p.alpha,miss());hist.push([A.k,H(A.p)]);if(hist.length>MAXR*4)hist.shift();chooseDots()};
  const tick=every(.12,()=>{if(todo>0){todo--;one();paint();ui.refresh()}});
  // the same task without skewing, for the chart
  const plain=()=>{const k=p.miss;if(!ref.has(k)){const B=skewfit(rng(seed)),o=[[0,H(B.p)]];for(let i=1;i<=MAXR;i++){B.round(0,miss());o.push([i,H(B.p)])}ref.set(k,o)}return ref.get(k)};
  const go=n=>()=>{seed=1;reset();todo=n};
  const flat40=()=>{seed=1;reset();for(let i=1;i<=40;i++){A.round(0,2/CM);hist.push([i,H(A.p)])}chooseDots()}; // 40 rounds with equal weights, at once
  return{
    controls:[{id:'alpha',label:'Skew exponent α',min:-1.5,max:0,step:.25,value:0,fmt:v=>(+v).toFixed(2)},{id:'miss',label:'How far it misses a goal',min:1,max:10,step:1,value:2,fmt:v=>v+' cm'},{id:'view',type:'choice',label:'What to show',value:'p',options:[['p','Goal model'],['w','Weights']]},
      {id:'r1',type:'button',label:'1 round',run(){todo+=1}},{id:'r10',type:'button',go:1,label:'10 rounds',run(){todo+=10}},{id:'new',type:'button',label:'Start over',run(){reset();ui.set({})}}],
    steps:[
      {text:'A robot sets its own goals on a table. Red dots are places it has reached. The yellow surface is a model fitted to them, and it draws the next goals from it. Each round it tries 60 goals and refits. With $\\alpha=0$ every dot counts the same. Watch 40 rounds.',set:{alpha:0,miss:2,view:'p'},run:go(40)},
      {text:'With equal weights the goals only got to 5.4 of 8.6 bits. A model of what you did proposes more of what you did. Now each dot gets the weight $w=p(x)^{\\alpha}$ with $\\alpha=-1$, shown as its size. The same dots now give goals with 6.5 bits.',set:{alpha:-1,miss:2,view:'w'},run:flat40},
      {text:'Now run the same loop with $\\alpha=-1$. The heap turns into a plateau, and its edge moves outward. After 40 rounds the entropy is almost at its maximum of 8.6 bits. Nobody told the robot how large the table is.',set:{alpha:-1,miss:2,view:'p'},run:go(40)},
      {text:'Half the skew, $\\alpha=-0.5$. Entropy still goes up, only more slowly: 7.6 bits after 40 rounds. The slide says any $\\alpha$ from −1 up to (not including) 0 works. A mild skew is the careful choice when you do not trust the model.',set:{alpha:-.5,miss:2,view:'p'},run:go(40)},
      {text:'A clumsy arm that misses by 10 cm. The goals still become uniform, but you could no longer tell from the end which goal it had. So $\\mathcal I(S;G)$ is only about 1.5 bits. Full credit needs both: varied goals <b>and</b> hitting them.',set:{alpha:-1,miss:10,view:'p'},run:go(40)},
      {text:'Your turn. Get $\\mathcal I(S;G)$ above 5 bits in as few rounds as you can. Which two sliders matter, and which one is something you can only improve by training the policy?',set:{alpha:-.25,miss:4,view:'p'},run:go(0)}],
    update(q){p=q;if(!A)reset();const s=[p.alpha].join();if(s!==sig){sig=s;A.fit(+p.alpha);hist[hist.length-1][1]=H(A.p)}paint()},
    frame(dt){tick(dt)},
    live(){const h=H(A.p),l=leftover(A.p,miss()),I=Math.max(0,h-l),P=A.plain,vis=[...new Set(A.buf)];let a=vis[0],b=vis[0];for(const s of vis){if(P[s]>P[a])a=s;if(P[s]<P[b])b=s}const al=+p.alpha,f=v=>v.toFixed(4);
      return{big:[[A.k,'rounds'],[h.toFixed(1),`bits, entropy of the goals (at most ${UNI.toFixed(1)})`,h<6&&A.k>20],[I.toFixed(1),'bits, mutual information I(S;G)',I<2.5&&A.k>5],[Math.round(100*vis.length/N)+'%','of the table reached']],
        tex:String.raw`\begin{aligned}\frac{w(\text{rarest dot})}{w(\text{most common})}&=\Big(\frac{${f(P[b])}}{${f(P[a])}}\Big)^{${al}}=${((P[b]/P[a])**al).toFixed(al?1:0)}\\[3pt]\mathcal I(S;G)&=\mathcal H(G)-\mathcal H(G\mid S)=${h.toFixed(2)}-${l.toFixed(2)}=${I.toFixed(2)}\end{aligned}`,note:''}},
    plotLabel:'Entropy of the goals against rounds',
    plot(svg){const x0=Math.max(0,A.k-MAXR);chart(svg,{x:[x0,x0+MAXR],y:[4,UNI],xl:'rounds',yl:'entropy of the goals in bits. Top: every place equally likely',mark:A.k,series:[...(x0?[]:[{pts:plain(),color:'currentColor',label:'never skewed',dash:1}]),{pts:hist.filter(h=>h[0]>=x0),color:'var(--red)',label:'this run'}]})}}}
skew.view={eye:[1.9,3.6,4.3],look:[0,.05,.05]};
