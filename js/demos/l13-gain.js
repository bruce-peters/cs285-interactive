// Clip 6: model error against information gain as a bonus. Four buttons with meters, one of them noisy. Exact Gaussian belief updates.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {curious,fade} from './l13-gain.sim.js';
export const TH=[.8,-.5,.3,-.8],SD=.3,L='ABCD';
const XS=[-1.38,-.46,.46,1.38],ZB=-.68,TOP=-.34,LEN=1.42,R=3,M=40,zv=v=>TOP+LEN*(R-Math.max(-R,Math.min(R,v)))/(2*R),memo=new Map();
export default function gain(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.004;const col=(g,c,x,y,z)=>st.mesh(g,c,[x,y,z]);let A=null,p={},sig='',seed=1,todo=0,job=null,wait=0;
  const lanes=XS.map((x,i)=>{col(new THREE.BoxGeometry(.8,.02,LEN+.04),0xf4f4f1,x,.01,TOP+LEN/2);
    const g=new THREE.BufferGeometry(),pos=new Float32Array((M+1)*6),ix=[];for(let k=0;k<M;k++)ix.push(2*k,2*k+1,2*k+2,2*k+1,2*k+3,2*k+2);g.setAttribute('position',new THREE.BufferAttribute(pos,3));g.setIndex(ix);
    const m=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:0xe58a83,side:THREE.DoubleSide}));m.position.y=.026;m.frustumCulled=false;st.scene.add(m);
    col(new THREE.BoxGeometry(.78,.02,.026),C.ink,x,.032,zv(TH[i]));const base=col(new THREE.CylinderGeometry(.19,.21,.06,32),0x5b6266,x,.03,ZB),cap=col(new THREE.CylinderGeometry(.12,.12,.06,28),C.red,x,.085,ZB);
    const bar=col(new THREE.BoxGeometry(.09,1,.09),C.yellow,x+.33,.1,ZB),dot=col(new THREE.SphereGeometry(.055,20,14),C.yellow,x,.09,0);dot.visible=false;
    return{x,g,pos,cap,bar,dot,lb:st.label('',[x,.02,TOP+LEN+.18])}});
  st.label('true average',[XS[0]-.78,.05,zv(TH[0])]);st.label('bonus',[XS[3]+.68,.18,ZB]);
  const noise=()=>[SD,SD,SD,+p.s];
  function fresh(){A=curious(TH,noise(),p.rule,rng(seed*7+1));todo=0;job=null;arm.job=null;paint()}
  function paint(){const top=Math.max(1e-9,...A.want.filter(v=>v<9));lanes.forEach((l,i)=>{const s=Math.sqrt(A.v[i]);for(let k=0;k<=M;k++){const v=A.mu[i]+(k/M*2-1)*2.6*s,w=.37*Math.exp(-.5*((v-A.mu[i])/s)**2);l.pos.set([l.x-w,0,zv(v),l.x+w,0,zv(v)],k*6)}l.g.attributes.position.needsUpdate=true;
      const b=A.n[i]?A.want[i]:0,h=Math.max(.01,.7*b/Math.max(top,1e-9));l.bar.scale.y=h;l.bar.position.y=.02+h/2;l.lb.text(`${L[i]}: ${A.n[i]} ${A.n[i]===1?'press':'presses'}`)});
    const e=A.log.at(-1);lanes.forEach((l,i)=>{const q=A.log.findLast(e=>e.a===i);l.dot.visible=!!q;if(q)l.dot.position.z=zv(q.y);l.dot.material.opacity=1;l.dot.scale.setScalar(e&&e.a===i?1.25:.75)})}
  const skip=n=>{for(let i=0;i<n;i++)A.press()};
  return{
    controls:[{id:'rule',type:'choice',label:'Bonus',value:'error',options:[['error','Model error'],['gain','Information gain']]},{id:'s',label:'Noise of button D',min:.1,max:3,step:.1,value:1.5,fmt:v=>(+v).toFixed(1)},
      {id:'many',type:'button',go:1,label:'50 presses',run(){todo+=50}},{id:'new',type:'button',label:'Start over',run(){seed++;fresh()}}],
    steps:[
      {text:'There is no reward here, only a bonus for learning. Each button moves a meter. Red is the robot\'s belief about the average reading, black the true average, the yellow ball the last reading. Button D has a loose cable, so its readings jump around.',set:{rule:'error',s:1.5},run(){sig='';seed=1;skip2=6}},
      {text:'100 presses with model error as the bonus: $\\lVert\\hat f(a)-y\\rVert^2$. The arm presses the button that paid the highest bonus lately. D can never be predicted, so its error never fades. The arm keeps pressing D and has tried C only once.',set:{rule:'error',s:1.5},run(){sig='';seed=1;skip2=100}},
      {text:'Same start, but the bonus is how far the reading moved the belief: the KL divergence from the old red shape to the new one. When the belief about D is narrow, even a surprising reading hardly moves it. The arm turns to the other buttons.',set:{rule:'gain',s:1.5},run(){sig='';seed=1;skip2=100}},
      {text:'Start over and watch the numbers. The first press of a button moves the belief a lot. Later presses move it less and less. The chart shows how both bonuses for D fade: information gain goes to 0, model error levels off at the noise.',set:{rule:'gain',s:1.5},run(){sig='';seed=2;skip2=0}},
      {text:'Your turn. Model error is not always a bad bonus. Lower the noise of D until it gets fewer than 25 of the first 100 presses. What does this say about which robot tasks suit an error bonus?',set:{rule:'error',s:1.5},run(){sig='';seed=1;skip2=100}}],
    update(q,ch){p=q;const s=q.rule+q.s;if(s!==sig){const own=ch&&'rule'in ch&&'s'in ch;sig=s;fresh();skip(own?skip2:100);paint()}},
    frame(dt){if(!A)return;
      if(todo>0){const n=Math.min(todo,Math.max(1,Math.round(dt*50)));skip(n);todo-=n;paint();ui.refresh();return}
      if(!arm.job){if((wait+=dt)>.35){wait=0;const a=A.next(),x=XS[a];job={a,done:false};arm.play([[x,.42,ZB],[x,.09,ZB],[x,.42,ZB]],{once:true,pause:0})}}
      else{arm.drive(dt);const j=arm.job;if(job){lanes[job.a].cap.position.y=Math.min(.085,arm.pos.y-.03<.085&&Math.abs(arm.pos.x-XS[job.a])<.05?arm.pos.y-.035:.085);if(!job.done&&j.i>=j.way.length-1){job.done=true;A.press(job.a);paint();ui.refresh()}}if(j.done){if(job)lanes[job.a].cap.position.y=.085;arm.job=null;job=null}}},
    live(q){const e=A.log.at(-1),f=(v,k=2)=>(Math.abs(v)<.5*10**-k?0:v).toFixed(k),D=A.n[3],s=v=>v<0?`(${f(v)})`:f(v);let tex=String.raw`\text{no presses yet}`;
      if(e){const[m0,v0]=e.old,[m1,v1]=e.now;tex=q.rule==='error'?String.raw`\text{bonus}=(\hat f-y)^2=(${f(m0)}-${s(e.y)})^2=${f(e.error)}`:String.raw`D_{\mathrm{KL}}=\ln\frac{\sigma}{\sigma'}+\frac{\sigma'^2+(\mu'-\mu)^2}{2\sigma^2}-\frac12=\ln\frac{${f(Math.sqrt(v0))}}{${f(Math.sqrt(v1))}}+\frac{${f(v1,3)}+${f((m1-m0)**2,3)}}{2\times${f(v0,3)}}-\frac12=${f(e.gain,3)}`}
      return{big:[[A.t,'presses so far'],[`${D} of ${A.t}`,'presses went to the noisy button D',A.t>=50&&D/A.t>.4],[e?f(e.error):'0','model error of the last press'],[e?f(e.gain,3):'0','information gain of the last press']],tex,note:e?`The equation is for the last press: button ${L[e.a]}, reading ${f(e.y)}.`:''}},
    plotLabel:'Average bonus on each press of button D, as a share of the first one',
    plot(svg,q){const s=+q.s;if(!memo.has(s))memo.set(s,fade(s,40,3000,rng(2)));const F=memo.get(s),pts=a=>Array.from(a,(v,i)=>[i+1,v/a[0]]);chart(svg,{x:[1,40],y:[0,1],xl:'press of button D',yl:'bonus, first press = 1',series:[{pts:pts(F.E),color:q.rule==='error'?'var(--red)':'currentColor',label:'model error',dash:q.rule!=='error'},{pts:pts(F.G),color:q.rule==='gain'?'var(--red)':'currentColor',label:'information gain',dash:q.rule!=='gain'}]})}}}
let skip2=0; // presses a walk step makes at once
gain.view={eye:[.5,4.7,4.9],look:[.05,.3,-.15]};
