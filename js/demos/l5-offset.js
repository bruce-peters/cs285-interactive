// Clip 2: the same rewards plus a constant. One gradient step, and how much it jumps from batch to batch.
import {THREE,C,rng,chart} from '../stage.js';import {arrow,ball} from '../kit.js';
import {START,HILL,TRIO,base,weight,gradient,draw,step,exact,ALPHA} from './l5-offset.sim.js';
const SX=1.55,H=.27,Z=1.3,BZ=-1.3;
export default function offset(st){
  const X=a=>Math.max(-3,Math.min(3,a*SX)),floor=st.mesh(new THREE.BoxGeometry(6.4,.06,3.4),0xe4e5e2,[0,-1.05,.35]);floor.castShadow=false;
  st.line([[-3,0,0],[3,0,0]],{width:3});st.line([[-3,-.98,Z],[3,-.98,Z]],{width:2});
  const bell=(p,color,op)=>{const s=new THREE.Shape(),f=a=>Math.exp(-((a-p.m)**2)/(2*p.s*p.s))/(p.s*Math.sqrt(2*Math.PI));s.moveTo(-4,0);for(let i=0;i<=120;i++){const x=-4+8*i/120;s.lineTo(x,1.7*f(x/SX))}s.lineTo(4,0);const m=new THREE.Mesh(new THREE.ShapeGeometry(s),new THREE.MeshBasicMaterial({color,transparent:true,opacity:op,side:THREE.DoubleSide,depthWrite:false}));m.position.z=BZ;return m};
  const bells=st.group(),bars=st.group(),hill=st.group(),dots=st.group(),old=st.line([[0,0,BZ],[0,0,BZ]]);old.visible=false;
  const lo=st.label('policy now',[0,0,BZ]),ln=st.label('after one step',[0,0,BZ]);st.label('action a →',[2.6,.02,.32]);st.label('weight',[-2.6,.1,0]);const lc=st.label('one dot = one batch’s new mean',[0,-.98,Z+.62]);
  const goal=st.mesh(new THREE.CylinderGeometry(.03,.03,.5,12),C.yellow,[0,-.8,Z]),la=st.label('average step',[0,-.4,Z]);
  let g=[0,0],q=START,A=[],wrong=0,ex=null;
  return{
    controls:[{id:'ml',type:'choice',label:'What multiplies each sample',value:'r',options:[['r','Weight: reward + c'],['1','Weight: 1 (maximum likelihood)']]},{id:'c',label:'Constant c added to every reward',min:-3,max:4,step:.1,value:0,fmt:v=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(1)},{id:'N',label:'Runs per batch, N',min:3,max:100,step:1,value:3}],
    steps:[
      {text:'Three runs. The left one scored badly (black bar, below zero). The two on the right scored well (yellow). Arrows show which way each run pushes the policy: toward the good runs, away from the bad one. After one step the policy (red) has moved right.',set:{ml:'r',c:0,N:3,trio:true}},
      {text:'Add 3 to every reward. The ranking has not changed, but now even the bad run has a positive weight, so it pulls the policy left, toward itself. Instead of moving over cleanly, the policy spreads out to cover all three.',set:{ml:'r',c:3,N:3,trio:true}},
      {text:'Now pick $c$ so the best run scores exactly 0. The good runs no longer pull at all. The only thing left to learn from is the bad run, which pushes the policy away, to anywhere else.',set:{ml:'r',c:-.9,N:3,trio:true}},
      {text:'Fresh runs, 10 per batch. In front, each dot is where <i>one batch</i> would put the mean. With $c=0$ the dots sit close to the average step, and nearly every batch moves the right way.',set:{ml:'r',c:0,N:10,trio:false}},
      {text:'Same batches with $c=3$. The average step is exactly the same, but the dots spread out, and about 1 in 4 batches now moves the mean the wrong way. This is what "high variance" means.',set:{ml:'r',c:3,N:10,trio:false}},
      {text:'Weight 1 on every run: maximum likelihood on your own runs. You copy good and bad alike, so on average the policy goes nowhere. The rewards are what give the update a direction.',set:{ml:'1',c:0,N:10,trio:false}},
      {text:'Your turn. Keep $c=3$. How many runs per batch does it take to get back under 5% wrong moves? Then compare with what $c=0$ needs.',set:{ml:'r',c:3,N:10,trio:false}}],
    update(p,ch){const ml=p.ml==='1',c=+p.c,N=+p.N;if(ch&&'N'in ch&&!('trio'in ch))p.trio=false;const u=rng(41);A=p.trio?TRIO:draw(N,u);g=gradient(A,c,ml);q=step(g);ex=exact(c,ml);
      bells.wipe();bells.add(bell(START,C.ink,.25),bell(q,C.red,.55));lo.pos.set(-.62*SX,1.0,BZ);ln.pos.set(X(q.m)+.95*Math.max(.5,q.s)*SX,.9/q.s*.62,BZ);
      bars.wipe();const w=N>40?.02:N>12?.035:.06;for(const a of A){if(Math.abs(a*SX)>3)continue;const v=weight(a,c,ml)*H,m=new THREE.Mesh(new THREE.BoxGeometry(w,Math.max(.01,Math.abs(v)),.12),new THREE.MeshStandardMaterial({color:v>0?C.yellow:C.ink,roughness:.6}));m.position.set(a*SX,v/2,0);bars.add(m);
        if(N<=12){const L=Math.min(.55,Math.abs(v)*.45+.1)*Math.sign(a-START.m)*Math.sign(v||0),y=v+(v>0?.09:-.09);if(Math.abs(v)>.015)arrow(st,[a*SX,y,0],[a*SX+L,y,0],{color:C.ink,r:.024,parent:bars})}}
      hill.wipe();const P=[];for(let i=0;i<=90;i++){const x=-3+6*i/90;P.push([x,weight(x/SX,c,ml)*H,0])}st.line(P,{color:C.yellow,width:2.5,opacity:.8,parent:hill});
      dots.wipe();wrong=0;const v=rng(77),B=N>40?700:1500,D=[],SH=new THREE.SphereGeometry(.035,10,8),MT=new THREE.MeshStandardMaterial({color:C.red});for(let i=0;i<B;i++){const h=gradient(draw(N,v),c,ml)[0];wrong+=(h<=0)/B;if(i<140)D.push(h)}
      const I=new THREE.InstancedMesh(SH,MT,D.length),M=new THREE.Matrix4();D.forEach((h,i)=>I.setMatrixAt(i,M.makeTranslation(X(START.m+ALPHA*h),-.96,Z+((i*.618)%1-.5)*.36)));dots.add(I);const mx=X(START.m+ALPHA*ex.mean);goal.position.x=mx;la.pos.x=mx},
    live(p){const ml=p.ml==='1',f=v=>(v<-.005?'−':'')+Math.abs(v).toFixed(2),sd=ex.sd/Math.sqrt(+p.N);
      return{big:[[f(ex.mean),'average push on the mean (exact)'],[sd.toFixed(2),`spread of that push with ${p.N} runs`,sd>Math.abs(ex.mean)],[ml?'50%':Math.round(100*wrong)+'%',ml?'of batches go left, 50% go right':'of batches move the mean the wrong way',!ml&&wrong>.1]],
        tex:String.raw`\begin{aligned}\nabla_\theta J&\approx\tfrac1{${p.N}}\textstyle\sum_i\nabla_\theta\log\pi_\theta(a_i)\,${ml?'\\cdot 1':`(r_i${+p.c?(+p.c>0?'+':'-')+Math.abs(+p.c).toFixed(1):''})`}\\${p.trio?`\\text{weights}&=${A.map(a=>weight(a,+p.c,ml).toFixed(2)).join(',\\;\\;')}`:`\\text{new mean}&=0+${ALPHA}\\cdot(${g[0].toFixed(2)})=${q.m.toFixed(2)}\\quad\\text{for this batch}`}\end{aligned}`,
        note:!p.trio&&!ml&&+p.c===3&&wrong<.05?`Solved: about ${p.N} runs. With c = 0, even 3 runs per batch are enough. Same ranking of rewards, about 20 times the data.`:''}}}}
offset.view={eye:[.2,3.3,6.6],look:[0,.0,.05]};
