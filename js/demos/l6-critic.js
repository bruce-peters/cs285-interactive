// Clip 3: the critic half of going off-policy. Fit a critic for the new policy from a replay buffer that old policies helped to fill.
import {THREE,C,rng} from '../stage.js';import {bars} from '../kit.js';
import {N,G,truth,buffer,fit,rms} from './l6-replay.sim.js';
const H=.15,X=s=>(s-(N-1)/2)*.42,NEW=.9,f=v=>v.toFixed(1),NAME={V:'V, next state only',Qbuf:'Q, next action from the buffer',Q:'Q, next action from the policy now'};
export default function critic(st,ui){
  const B=bars(st,{n:N,x:[X(0)-.21,X(N-1)+.21],depth:.26,width:.62,height:H,color:C.red}),g=st.group(),arrows=st.group(),t1=truth(NEW);
  st.mesh(new THREE.BoxGeometry(N*.42+.2,.03,1.5),0xe6e6e2,[0,-.016,.45]);st.mesh(new THREE.BoxGeometry(.3,.12,.5),C.yellow,[X(N),.04,0]);st.mesh(new THREE.BoxGeometry(.3,.04,.5),C.ink,[X(-1),0,0]);
  st.label('pays 10',[X(N)+.05,-.05,.5]);st.label('pays 0',[X(-1)-.05,-.05,.5]);st.line([...t1].map((v,s)=>[X(s),v*H,.18]),{width:4,color:C.ink});st.label('true V of the policy now',[X(1)-.1,t1[1]*H+.42,.18]);
  const lo=st.label('true V of the old policy',[X(6)+.2,.35,.18]);
  const cone=new THREE.ConeGeometry(.045,.13,10),mk=c=>new THREE.MeshStandardMaterial({color:c,roughness:.6}),M=[mk(0x55564f),mk(C.yellow)];
  let sig='',D=[],F={},E={};
  return{
    controls:[{id:'m',type:'choice',label:'What to fit',value:'V',options:[['V','Fit V'],['Qbuf','Fit Q, a′ from buffer'],['Q','Fit Q, a′ from policy now']]},{id:'share',label:'Old data in the buffer',min:0,max:100,step:5,value:0,fmt:v=>v+'%'},{id:'old',label:'Old policy moves right',min:10,max:90,step:10,value:50,fmt:v=>v+'%'}],
    steps:[
      {text:'A part on a rail again. The policy now moves right 90% of the time. The small arrows are steps in the buffer, all taken by the policy itself (yellow). Fitting $\\hat V$ to $r+\\gamma\\hat V(s\')$ lands on the true values.',set:{m:'V',share:0,old:50}},
      {text:'Now fill the buffer with steps from an older policy that moved right only half the time (grey). The same fit gives the value of the old policy, not of the one we have now. This is the first thing that breaks.',set:{m:'V',share:100,old:50}},
      {text:'Try $Q(s,a)$, but take the next action $a\'$ that is stored in the buffer. Still wrong. The first action is now part of the input, but the action after it was picked by the old policy.',set:{m:'Qbuf',share:100,old:50}},
      {text:'Draw $a\'$ from the policy we have now. The network answers what happens after $(s,a)$ and we supply the choice that follows. Not one step in this buffer is ours, and the fit is right.',set:{m:'Q',share:100,old:50}},
      {text:'A real buffer is a mix. With half of the data old, fitting V blends the two policies into the value of neither one.',set:{m:'V',share:50,old:50}},
      {text:'Your turn. Keep the buffer 100% old and find an old policy for which fitting V is harmless. What does that say about small policy updates?',set:{m:'V',share:100,old:30}}],
    update(p){const s=p.share+':'+p.old;if(s!==sig){sig=s;D=buffer(4000,p.share/100,p.old/100,NEW,rng(6));E={};F={};const t0=truth(p.old/100);g.wipe();lo.on=p.share>0&&+p.old<90;if(lo.on){st.line([...t0].map((v,i)=>[X(i),v*H,.18]),{width:3,color:0x77786f,parent:g});lo.pos.set(X(6)+.15,t0[6]*H-.14,.3)}
        arrows.wipe();const u=rng(4),n=new Array(N).fill(0),cut=Math.round(p.share/100*99);let k=0;for(const b of[...buffer(cut,1,p.old/100,NEW,rng(8)),...buffer(99-cut,0,0,NEW,rng(18))]){const m=new THREE.Mesh(cone,M[k<cut?0:1]),c=n[b.s]++;k++;m.rotation.z=b.a?-Math.PI/2:Math.PI/2;m.position.set(X(b.s)-.1+(c%2)*.2,.035,.42+Math.floor(c/2)*.085);if(m.position.z<1.2)arrows.add(m)}}
      F[p.m]??=fit(D,p.m,NEW);E[p.m]??=rms(F[p.m].V,t1);B.set(F[p.m].V)},
    live(p){const x=F[p.m].X,b=D.find(b=>b.s===4&&b.a===1&&b.s2===5),v=p.m==='V',q=x.slice?.(10,12),y=v?G*x[5]:p.m==='Qbuf'?G*x[10+b.a2]:G*(NEW*x[11]+(1-NEW)*x[10]),e=E[p.m];
      return{big:[[e.toFixed(2),'average error for the policy now',e>.3],[f(F[p.m].V[4]),'fitted value of the middle'],[f(t1[4]),'true value of the middle']],
        tex:v?String.raw`y=r+\gamma\hat V(s')=0+0.95\cdot${f(x[5])}=${f(y)}\qquad\text{depends on who acted, at }s\text{ and after}`:p.m==='Qbuf'?String.raw`y=r+\gamma\hat Q(s',a'_{\text{buffer}})=0+0.95\cdot${f(x[10+b.a2])}=${f(y)}\qquad a'=\text{${b.a2?'right':'left'}, chosen by the old policy}`:String.raw`y=r+\gamma\,E_{a'\sim\pi_\theta}[\hat Q(s',a')]=0+0.95\,(0.9\cdot${f(x[11])}+0.1\cdot${f(x[10])})=${f(y)}`,
        note:p.share==100&&v&&e<.35?'Solved. When the old policy is close to the one now, its data are almost on-policy. Many small updates in between are what makes old data misleading.':''}}}}
critic.view={eye:[0,2.35,4.5],look:[0,.55,.15]};
