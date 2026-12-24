// Clip 3, second demo: the actor half of going off-policy. Which action goes into the gradient?
import {THREE,C,rng,chart} from '../stage.js';import {arrow} from '../kit.js';import {cloud} from './l6-pick.js';
import {BEST,SIG,Q,Vpi,grad,olds,step} from './l6-replay.sim.js';
const X=a=>(a-5)*.4,Y=q=>.55+(Math.max(-25,q)+25)/25*1.05;
export default function actor(st,ui){
  st.line(Array.from({length:101},(_,i)=>[X(i/10),Y(Q(i/10)),0]),{width:4,color:C.yellow});st.mesh(new THREE.BoxGeometry(4.3,.02,.5),0xe6e6e2,[0,-.012,0]);
  for(let a=0;a<=10;a+=2)st.label(a+' N',[X(a),-.16,.2]);st.label('Q: how good each force is',[X(5),Y(0)+.32,0]);
  const S=new THREE.Shape(),bell=st.mesh(new THREE.PlaneGeometry(1,1),C.red,[0,0,.02]);{const p=[];for(let k=-40;k<=40;k++)p.push([k/40*3.2*SIG*.4,.42*Math.exp(-((k/40*3.2)**2)/2)]);S.moveTo(p[0][0],0);p.forEach(q=>S.lineTo(...q));S.lineTo(p.at(-1)[0],0);bell.geometry=new THREE.ShapeGeometry(S);bell.material.side=THREE.DoubleSide}
  const lm=st.label('policy now',[0,.5,.02]),D=cloud(st,80,{r:.035}),push=arrow(st,[0,0,0],[.1,0,0],{color:C.red,r:.018});
  let mu=8,old=[],g=0,acts=[],hist=[],todo=0,u=rng(3),sig='',k=0;const reset=()=>{mu=8;u=rng(3);hist=[[0,8]];todo=0};
  const look=p=>{acts=p.own?old.map((_,i)=>mu+SIG*Z[i]):old;g=grad(mu,acts);bell.position.x=X(mu);lm.pos.set(X(mu),.56,.02);const c=p.own?C.yellow:0x33342f;D.put(acts.map((a,i)=>[X(a),Y(Q(a))+.03,.03+.02*(i%5)]),acts.map(()=>c));const d=Math.max(-.7,Math.min(.7,g*.06));push.move([X(mu),.06,.12],[X(mu)+(Math.abs(d)<.02?0:d),.06,.12])};
  const v0=rng(9),Z=Array.from({length:60},()=>v0.normal());
  return{
    controls:[{id:'own',type:'toggle',label:'Draw actions from the policy now',value:false},{id:'go',type:'button',go:true,label:'Train 150 updates',run(){todo+=150}},{id:'new',type:'button',label:'Start over',run(){reset();look(ui.p)}},{id:'m',label:'Stored forces, around',min:1,max:9,step:.5,value:2,fmt:v=>(+v).toFixed(1)+' N'}],
    steps:[
      {text:'The policy (red) picks a grip force, now around 8 N. The yellow curve is $Q$, and 5 N is best. We know $Q$ exactly here, so anything that goes wrong comes from the actor update. Black dots are forces an old policy tried, around 2 N.',run:reset,set:{own:false,m:2}},
      {text:'The red arrow is the update. The old forces near 2 N score a little better than the policy does on average, so it points toward them. That looks fine. Press Train and see how far the policy gets.',run:reset,set:{own:false,m:2}},
      {text:'It hovers near 8 N and never finds 5. Every stored force looks about as good as the policy itself, so the advantage is near 0. The buffer never says what happens around the policy’s own choices.',run(){reset();todo=300},set:{own:false,m:2}},
      {text:'Same buffer, but the action is drawn fresh from the policy (yellow dots) and scored with $Q$. Now the update compares nearby choices and walks to 5 N. No robot time was needed: drawing an action and asking $Q$ is only computing.',run(){reset();todo=300},set:{own:true,m:2}},
      {text:'With stored forces around 3.5 N the policy settles near 6.5 N, the mirror image on the other side of 5. The mistake is not noise. More updates will not fix it.',run(){reset();todo=300},set:{own:false,m:3.5}},
      {text:'Your turn. Switch fresh actions off and pick the buffer so that the policy still ends at 5 N. Why is that no use in practice?',run(){reset();todo=0},set:{own:false,m:7}}],
    update(p){const s=''+p.m;if(s!==sig){sig=s;old=olds(+p.m,60,rng(7))}look(p)},
    frame(dt,t,p){if(!todo)return;const n=Math.min(todo,Math.max(1,Math.round(90*Math.min(dt,.05))));for(let i=0;i<n;i++){mu=step(mu,old,p.own,u).mu;hist.push([hist.length,mu])}todo-=n;look(p);if(!todo||++k%4===0)ui.refresh()},
    live(p){const m=acts.reduce((a,b)=>a+b,0)/acts.length,A=Q(m)-Vpi(mu),off=Math.abs(mu-BEST);return{big:[[mu.toFixed(1)+' N','force the policy aims for',off>.5],[BEST+' N','best force'],[(hist.length-1)+'','updates done']],
      tex:String.raw`\nabla J\approx\frac1N\sum_i\frac{a_i-\mu}{\sigma^2}\,\big(Q(a_i)-V\big)\qquad\text{at the average action: }\frac{${m.toFixed(1)}-${mu.toFixed(1)}}{0.36}\cdot(${A.toFixed(1)})`,
      note:!p.own&&hist.length>100&&off<.4?'It ends at 5 N only because the buffer already sits on the answer.':''}},
    plotLabel:'Force the policy aims for against training updates',
    plot(svg){chart(svg,{x:[0,Math.max(150,hist.length)],y:[0,10],xl:'updates',yl:'force (N)',series:[{pts:hist,color:'var(--red)',label:'policy'},{pts:[[0,BEST],[Math.max(150,hist.length),BEST]],color:'light-dark(#8a7400,#e0bf2e)',label:'best',dash:1}]})}}}
actor.view={eye:[0,1.5,4.3],look:[0,.72,0]};
