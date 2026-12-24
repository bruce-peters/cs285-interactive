// Lecture 1, clip 1: labels from people against the robot's own attempts.
import {THREE,C,rng,Arm,chart} from '../stage.js';import {K,X,mean,truth,labels,best,attempts,curve} from './l1-attempts.sim.js';
const Y=labels(14,rng(2)),AVG=mean(Y),Z=.1,ZB=.72,LEN=.72,WOOD=0xa9744a;let curves={};
export default function tries(st,ui){
  st.table();const arm=new Arm(st),mal=new THREE.Group();st.scene.add(mal);
  const part=(g,c,p,r)=>{const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:c,roughness:.6}));m.position.set(...p);if(r)m.rotation.z=r;m.castShadow=m.receiveShadow=true;mal.add(m);return m};
  part(new THREE.CylinderGeometry(.075,.075,2.2,20),WOOD,[-.05,0,0],Math.PI/2);const head=part(new THREE.BoxGeometry(.34,.3,.62),0x3a3d40,[1.2,.06,0]),wt=part(new THREE.CylinderGeometry(.13,.13,.16,24),0x7d8588,[0,0,0],Math.PI/2);
  const strips=st.group(),dots=st.group(),tl=st.group(),lb=st.label('strip length: success rate so far',[-1.0,.02,ZB+.95]),lt=st.label('line: true rate, hidden',[1.72,.02,ZB+.35]),lp=st.label('',[0,.3,Z]),lr=st.label('',[0,1,Z]);
  let S=null,ph=0,x=0,lift=false,u=rng(5),y=null;
  const pick=p=>p.who==='label'?AVG:X(S.b);
  return{
    controls:[{id:'who',type:'choice',label:'Where the training data comes from',value:'label',options:[['label','People label the photo'],['self','The robot tries and sees']]},
      {id:'n',label:'Attempts so far',min:0,max:200,step:1,value:0},{id:'e',label:'Random tries, ε',min:0,max:1,step:.05,value:.2,fmt:v=>Math.round(v*100)+'%'},{id:'c',label:'True balance point',min:-.6,max:.8,step:.05,value:.5,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:'People marked on photos where to grab this tool (black dots). They chose the middle. A network trained on the marks learns their average, grabs there, and the tool tips out. The true balance point is the grey ring.',set:{who:'label',n:0,e:.2,c:.5}},
      {text:'Now nobody gives a label. The robot grabs, sees lifted (1) or dropped (0), and keeps a success rate per spot (yellow strips). After 8 attempts it trusts a bad spot that worked once in one try.',set:{who:'self',n:8,e:.2,c:.5}},
      {text:'After 150 attempts it grabs near the balance point. No label ever said so. The loop is: act, record what happened, update, act again.',set:{who:'self',n:150,e:.2,c:.5}},
      {text:'Set random tries to 0%. The robot repeats the first spot that worked, a mediocre one, and never learns that a better one is close. It makes its own data, and it stopped making useful data.',set:{who:'self',n:150,e:0,c:.5}},
      {text:'Your turn. The balance point is now far left. Get the true success at the chosen spot above 85% with as few attempts as you can. Then check the chart: were you lucky?',set:{who:'self',n:5,e:.05,c:-.6}}],
    update(p,ch){if(p.who==='label'&&!('who'in ch)&&('n'in ch||'e'in ch))return ui.set({who:'self'}); // these sliders are about the robot
      const n=+p.n,key=p.e+'|'+p.c;S=attempts(n,+p.e,+p.c,rng(13));S.b=best(S.S,S.N,rng(4));y=curves[key]??=curve(+p.e,+p.c,200,120,rng(3));
      const self=p.who==='self';strips.wipe();if(self)for(let i=0;i<K;i++){const L=Math.max(.02,(S.N[i]?S.S[i]/S.N[i]:0)*LEN),m=new THREE.Mesh(new THREE.BoxGeometry(.15,i===S.b?.07:.03,L),new THREE.MeshStandardMaterial({color:S.N[i]?i===S.b?C.yellow:0xd9c25a:0x85898a,roughness:.7}));m.position.set(X(i),i===S.b?.035:.015,ZB+L/2);m.castShadow=m.receiveShadow=true;strips.add(m)}
      tl.wipe();if(self)st.line(Array.from({length:41},(_,i)=>{const q=X(0)+(X(K-1)-X(0))*i/40;return[q,.08,ZB+LEN*truth(q,+p.c)]}),{color:C.ink,width:2.5,parent:tl});lt.on=lb.on=self;
      dots.wipe();if(!self)Y.forEach((q,i)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(.05,16,12),new THREE.MeshStandardMaterial({color:C.ink}));m.position.set(q,.05,Z+.3+(i%3)*.13);dots.add(m)});
      lp.text(self?'chosen spot':'where people pointed');lp.on=!self;lr.on=false;wt.position.x=+p.c*1.1-.0;x=pick(p);lp.pos.set(x,.05,Z+.85);ph=0;mal.position.set(0,.09,Z);mal.rotation.set(0,0,0)},
    // reach, close, lift. A bad grab tips toward the heavy side and falls back.
    frame(dt,t,p){ph+=dt;const s=Math.min(1,ph/.8),e=Math.max(0,Math.min(1,(ph-.8)/.6)),g=Math.max(0,Math.min(1,(ph-1.5)/.3)),up=Math.max(0,Math.min(1,(ph-1.9)/1));if(ph-dt<=1.9&&ph>1.9)lift=u()<truth(x,+p.c);
      const a=arm.pos,hy=.75-.6*e+.55*up;arm.tip(ph<.8?a.x+(x-a.x)*Math.min(1,s*.35):x,ph<.8?a.y+(.75-a.y)*Math.min(1,s*.4):hy,Z,{grip:.04-.0265*g,yaw:0});
      if(up>0){if(lift){mal.position.y=.09+.55*up}else{const h=up<.45?up/.45:Math.max(0,1-(up-.45)/.3);mal.position.y=.09+.2*h;mal.rotation.z=-Math.sign(+p.c-x||1)*.32*h}}
      if(up>=.5){lr.on=true;lr.text(lift?'lifted: 1':'dropped: 0');lr.pos.set(x+.75,.75,Z)}
      if(ph>4.2){ph=0;lr.on=false;mal.position.y=.09;mal.rotation.z=0}},
    live(p){const self=p.who==='self',v=truth(pick(p),+p.c),n=S.N[S.b],k=S.S[S.b];return{big:self?[[p.n,'attempts, all made by the robot'],[n?`${k} of ${n}`:'none yet','lifts at the chosen spot'],[Math.round(v*100)+'%','true success there',v<.6]]:[[Y.length,'labels from people'],[AVG.toFixed(2),'the spot the network learns: their average'],[Math.round(v*100)+'%','true success there',v<.6]],
      tex:self?String.raw`a^*=\arg\max_a\hat r(a),\qquad \hat r(a)=\frac{\text{lifts at }a}{\text{tries at }a}=${n?String.raw`\frac{${k}}{${n}}=${(k/n).toFixed(2)}`:'0'}`:String.raw`f_\theta(x)=\frac1{${Y.length}}\sum_{i=1}^{${Y.length}}y_i=${AVG.toFixed(2)}\qquad\text{the balance point is at }${(+p.c).toFixed(2)}`}},
    plotLabel:'True success of the chosen spot against attempts, average of 120 robots',
    plot(svg,p){const q=[];for(let i=0;i<=200;i+=4)q.push([i,y[i]]);const l=truth(AVG,+p.c);chart(svg,{x:[0,200],y:[0,1],xl:'attempts',yl:'true success, average of 120 robots',mark:+p.n,series:[{pts:q,color:'var(--red)',label:'own attempts'},{pts:[[0,l],[200,l]],color:'currentColor',label:'people\'s labels',dash:1}]})}}}
tries.view={eye:[1.1,4.6,5.8],look:[0,.5,-.1]};
