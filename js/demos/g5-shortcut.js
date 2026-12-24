// Guest talk 5: a flow policy that knows how long its steps are, and so can act in one network call.
import {THREE,C,rng,chart} from '../stage.js';
import {MU,SD,MUG,M,LV,vel,path,judge,teacher,build,pdf} from './g5-shortcut.sim.js';
export const CALLS=[1,2,4,8,16,32,64,128],MS=20;
const X=t=>-2.5+4.4*t,ZS=1.05,N=24,pct=v=>(v*100<9.95?(v*100).toFixed(1):Math.round(v*100))+'%';
export default function shortcut(st){
  st.mesh(new THREE.BoxGeometry(5.9,.06,4.6),C.table,[.1,-.03,0]).castShadow=false;st.mug(X(1)+.42,0);
  const zone=new THREE.Mesh(new THREE.BoxGeometry(.06,.012,2*MUG*ZS),new THREE.MeshBasicMaterial({color:C.ink}));zone.position.set(X(1)+.04,.006,0);st.scene.add(zone);
  st.label('noise, t = 0',[X(0),.35,-1.9]);st.label('actions, t = 1',[X(1)-.1,.35,-1.9]);st.label('pass on the left',[X(1)+.45,.05,-MU*ZS-.25]);st.label('pass on the right',[X(1)+.45,.05,MU*ZS+.25]);
  const demo=[];for(let i=0;i<=120;i++){const z=-2+4*i/120;demo.push([X(1)+.04,.02+.3*.5*(pdf(z,-MU,SD)+pdf(z,MU,SD)),z*ZS])}st.line(demo,{color:C.ink,width:3});
  const ghost=st.group(),lines=st.group(),teach=st.group(),balls=Array.from({length:N},()=>st.mesh(new THREE.SphereGeometry(.05,14,10),C.red)),u0=rng(11),start=Array.from({length:N},(_,i)=>i?Math.max(-2,Math.min(2,u0.normal())):.62);
  for(const x of start)st.line(path(x,128,'flow').filter((_,i)=>i%4===0).map((z,i)=>[X(i/32),.012,z*ZS]),{color:C.grey,width:2,opacity:.75,parent:ghost});
  const l1=st.label('two half steps',[0,0,0]);let P=[],prog=0,memo=new Map(),r,ex;
  const run=(n,k,t)=>{const key=[n,k,t].join();if(!memo.has(key))memo.set(key,judge(n,k,t,rng(1)));return memo.get(key)};
  return{
    controls:[{id:'k',type:'choice',label:'Policy',value:'flow',options:[['flow','Plain flow policy'],['cut','Shortcut policy']]},{id:'n',label:'Network calls per action',min:0,max:7,step:1,value:7,fmt:v=>CALLS[v]},{id:'t',label:'Doublings trained (shortcut only)',min:0,max:LV,step:1,value:LV},{id:'w',type:'toggle',label:'Show how one step is taught',value:false}],
    steps:[
      {text:'A flow policy starts from random noise (left) and follows the learned velocity to an action (right). The actions say how far to the side the arm passes a mug. The demos pass left or right. With 128 small steps, almost no action hits the mug.',set:{k:'flow',n:7,t:7,w:false}},
      {text:'128 network calls are slow. So take one big step. The first velocity points at the average of all demos, and the average is straight into the mug. Every action hits it. The grey lines show the correct paths.',set:{k:'flow',n:0,t:7,w:false}},
      {text:'A shortcut policy gets one more input: how long the step will be. With one call, it jumps straight to where the curved path would have ended. It hits the mug in 1.9% of the cases.',set:{k:'cut',n:0,t:7,w:false}},
      {text:'How did it learn that? Look at one noise value. The network first takes two half steps (yellow). Then the big step is trained to land in the same place (red). No second network and no extra training phase.',set:{k:'cut',n:0,t:7,w:true}},
      {text:'The half steps were taught by quarter steps, and so on, down to 1/128. That makes 7 doublings. Here only 6 were trained, so the network has never seen a step of length 1. One call now hits the mug 75% of the time.',set:{k:'cut',n:0,t:6,w:false}},
      {text:'Your turn. At most 5% of the actions may hit the mug. What is the smallest number of calls for the plain flow policy? And for the shortcut policy? How much time does that save per action?',set:{k:'flow',n:1,t:7,w:false}}],
    update(p){const n=CALLS[p.n],t=+p.t;r=run(n,p.k,t);P=start.map(x=>path(x,n,p.k,t));ex=start.reduce((s,x,i)=>s+Math.abs(P[i].at(-1)-path(x,128,'flow').at(-1))/N,0);lines.wipe();teach.wipe();const w=p.w&&p.k==='cut'&&t===LV&&n<128;
      P.forEach((q,i)=>{if(!w||!i)st.line(q.map((z,j)=>[X(j/n),.035,z*ZS]),{color:C.red,width:i||!w?3:6,parent:lines})});ghost.visible=!w;l1.on=w;balls.forEach((b,i)=>b.visible=!w||!i);
      if(w)for(let k=0;k<n;k++){const T=teacher(P[0][k],k,n),y=.05;st.line([0,1,2].map(j=>[X((k+j/2)/n),y,T[j]*ZS]),{color:C.yellow,width:6,parent:teach});if(!k)l1.pos.set(X(.5/n),.12,T[1]*ZS+.2)}prog=0},
    frame(dt){prog+=dt*.45;if(prog>1.5)prog=0;const f=Math.min(1,prog);balls.forEach((b,i)=>{const q=P[i],n=q.length-1,k=f*n,a=Math.min(n-1,Math.floor(k));b.position.set(X(f),.075,(q[a]+(q[a+1]-q[a])*(k-a))*ZS)})},
    live(p){const n=CALLS[p.n],f=v=>(Math.abs(v)<.005?0:v).toFixed(2),g=v=>v<0?`(${f(v)})`:f(v),x=start[0],q=P[0],v=(q[1]-q[0])*n;let tex;if(p.k==='flow')tex=String.raw`x_{t+d}=x_t+d\,v(x_t,t):\quad ${f(x)}+${n===1?'1':String.raw`\tfrac1{${n}}`}\cdot${g(v)}=${f(q[1])}`;else if(+p.t<LV&&n===1||n===128)tex=String.raw`x_{t+d}=x_t+d\,s(x_t,t,d):\quad ${f(x)}+${n===1?'1':String.raw`\tfrac1{${n}}`}\cdot${g(v)}=${f(q[1])}`;else{const T=teacher(x,0,n);tex=String.raw`s(x,0,2d)=\tfrac12\big(s(x,0,d)+s(x',d,d)\big)=\tfrac12\big(${f(T[3])}${T[4]<0?'-':'+'}${f(Math.abs(T[4]))}\big)=${f((T[3]+T[4])/2)}`}
      return{big:[[n,n>1?'network calls per action':'network call per action'],[pct(r.hit),'of the actions hit the mug',r.hit>.05],[(n*MS).toLocaleString()+' ms',`to compute an action, at ${MS} ms per call`],[f(ex),'average distance to the correct end point',ex>.1]],tex,
        note:p.k==='cut'?'Here every step size is stored exactly in a table. A real network adds its own errors.':'The velocity is the exact optimum of flow matching for these demos.'}},
    plotLabel:'Share of actions that hit the mug, for each number of calls',
    plot(svg,p){const S=k=>CALLS.map((n,i)=>[i,run(n,k,+p.t).hit*100]);chart(svg,{x:[0,7],y:[0,100],xl:'number of calls: 1, 2, 4, 8, 16, 32, 64, 128',yl:'% that hit the mug',mark:+p.n,series:[{pts:S('flow'),color:'currentColor',label:'plain flow'},{pts:S('cut'),color:'var(--red)',label:'shortcut'}]})}}}
shortcut.view={eye:[-.5,4.6,3.9],look:[.1,0,.1]};
