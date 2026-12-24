// Lecture 18 clip 1: a hidden number z pushed through a curve gives a two-humped p(x). One slice of the surface is the likelihood of one demo.
import {THREE,C,rng,chart} from '../stage.js';import {surface,ramp} from '../kit.js';
import {N,mean,joint,px,need,estimate,relErr,S} from './l18-joint.sim.js';
const X=z=>z*.8-.35,Z=x=>x*1.45,H=.95,HP=.75,ZL=2.9,XL=1.25;
export const big=v=>v<1e6?Math.max(1,Math.round(+v.toPrecision(2))).toLocaleString():v<1e9?(v/1e6).toPrecision(2)+' million':v<1e12?(v/1e9).toPrecision(2)+' billion':'over a trillion';
export default function joint3d(st){
  const S0=surface(st,{x:[X(-ZL),X(ZL)],z:[Z(-XL),Z(XL)],n:190});
  const fl=st.mesh(new THREE.BoxGeometry(5.9,.06,4.9),0xc6caca,[.02,-.04,.2]);fl.castShadow=false;
  const curt=(pts,color,op)=>{const s=new THREE.Shape();s.moveTo(pts[0][0],0);pts.forEach(q=>s.lineTo(...q));s.lineTo(pts.at(-1)[0],0);return new THREE.Mesh(new THREE.ShapeGeometry(s),new THREE.MeshBasicMaterial({color,transparent:true,opacity:op,side:THREE.DoubleSide,depthWrite:false}))};
  const g=st.group(),dots=st.group(),zs=Array.from({length:91},(_,i)=>-ZL+2*ZL*i/90),xs=Array.from({length:91},(_,i)=>-XL+2*XL*i/90),ZF=Z(XL)+.42,XR=X(ZL)+.28;
  st.label('p(z): the prior',[X(-1.9),.25,ZF]);st.label('p(x): what comes out',[XR,1.35,Z(0)]);const lx=st.label('',[0,0,0]);
  st.label('hidden z →',[X(2.35),.02,ZF+.12]);
  const bell=curt(zs.map(z=>[X(z),1.1*N(z,0,1)]),C.ink,.28);bell.position.z=ZF;st.scene.add(bell);st.line(zs.map(z=>[X(z),1.1*N(z,0,1),ZF]),{width:2.5});
  let est=null,p1=0,sig='';
  return{
    controls:[{id:'k',label:'Bend of the curve, k',min:.2,max:6,step:.1,value:3,fmt:v=>(+v).toFixed(1)},{id:'xi',label:'The demo to explain, xᵢ',min:-1,max:1,step:.05,value:.75,fmt:v=>(+v).toFixed(2)},
      {id:'M',label:'Random draws of z, M',min:1,max:4,step:.25,value:3,fmt:v=>Math.round(10**v).toLocaleString()},{id:'d',label:'Hidden numbers, d',min:1,max:20,step:1,value:1}],
    steps:[
      {text:'A gripper passes a mug on the left or right. $x$ is how far to the side it goes (back to front). The model draws a hidden $z$ from a plain bell curve and bends it into an $x$. The red ridge shows which pairs go together. Add it up along $z$ and you get $p(x)$ on the right: two humps.',set:{k:3,xi:.75,M:3,d:1}},
      {text:'Drag the bend $k$ down. The ridge turns into a gentle slope, and the two humps on the right melt into one. The two humps came from the curve. The noise going in was always one plain bell.',set:{k:.5,xi:.75,M:3,d:1}},
      {text:'Now the black slice. It holds everything the model says about one demo, $x_i=0.75$. Its <b>area</b> is $p(x_i)$, the likelihood we want to raise. Its <b>shape</b> is $p(z|x_i)$: any $z$ above about 0.5 could have made this demo. Drag $x_i$ to 0 and compare.',set:{k:3,xi:.75,M:3,d:1}},
      {text:'Can we skip the integral? Draw $z$ at random and average $p(x_i|z)$. Yellow draws land on the hump and count. Grey ones add almost nothing. With one hidden number, 1,000 draws are plenty: the chart settles at 1, the right answer.',set:{k:3,xi:.75,M:3,d:1}},
      {text:'Now give the model 10 hidden numbers, one for each of 10 waypoints. A draw only counts if all 10 fit at once. The estimate falls to nearly 0, and a good one needs over a million draws. This is for <i>one</i> demo and <i>one</i> training step.',set:{k:3,xi:.75,M:3,d:10}},
      {text:'Your turn. You can afford 10,000 draws per demo. How many hidden numbers can you have before the draws needed pass that? Then move $x_i$ to 0.40, a less common demo, and check again.',set:{k:3,xi:.75,M:4,d:2}}],
    update(p,ch){const k=+p.k,xi=+p.xi,M=Math.round(10**+p.M),d=+p.d;
      if(!ch||'k'in ch||'xi'in ch){S0.set((x,z)=>H*joint(z/1.45,(x+.35)/.8,k),(x,z,h)=>ramp(h/.75,C.red));g.wipe();
        const s=curt(zs.map(z=>[X(z),H*joint(xi,z,k)+.012]),C.ink,.5);s.position.z=Z(xi);g.add(s);st.line(zs.map(z=>[X(z),H*joint(xi,z,k)+.014,Z(xi)]),{width:3.5,parent:g});
        const P=xs.map(x=>px(x,k)),w=curt(xs.map((x,i)=>[-Z(x),Math.min(1.3,HP*P[i])]),C.red,.35);w.rotation.y=Math.PI/2;w.position.x=XR;g.add(w);st.line(xs.map((x,i)=>[XR,Math.min(1.3,HP*P[i]),Z(x)]),{color:C.red,width:3.5,parent:g});
        p1=px(xi,k);st.line([[X(ZL),.02,Z(xi)],[XR,.02,Z(xi)],[XR,Math.min(1.3,HP*p1),Z(xi)]],{width:3,parent:g});lx.pos.set(X(-ZL)+.1,.12,Z(xi));lx.text('slice at xᵢ')}
      const s=[k,xi,M,d].join();if(s!==sig){sig=s;est=estimate(xi,k,d,M,rng(3))}
      dots.wipe();for(const[z,ok]of est.first){if(Math.abs(z)>ZL)continue;const b=new THREE.Mesh(new THREE.SphereGeometry(ok?.05:.036,12,8),new THREE.MeshStandardMaterial({color:ok?C.yellow:C.grey}));b.position.set(X(z),H*joint(xi,z,k)+.05,Z(xi)+.02);dots.add(b)}},
    live(p){const k=+p.k,xi=+p.xi,d=+p.d,M=Math.round(10**+p.M),n=need(xi,k,d);const u=est.useful;
      return{big:[[p1.toFixed(2),'p(xᵢ) with one hidden number: the area of the slice'],[u>=.01?Math.round(u*100)+'%':u>0?(u*100).toFixed(1)+'%':'none',`of draws fit the demo${d>1?` in all ${d} numbers`:''}`,u<.01],[est.ratio.toFixed(2)+'×','estimate, compared with the true value',Math.abs(est.ratio-1)>.3],[big(n),'draws needed to be within about 10%',n>1e4]],
        tex:d===1?String.raw`p(x_i)=\int p(x_i\mid z)\,p(z)\,dz\approx\frac{1}{${M}}\sum_{j=1}^{${M}}p(x_i\mid z_j)=${(est.ratio*p1).toFixed(2)}`:String.raw`p(x_i)=\int p(x_i\mid z)\,p(z)\,dz=${p1.toFixed(2)}^{${d}},\qquad\text{draws needed}\approx\frac{${rhoOf(xi,k).toFixed(1)}^{${d}}-1}{0.1^2}`}},
    plotLabel:'Running estimate divided by the true likelihood, against the number of draws',
    plot(svg,p){const M=Math.round(10**+p.M);chart(svg,{x:[1,M],y:[0,2],xl:'draws of z so far',yl:'estimate ÷ true value',series:[{pts:est.run.map(q=>[q[0],q[1]]),color:'var(--red)',label:'estimate'},{pts:[[1,1],[M,1]],color:'currentColor',label:'true value',dash:1}]})}}}
import {rho as rhoOf} from './l18-joint.sim.js';
joint3d.view={eye:[-2.2,4.75,6.1],look:[.1,.05,.4]};
