// 2026 recording: two ways to get the actor's gradient from Q. Score the action, or ask Q for its slope.
import {THREE,C,rng,chart} from '../stage.js';import {cloud,wide} from './l6-pick.js';
import {Q,dQ,score,reparam,spreads} from './l6-reparam.sim.js';
const X=a=>a*.62-.3,Y=q=>.62+q*.33,N0=12;
export default function rep(st,ui){
  wide(st);
  const hill=st.group(),bell=st.group(),marks=st.group(),D=cloud(st,64,{r:.034,color:C.yellow}),u=rng(5),E=Array.from({length:64},()=>u.normal());let S={},seed=1;
  st.mesh(new THREE.BoxGeometry(4.5,.02,.5),0xe6e6e2,[0,-.012,0]);const lq=st.label('Q(s, a)',[X(1.2),Y(3)+.3,0]),lm=st.label('policy',[0,.5,0]);for(const a of[-2,0,2])st.label('a = '+String(a).replace('-','−'),[X(a),-.16,.2]);
  return{
    controls:[{id:'m',type:'choice',label:'Estimator',value:'sf',options:[['sf','Score the actions'],['rp','Use the slope of Q']]},{id:'mu',label:'Mean μ',min:-2,max:3,step:.1,value:0,fmt:v=>(+v).toFixed(1)},{id:'s',label:'Noise σ',min:.1,max:1.2,step:.1,value:.4,fmt:v=>(+v).toFixed(1)},{id:'r',label:'Ripples in Q',min:0,max:1,step:.1,value:0,fmt:v=>+v?(+v).toFixed(1):'none'}],
    steps:[
      {text:'The policy (red) picks an action near 0. The yellow curve is what a trained $Q$ network says about each action. We want the direction to move $\\mu$. First way: draw 12 actions and score them. The bars show how much better than average each one is.',set:{m:'sf',mu:0,s:.4,r:0}},
      {text:'Second way, called reparameterization. Write the action as $a=\\mu+\\sigma\\epsilon$, so $\\mu$ moves the action directly, and ask $Q$ for its slope at that action (short black lines). Every action now says which way is up.',set:{m:'rp',mu:0,s:.4,r:0}},
      {text:'Both are right on average. The curves below show 12-action estimates over and over: the slope version is much tighter. To match it with scores you would need about 24 times as many actions here.',set:{m:'rp',mu:0,s:.4,r:0}},
      {text:'Less noise in the policy makes scores worse. The actions are now so close together that their scores hardly differ, while the slope is as clear as before.',set:{m:'sf',mu:0,s:.1,r:0}},
      {text:'The slope is only as good as the network. With fine ripples in $Q$ the hill still looks the same, but the slope points anywhere, and here scoring wins. A network fitted to values can be wrong in its slope.',set:{m:'rp',mu:0,s:.8,r:1}},
      {text:'Your turn. Put $\\mu$ at 0 with ripples at 0.5. For which $\\sigma$ do the two methods do about equally well?',set:{m:'rp',mu:0,s:.3,r:.5}}],
    update(p){const m=+p.mu,s=+p.s,r=+p.r;S=spreads(m,s,r);hill.wipe();bell.wipe();marks.wipe();st.line(Array.from({length:401},(_,i)=>{const a=-3+i*.0175;return[X(a),Y(Q(a,r)),0]}),{width:4,color:C.yellow,parent:hill});
      const sh=new THREE.Shape(),pk=Math.min(.42,.2/s);for(let k=-40;k<=40;k++){const e=k/40*3.2,x=X(m+s*e),y=pk*Math.exp(-e*e/2);k===-40?sh.moveTo(x,0):sh.lineTo(x,y)}const b=new THREE.Mesh(new THREE.ShapeGeometry(sh),new THREE.MeshStandardMaterial({color:C.red,side:THREE.DoubleSide,roughness:.7}));b.position.z=.05;bell.add(b);lm.pos.set(X(m),pk+.12,.05);
      const P=[];for(let i=0;i<N0;i++){const a=m+s*E[i],q=Q(a,r),y=Y(q);P.push([X(a),y,.05]);if(p.m==='sf'){const h=Y(S.V),up=q>=S.V;st.line([[X(a),h,.05],[X(a),y,.05]],{width:5,color:up?C.ink:C.red,parent:marks})}else{const g=dQ(a,r),dx=.13/Math.hypot(1,g*.33/.62);st.line([[X(a)-dx,y-dx*g*.33/.62,.07],[X(a)+dx,y+dx*g*.33/.62,.07]],{width:5,color:C.ink,parent:marks})}}
      if(p.m==='sf')st.line([[X(m)-.75,Y(S.V),.04],[X(m)+.75,Y(S.V),.04]],{width:2,color:C.ink,opacity:.6,parent:marks});D.put(P)},
    live(p){const m=+p.mu,s=+p.s,r=+p.r,f=v=>v.toFixed(2),n=Math.sqrt(N0),e=E[0],a=m+s*e,k=(S.sf/S.rp)**2,est=p.m==='sf'?score(e,m,s,r,S.V):reparam(e,m,s,r);return{big:[[f(S.g),'true slope for μ'],[f(S.sf/n),'spread, scoring 12 actions',S.sf>S.rp],[f(S.rp/n),'spread, slope at 12 actions',S.rp>S.sf],[k>=1?(k>999?'over 999':k.toFixed(k<10?1:0))+' ×':(1/k).toFixed(1/k<10?1:0)+' ×',k>=1?'more actions needed by scoring':'more actions needed by the slope']],
      tex:p.m==='sf'?String.raw`\tfrac{a-\mu}{\sigma^2}\,(Q(a)-V)=\tfrac{${f(a)}-${f(m)}}{${f(s*s)}}\,(${f(Q(a,r))}-${f(S.V)})=${f(est)}\qquad\text{one action}`:String.raw`a=\mu+\sigma\epsilon=${f(m)}+${f(s)}\cdot ${e<0?'('+f(e)+')':f(e)}=${f(a)}\qquad \tfrac{\partial Q}{\partial a}(${f(a)})=${f(est)}`}},
    plotLabel:'How 12-action gradient estimates are spread, for both methods',
    plot(svg){const n=Math.sqrt(N0),W=Math.max(1.2,2.6*Math.max(S.sf,S.rp)/n),bell=(sd,c,label)=>({color:c,label,pts:Array.from({length:81},(_,i)=>{const x=S.g-W+2*W*i/80;return[x,Math.exp(-((x-S.g)**2)/(2*sd*sd))/sd*.4]})}),a=bell(Math.max(S.rp/n,.02),'var(--red)','slope of Q'),b=bell(Math.max(S.sf/n,.02),'currentColor','scoring');
      chart(svg,{x:[S.g-W,S.g+W],y:[0,1.05*Math.max(...a.pts.map(p=>p[1]),...b.pts.map(p=>p[1]))],xl:'gradient estimate',yl:'how often (drawn as bell curves with the exact spread)',mark:S.g,series:[a,b]})}}}
rep.view={eye:[0,1.35,4.3],look:[0,.78,0]};
