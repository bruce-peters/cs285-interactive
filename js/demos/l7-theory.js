// Clip 4: every value function of a two-state problem is a point on a plane. Back up, project, and watch the distance to the right answer.
import {wide} from './l6-pick.js';import {THREE,C,chart} from '../stage.js';import {arrow,ball} from '../kit.js';
import {B,project,maxnorm,l2,factor,roll} from './l7-theory.sim.js';
const U=.52,P=([a,b],z=0)=>[a*U,b*U,z],f=v=>(v<0?'-':'')+Math.abs(v).toFixed(2);
export default function theory(st,ui){
  wide(st);
  st.mesh(new THREE.BoxGeometry(5.2,3.1,.02),0xeeeeea,[1.35,1.05,-.03]).castShadow=false;const g=st.group(),grid=st.group();
  for(let i=-1;i<=7;i++)st.line([[i*U,-.5,-.01],[i*U,2.6,-.01]],{width:i?1:2.5,color:i?0xc4c4be:C.ink,parent:grid});for(let i=0;i<=5;i++)st.line([[-1.2,i*U,-.01],[3.9,i*U,-.01]],{width:i?1:2.5,color:i?0xc4c4be:C.ink,parent:grid});
  ball(st,P([0,0],.03),{color:C.yellow,r:.075});st.label('V*',[-.22,-.2,.03]);st.label('V(state 1)',[3.55,-.2,.03]);st.label('V(state 2)',[-.55,2.45,.03]);const lo=st.label('Ω: V = (w, k·w)',[2,2,.03]),lv=st.label('now',[0,0,.05]);
  let R=[],cur=[1,2];
  return{
    controls:[{id:'m',type:'choice',label:'What one round does',value:'tab',options:[['tab','Backup only (table)'],['fit','Backup, then fit (network)']]},{id:'n',label:'Rounds',min:0,max:12,step:1,value:0},{id:'half',type:'toggle',label:'Show the next round',value:false},{id:'g',label:'Discount γ',min:.5,max:.99,step:.01,value:.9,fmt:v=>(+v).toFixed(2)},{id:'k',label:'Feature k of state 2',min:0,max:3,step:.1,value:2,fmt:v=>(+v).toFixed(1)}],
    steps:[
      {text:'Two states. From both, the robot goes to state 2 and stays there, and nothing ever pays. So the right values are $V^*=(0,0)$, the yellow point. Any guess for the two values is a point on this plane. We start at $(1,2)$.',set:{m:'tab',n:0,half:false,g:.9,k:2}},
      {text:'One backup: both states lead to state 2, so both get $\\gamma V(s_2)=0.9\\cdot2$. The yellow square shows the largest error, called the max norm. A backup always shrinks it by at least a factor $\\gamma$.',set:{m:'tab',n:0,half:true,g:.9,k:2}},
      {text:'So with a table, value iteration always converges. After 12 rounds the largest error has gone from 2 to $2\\cdot0.9^{12}=0.56$, and it keeps shrinking.',set:{m:'tab',n:12,half:false,g:.9,k:2}},
      {text:'A network with one weight can only say $V=(w,2w)$, the red line. The fit goes from the backup (black arrow) to the closest point on the line (red arrow). In straight-line distance this is always safe.',set:{m:'fit',n:0,half:true,g:.9,k:2}},
      {text:'Each half is safe in its own norm, the two together are not. The backup shrinks the square, the fit pushes it back out, and $w$ grows by a factor 1.08 per round. After 12 rounds the error is 5, although $w=0$ is exactly right.',set:{m:'fit',n:12,half:false,g:.9,k:2}},
      {text:'Your turn. Keep the feature at 2 and find the $\\gamma$ where it stops blowing up. Then put $\\gamma$ back to 0.95 and find features for state 2 that are safe.',set:{m:'fit',n:8,half:true,g:.95,k:2}}],
    update(p){const G=+p.g,k=+p.k,fit=p.m==='fit',n=+p.n,V0=fit?project([1,k],k):[1,2],full=roll(fit?[1,k]:[1,2],G,k,p.m,n+1),per=fit?2:1;cur=full[n*per].V;R=[];for(let i=0;i<=n;i++)R.push([i,maxnorm(full[i*per].V)]);g.wipe();
      lo.on=fit;if(fit){const e=Math.min(6.9,k?4.75/k:6.9);st.line([P([-.9/Math.max(1,k),-.9*k/Math.max(1,k)],0),P([e,e*k],0)],{width:4,color:C.red,opacity:.55,parent:g});{const y=k>.9?4:k*4.6;lo.pos.set(...P(k>.9?[4/k-1.35,4.05]:[4.6,y+.45],.03))}}
      const trail=full.slice(0,n*per+1),dot=(v,c,r)=>{if(v[0]>6.8||v[1]>4.9)return;const m=new THREE.Mesh(new THREE.SphereGeometry(r,18,12),new THREE.MeshStandardMaterial({color:c,roughness:.6}));m.position.set(...P(v,.03));g.add(m)};
      trail.forEach((q,i)=>{if(i<trail.length-1)dot(q.V,q.by==='B'||!fit?C.ink:C.red,.035)});if(trail.length>1){const v=trail.map(q=>q.V).filter(v=>v[0]<6.8&&v[1]<4.9);if(v.length>1)st.line(v.map(q=>P(q,.02)),{width:1.8,color:C.ink,opacity:.4,parent:g})}
      dot(cur,fit?C.red:C.ink,.07);lv.on=cur[0]<6.8&&cur[1]<4.9;lv.pos.set(cur[0]*U-.06,cur[1]*U+.2,.05);
      const m=maxnorm(cur),sq=(r,o)=>st.line([[-r,-r],[r,-r],[r,r],[-r,r],[-r,-r]].map(q=>P([Math.max(-2.2,Math.min(7.4,q[0])),Math.max(-.92,Math.min(4.95,q[1]))],.01)),{width:3,color:0xc9a600,opacity:o,parent:g});sq(m,p.half?.45:1);
      if(p.half){const b=full[n*per+1].V;sq(maxnorm(b),1);const ar=(a,c,col)=>{if(Math.max(a[0],c[0])>7||Math.max(a[1],c[1])>5)return;arrow(st,P(a,.05),P(c,.05),{color:col,r:.012,parent:g})};ar(cur,b,C.ink);if(fit)ar(b,full[n*per+2].V,C.red)}},
    live(p){const G=+p.g,k=+p.k,b=B(cur,G),fit=p.m==='fit',w=project(b,k),q=factor(G,k),m=maxnorm(cur);return{big:[[`(${f(cur[0])}, ${f(cur[1])})`,'values now, for state 1 and state 2'],[m.toFixed(2),'largest error (max norm)',m>Math.max(1,fit?k:2)+.01],fit?[q.toFixed(2)+' ×','change of w per round',q>1]:[G.toFixed(2)+' ×','of the error is left after a round, at most'],[fit?q>1?'blows up':q===1?'stays':'shrinks to 0':'shrinks to 0','if you keep going',fit&&q>1]],
      tex:fit?String.raw`\mathcal BV=\gamma V(s_2)\,(1,1)=(${f(b[0])},${f(b[1])})\qquad w'=\frac{${f(b[0])}+${k.toFixed(1)}\cdot${f(b[1])}}{1+${k.toFixed(1)}^2}=${f(w[0])}\qquad\frac{w'}{w}=\gamma\,\frac{k+k^2}{1+k^2}=${q.toFixed(2)}`:String.raw`\mathcal BV=\begin{bmatrix}0+\gamma V(s_2)\\0+\gamma V(s_2)\end{bmatrix}=(${f(b[0])},${f(b[1])})\qquad\|\mathcal BV-V^*\|_\infty=${maxnorm(b).toFixed(2)}\le ${G.toFixed(2)}\cdot${m.toFixed(2)}`,
      note:fit&&q<=1&&k===2?'Solved: below γ = 5/6 the shrinking of the backup is stronger than the push of the fit.':''}},
    plotLabel:'Largest error against rounds',
    plot(svg){const y=Math.max(2,...R.map(r=>r[1]))*1.05;chart(svg,{x:[0,12],y:[0,y],xl:'rounds',yl:'largest error',series:[{pts:R,color:'var(--red)',label:'this run',dots:1}]})}}}
theory.view={eye:[1.35,1.15,4.75],look:[1.35,1.05,0]};
