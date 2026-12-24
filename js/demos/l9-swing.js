// Clip 1: how much better is the new policy? Count its advantages in the states of the new policy (exact) or of the old one (the shortcut).
import {THREE,C,chart} from '../stage.js';
import {S,same,J,compare} from './l9-swing.sim.js';
const X=i=>(i-2.5)*.78,m=(v,d=2)=>v.toFixed(d).replace('-','−'),sg=(v,d=2)=>Math.abs(v)<.5*10**-d?(0).toFixed(d):(v<0?'−':'+')+Math.abs(v).toFixed(d),VIS=.045,ADV=.8,YV=1.02,YA=.42,GRID=Array.from({length:41},(_,i)=>i/40);
export default function swing(st,ui){
  st.mesh(new THREE.BoxGeometry(5.5,3.1,.04),0xeeeeea,[-.12,1.08,-.16]).castShadow=false;
  const box=(c,w)=>st.mesh(new THREE.BoxGeometry(w,1,.12),c,[0,0,0],{transparent:true}),put=(b,x,y0,h)=>{const a=Math.max(.006,Math.abs(h));b.scale.y=a;b.position.set(x,y0+Math.sign(h||1)*a/2,.02)};
  const pend=[],old=[],now=[],adv=[];
  for(let i=0;i<S;i++){const g=st.group();g.position.set(X(i),2.5,0);const rod=new THREE.Mesh(new THREE.CylinderGeometry(.008,.008,.42,8),new THREE.MeshStandardMaterial({color:C.ink})),w=new THREE.Mesh(new THREE.BoxGeometry(.13,.13,.13),new THREE.MeshStandardMaterial({color:0x4f6472,roughness:.5}));rod.position.y=-.21;w.position.y=-.46;g.add(rod,w);pend.push(g);st.mesh(new THREE.BoxGeometry(.3,.03,.06),C.grey,[X(i),2.51,0]);
    old.push(box(C.ink,.2));now.push(box(C.red,.2));adv.push(box(C.yellow,.42));st.label(i?`swing ${i}`:'still',[X(i),1.9,0])}
  st.line([[-2.25,YV,.03],[2.25,YV,.03]],{width:2});st.line([[-2.25,YA,.03],[2.25,YA,.03]],{width:2});
  st.label('visits',[-2.55,YV+.12,0]);st.label('advantage',[-2.5,YA,0]);const tags=adv.map((_,i)=>st.label('',[X(i),0,.1]));let R,cur,t=0;
  return{
    controls:[{id:'c',type:'choice',label:'Count the states of',value:'new',options:[['new','The new policy (exact)'],['old','The old policy (shortcut)']]},{id:'p',label:'Old policy: chance of a fast move',min:0,max:.9,step:.05,value:.1,fmt:v=>(+v).toFixed(2)},{id:'q',label:'New policy: chance of a fast move',min:0,max:1,step:.05,value:.2,fmt:v=>(+v).toFixed(2)}],
    steps:[
      {text:'An arm carries a load on a cable. The state is how hard it swings, 0 to 5. A fast move pays 1 but can add swing. A slow move pays 0.5 and lets the swing die down. Swing costs $0.05s^2$ per step. The policy is one number: the chance $p$ of a fast move, the same at every level. Now it is 0.1.',set:{c:'old',p:.1,q:.1}},
      {text:'Someone suggests $p\'=0.2$. The yellow bars ask the <b>old</b> value function about it: at each level, what is one choice by the new policy worth, compared with the old one? When the load is still, more fast moves look good. When it swings, they look bad.',set:{c:'old',p:.1,q:.2}},
      {text:'Red bars: how often the <b>new</b> policy is at each level (discounted). Multiply each yellow bar by its red bar and add up. You get 0.54. That is exactly $J(\\text{new})-J(\\text{old})$, although the yellow bars only know the old policy.',set:{c:'new',p:.1,q:.2}},
      {text:'To count red bars you must run the new policy first. The shortcut uses the black bars, which you already have. It says 0.72. Too high, because it misses the extra swinging that the new policy causes. But the direction is right.',set:{c:'old',p:.1,q:.2}},
      {text:'A big change breaks it. At $p\'=0.5$ the new policy mostly works with a swinging load. The old policy almost never saw that. The shortcut promises +2.88, and the truth is −2.81.',set:{c:'old',p:.1,q:.5}},
      {text:'Your turn. Keep the old policy at 0.10. Find the new policy with the best <b>true</b> change. Which one would the shortcut have picked?',set:{c:'old',p:.1,q:.35}}],
    update(p){const P=same(+p.p);R=compare(P,same(+p.q));cur=GRID.map(q=>{const r=q*R.A.map((a,s)=>R.old[s]*(a[1]-a[0])).reduce((x,y)=>x+y,0)+R.A.reduce((x,a,s)=>x+R.old[s]*a[0],0);return[q,J(same(q))-J(P),r]});
      const n=p.c==='new';for(let i=0;i<S;i++){put(old[i],X(i)-.11,YV,R.old[i]*VIS);put(now[i],X(i)+.11,YV,R.now[i]*VIS);old[i].material.opacity=n?.22:1;now[i].material.opacity=n?1:.22;const h=Math.max(-.66,Math.min(.42,R.g[i]*ADV));put(adv[i],X(i),YA,h);tags[i].text(sg(R.g[i]));tags[i].pos.set(X(i),YA+h+(h<0?-.1:.1),.1)}},
    frame(dt){t+=dt;pend.forEach((g,i)=>g.rotation.z=Math.sin(t*4.2+i)*i*.13)},
    live(p){const n=p.c==='new',v=n?R.exact:R.shortcut,q=+p.q,best=cur.reduce((a,b)=>b[1]>a[1]?b:a),short=cur.reduce((a,b)=>b[2]>a[2]?b:a);
      return{big:[[sg(v),n?'sum with the new policy\'s visits':'sum with the old policy\'s visits',!n&&v*R.true<-1e-9],[sg(R.true),'true change in J',R.true<-1e-9],[sg(v-R.true),'error of the sum',Math.abs(v-R.true)>.005],[m(J(same(q))),'J of the new policy']],
        tex:String.raw`\begin{aligned}\text{sum}&=\sum_s d_{\text{${n?'new':'old'}}}(s)\,\bar A(s)\\&=${(n?R.now:R.old).map((d,i)=>[d,R.g[i]]).slice(0,3).map(([d,g])=>`${d.toFixed(2)}\\cdot(${g.toFixed(2)})`).join('+')}+\dots=${v.toFixed(2)}\end{aligned}`,
        note:+p.p===.1&&Math.abs(q-best[0])<.026&&Math.abs(q-.2)>.01?`Solved: the truth is best near ${best[0].toFixed(2)}. The shortcut alone would have picked ${short[0].toFixed(2)}, the largest value it can.`:''}},
    plotLabel:'Change in J against the new policy: the truth and the shortcut',
    plot(svg,p){const ys=cur.flatMap(r=>[r[1],r[2]]),a=Math.floor(Math.min(...ys)),b=Math.ceil(Math.max(...ys));chart(svg,{x:[0,1],y:[a,b],xl:'new chance of a fast move',yl:'change in J',mark:+p.q,series:[{pts:[[0,0],[1,0]],color:'light-dark(#999,#777)',label:'no change',dash:1},{pts:cur.map(r=>[r[0],r[1]]),color:'var(--red)',label:'truth'},{pts:cur.map(r=>[r[0],r[2]]),color:'currentColor',label:'shortcut'}]})}}}
swing.view={eye:[-.1,1.25,5.05],look:[-.12,1.1,0]};
