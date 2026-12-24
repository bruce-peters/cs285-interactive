// Lecture 15, clip 3: fit the value of a controller straight from logged moves (LSTD).
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';import * as S from './l15-lstd.sim.js';
const X0=-1.9,X1=1.9,W=(X1-X0)/S.NS,px=s=>X0+(s+.5)*W,H=1.35/33.4;
export default function lstd(st){
  st.mesh(new THREE.BoxGeometry(4.2,.06,2.1),0xf4f4f1,[0,-.035,.1]).castShadow=false;const B=bars(st,{n:S.NS,x:[X0,X1],z:-.45,width:.7,depth:.16,height:1.35,color:0xb9b9b3}),fit=st.group(),feats=st.group();
  const tray=st.mesh(new THREE.BoxGeometry(W*.9,.1,.3),C.yellow,[px(S.GOAL),.05,-.45]);st.label('tray',[px(S.GOAL)+.1,.1,-.75]);st.label('true cost still to pay',[-1.2,1.32,-.45]);const lf=st.label('LSTD fit',[.55,1,-.2]);st.label('logged moves, by stop',[-.2,0,1.15]);st.label('the K features',[-1.35,.02,.28]);
  const M=new THREE.Matrix4(),im=new THREE.InstancedMesh(new THREE.SphereGeometry(.016,8,6),new THREE.MeshStandardMaterial({color:C.ink}),3000);im.frustumCulled=false;st.scene.add(im);let r;
  return{
    controls:[{id:'K',label:'Features, K',min:1,max:20,step:1,value:2,fmt:v=>+v===20?'20 (a table)':v},{id:'n',label:'Logged moves, N',min:20,max:3000,step:20,value:3000},{id:'left',label:'Old controller goes the wrong way',min:0,max:.45,step:.05,value:.3,fmt:v=>Math.round(v*100)+'%'}],
    steps:[
      {text:'A gripper on a rail with 20 stops. Each move costs 1 until it is in the tray on the right. The old controller goes the wrong way 30% of the time. Grey bars: the true total cost from each stop under that controller.',set:{K:2,n:3000,left:.3}},
      {text:'The red line, $\\Phi w$, has only $K$ numbers to describe all 20 bars. With 2 features it is almost straight. It runs below the bars in the middle and misses how fast the cost falls near the tray. More data cannot fix that.',set:{K:2,n:3000,left:.3}},
      {text:'Give it 6 features. Now the line follows the bars. Nothing was trained step by step: one linear solve gave all 6 weights at once. The thin red bumps in front are the features.',set:{K:6,n:3000,left:.3}},
      {text:'The same 6 features with only 40 logged moves (black dots). The formula did not change, but the averages in it are now rough. The slides call this sampling error.',set:{K:6,n:40,left:.3}},
      {text:'Move <b>wrong way</b> and the bars and the fit change together. LSTD scores the controller that made the log. It says nothing yet about a better one.',set:{K:6,n:3000,left:.1}},
      {text:'Your turn. Get the average error under 1 with as few logged moves as you can. Do more features help or hurt when data is short?',set:{K:20,n:60,left:.3}}],
    update(p){const K=+p.K,D=S.logs(+p.n,+p.left,rng(11)),L=S.lstd(D,K),V=S.truth(Array(S.NS).fill(1-p.left)),F=Array.from({length:S.NS},(_,s)=>L.V(s));let e=0,m=0;for(let s=0;s<S.GOAL;s++){const d=Math.abs(F[s]-V[s]);e+=d/S.GOAL;m=Math.max(m,d)}r={e,m,L,V,F,K};
      B.set(Array.from(V,v=>Math.max(.003,-v*H/1.35)));fit.wipe();const y=v=>Math.max(-.02,Math.min(2.2,-v*H));st.line(F.map((v,s)=>[px(s),y(v)+.012,-.34]),{color:C.red,width:6,parent:fit});
      feats.wipe();if(K<S.NS)for(let i=0;i<K;i++)st.line(Array.from({length:39},(_,q)=>{const a=Math.min(18.999,q/2),l=Math.floor(a),f=a-l,h=v=>S.phi(Math.min(18,v),K)[i];return[px(a),.015+.32*(h(l)*(1-f)+h(l+1)*f),.12]}),{color:C.red,width:2,opacity:.7,parent:feats});else for(let i=0;i<S.GOAL;i++)st.line([[px(i),.015,.12],[px(i),.33,.12]],{color:C.red,width:2,opacity:.7,parent:feats});lf.pos.set(px(9),y(F[9])+.14,-.34);
      const u=rng(3);D.forEach((d,i)=>im.setMatrixAt(i,M.makeTranslation(px(d.s)+(u()-.5)*W*.7,.012,.45+u()*.5)));im.count=D.length;im.instanceMatrix.needsUpdate=true},
    live(p){const{L,K}=r,w0=L.w;return{big:[[r.e.toFixed(1),'average error of the fit',r.e>2],[(-r.F[0]).toFixed(1),'fitted cost from the far end'],[(-r.V[0]).toFixed(1),'true cost from the far end']],
      tex:String.raw`w=\big(\Phi^\top\Phi-0.97\,\Phi^\top\Phi'\big)^{-1}\Phi^\top\vec r\qquad w_1=${w0[0].toFixed(1)}${K>1?String.raw`,\ \dots,\ w_{${K}}=${w0[K-1].toFixed(1)}`:''}`}},
    plotLabel:'Cost still to pay, by stop',
    plot(svg){const t=Math.max(5,...Array.from(r.V,v=>-v))*1.15;chart(svg,{x:[1,20],y:[0,t],xl:'stop on the rail',yl:'cost to the tray',series:[{pts:Array.from(r.V,(v,s)=>[s+1,-v]),color:'currentColor',label:'true',dash:1},{pts:r.F.map((v,s)=>[s+1,Math.max(0,-v)]),color:'var(--red)',label:'LSTD fit'}]})}}}
lstd.view={eye:[0,2.7,4.4],look:[0,.42,.05]};
