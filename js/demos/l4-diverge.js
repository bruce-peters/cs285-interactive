// Lecture 4, clip 5: fitting values is not gradient descent. Two states, one weight, all rewards 0.
import {THREE,C,chart} from '../stage.js';import {arrow} from '../kit.js';import * as F from './l4-fit.sim.js';
const XS=[-1,1],H=v=>.33*v;
export default function diverge(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(4.4,.06,2),C.table,[0,-.03,.1]);fl.castShadow=false;
  const bar=(x,c,d,z=0)=>st.mesh(new THREE.BoxGeometry(.42,1,.42),c,[x,0,z],d),V=XS.map(x=>bar(x-.26,C.red)),Y=XS.map(x=>bar(x+.26,C.yellow)),L=XS.map(x=>[st.label('',[x-.26,1,0]),st.label('',[x+.26,1,0])]);
  ['state 1','state 2 (loops)'].forEach((t,i)=>st.label(t,[XS[i],.02,.55]));arrow(st,[-.4,.05,.85],[.4,.05,.85],{r:.025});st.label('reward 0',[0,.05,1.05]);let w=1,W=[1],n=0,phase=1,h=[[0,0],[0,0]];
  const kv=p=>[1,+p.k];const put=(m,v)=>{const a=Math.min(4.2,Math.abs(H(v)));m.scale.y=Math.max(.004,a);m.position.y=a/2+.005};
  const half=()=>{const k=+ui.p.k,g=+ui.p.g;if(phase===0){w=F.fit(F.targets(w,k,g),k);W.push(w);n++;phase=1}else phase=0};let todo=0,tt=0,tg=null;
  const target=p=>phase===0?F.targets(w,+p.k,+p.g):null;
  return{
    controls:[{id:'g',label:'Discount, γ',min:.5,max:1,step:.01,value:.95,fmt:v=>(+v).toFixed(2)},{id:'k',label:'Feature of state 2, k',min:0,max:3,step:.1,value:2,fmt:v=>(+v).toFixed(1)},{id:'go',type:'button',label:'One round: target, then fit',go:1,run:()=>{todo=2;tt=1}},{id:'re',type:'button',label:'Reset w to 1',run:()=>{w=1;W=[1];n=0;phase=1;todo=0;ui.set({})}}],
    steps:[
      {text:'A tiny made-up task (not on the slides). Two states, and every reward is 0, so every value should be 0. We store one number w: V(state 1) = w and V(state 2) = k·w (red). Press <b>One round</b> a few times and watch w.',set:{g:.95,k:2},run:()=>{w=1;W=[1];n=0;phase=1;todo=0}},
      {text:'Each round makes targets (yellow) from its own guess: γ times the value of the next state. Then it fits w to them. The fit is perfect least squares each time, and w still grows. Here are 8 rounds.',set:{g:.95,k:2},run:()=>{w=1;W=[1];n=0;phase=1;todo=16}},
      {text:'Lower γ to 0.7. The same rounds now shrink w to 0. The method is the same and only a number changed. Nothing in the fit itself warns you.',set:{g:.7,k:2},run:()=>{w=1;W=[1];n=0;phase=1;todo=16}},
      {text:'Your turn. With γ = 0.95, find the smallest k for which w blows up. The factor in the equation decides: above 1 it grows, below 1 it shrinks. Gradient descent on one fixed loss, with small steps, never does this.',set:{g:.95,k:1},run:()=>{w=1;W=[1];n=0;phase=1;todo=0}}],
    update(p){},
    frame(dt,t,p){tt+=dt;if(todo>0&&tt>(todo>2?.28:.9)){tt=0;todo--;if(Math.abs(w)<1e4)half();ui.refresh()}const k=kv(p),y=phase===0?target(p):null;for(let i=0;i<2;i++){const v=k[i]*w;put(V[i],v);const b=y?y[i]:F.targets(w,+p.k,+p.g)[i];put(Y[i],b);Y[i].visible=!!y;L[i][0].text('V = '+v.toFixed(2));L[i][0].pos.y=Math.min(4.2,H(Math.abs(v)))+.14;L[i][1].on=!!y;L[i][1].text('target '+b.toFixed(2));L[i][1].pos.y=Math.min(4.2,H(Math.abs(b)))+.14}},
    live(p){const f=F.factor(+p.k,+p.g);return{big:[[w.toFixed(2),'w now. The right answer is 0',Math.abs(w)>1],[n,'rounds'],['×'+f.toFixed(2),'change of w in each round',f>1]],
      tex:String.raw`w'=\frac{\gamma\,(k+k^2)}{1+k^2}\,w=\frac{${(+p.g).toFixed(2)}\,(${+p.k}+${+(p.k*p.k).toFixed(2)})}{1+${+(p.k*p.k).toFixed(2)}}\,w=${f.toFixed(2)}\,w`}},
    plotLabel:'The weight w after each round',plot(svg,p){const N=Math.max(8,n),m=Math.max(1.5,...W);chart(svg,{x:[0,N],y:[0,Math.min(50,m)],xl:'round',yl:'w',series:[{pts:W.map((v,i)=>[i,Math.min(50,v)]),color:'var(--red)',label:'w',dots:1},{pts:[[0,0],[N,0]],color:'currentColor',dash:1,label:'right answer'}]})}}}
diverge.view={eye:[.5,2.9,5],look:[0,.8,0]};
