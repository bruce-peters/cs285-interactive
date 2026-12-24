// Clip 3, second demo: pseudo-counts from a real density model of gripper positions.
import {THREE,C} from '../stage.js';import {surface,ramp} from '../kit.js';import {NX,NZ,X0,Z0,D,cell,mid,fit,pseudo} from './l13-pseudo.sim.js';
const BASE=[[-1.25,-.35],[-1.15,-.45],[-1.05,-.35],[-1.15,-.25],[-1.25,-.55],[-.95,-.45],[-1.15,-.35],[.25,.55],[.35,.65],[.25,.75],[1.25,-.65]],far=[1.45,.65],near=[-1.05,-.25],same=[1.25,-.65];
export {BASE,far,near,same};
export default function pseudoDemo(st,ui){
  const tb=st.table(4.4,2.9,1.6);tb.position.y=-.075;let V=BASE.map(a=>cell(...a)),p={},r=null;
  const sf=surface(st,{x:[X0,X0+NX*D],z:[Z0,Z0+NZ*D],n:76}),dots=st.group(),pin=st.mesh(new THREE.ConeGeometry(.07,.2,20),C.yellow);pin.rotation.x=Math.PI;const stem=st.mesh(new THREE.CylinderGeometry(.014,.014,1,8),C.yellow),lb=st.label('',[0,0,0]);
  st.label('black: visited states',[-1.2,.05,1.32]);
  const sm=(P,x,z)=>{ // the model is one number per cell; draw it as is
    const[i,j]=cell(x,z);return P[j*NX+i]};
  let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const b=cv.getBoundingClientRect(),R=new THREE.Raycaster();R.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=R.intersectObject(tb)[0];if(h&&Math.abs(h.point.x)<1.9&&Math.abs(h.point.z)<1.2)ui.set({x:+h.point.x.toFixed(2),z:+h.point.z.toFixed(2)})});
  return{
    controls:[{id:'h',label:'Kernel width',min:0,max:.5,step:.05,value:0,fmt:v=>+v?Math.round(v*18.5*10)/10+' cm':'0, exact cells'},{id:'x',label:'New state, left to right',min:-1.85,max:1.85,step:.1,value:near[0],fmt:v=>(+v).toFixed(2)},{id:'z',label:'New state, back to front',min:-1.15,max:1.15,step:.1,value:near[1],fmt:v=>(+v).toFixed(2)},
      {id:'add',type:'button',go:1,label:'Visit this state',run(){V.push(cell(+p.x,+p.z));if(V.length>200)V=V.slice(-200);ui.set({x:p.x})}}],
    steps:[
      {text:'Each black dot is a gripper position the robot has visited. With kernel width 0 the model is an exact table: $p(s)=N(s)/n$. This new position (yellow) is right next to seven visits, but its own cell is empty. So its count is 0, as if it were completely new.',set:{h:0,x:near[0],z:near[1]},run(){V=BASE.map(a=>cell(...a))}},
      {text:'Check the two equations on a cell with one visit. Put the state in the model, see $p$ rise to $p\'$, and solve. You get back the true count, 1, and the true total, 11.',set:{h:0,x:same[0],z:same[1]},run(){V=BASE.map(a=>cell(...a))}},
      {text:'Now a density model that shares each visit with its neighbours. Back at the first position, the pseudo-count is well above 0, though this exact cell was never visited. The model has noticed that the place is familiar.',set:{h:.1,x:near[0],z:near[1]},run(){V=BASE.map(a=>cell(...a))}},
      {text:'Far from everything, $p$ is almost 0 and one visit makes it jump. The pseudo-count is about 0, so the bonus is large. Press <b>Visit this state</b> a few times and watch the bonus fall.',set:{h:.1,x:far[0],z:far[1]},run(){V=BASE.map(a=>cell(...a))}},
      {text:'Your turn. Widen the kernel at this spot between the groups until the model says it has seen it at least once. Is that right? The width decides which states count as "the same", and nobody tells you the true answer. Click the table to test other spots.',set:{h:.1,x:-.45,z:.15},run(){V=BASE.map(a=>cell(...a))}}],
    update(q){p=q;const s=cell(+q.x,+q.z),h=+q.h;r=pseudo(V,h,s);const P=fit(V,h),m=Math.max(...P),k=.95/m;sf.set((x,z)=>sm(P,x,z)*k,(x,z,y)=>ramp(y/.95,C.red));
      dots.wipe();const N=new Map();for(const c of V){const[x,z]=mid(c),id=c.join(),n=N.get(id)||0;N.set(id,n+1);const b=new THREE.Mesh(new THREE.SphereGeometry(.04,16,12),new THREE.MeshStandardMaterial({color:C.ink}));b.position.set(x,P[c[1]*NX+c[0]]*k+.05+n*.075,z);dots.add(b)}
      const[x,z]=mid(s),y=r.p*k+(N.get(s.join())||0)*.075;const Y=Math.max(y+.55,1.45);stem.scale.y=Y-y-.2;stem.position.set(x,(Y+y+.2)/2,z);pin.position.set(x,y+.15,z);lb.pos.set(x,Y+.16,z);lb.text(`pseudo-count ${r.N.toFixed(2)}`)},
    live(){const t=v=>v===0?'0':v.toFixed(4);
      return{big:[[r.N.toFixed(2),'pseudo-count N̂(s)'],[r.real,'real visits to this exact cell'],[(1/Math.sqrt(r.N+.01)).toFixed(2),'bonus 1/√(N̂ + 0.01)'],[r.n>9999?'> 9,999':r.n.toFixed(0),`model's total n̂ (real total: ${V.length})`]],
      tex:String.raw`\begin{aligned}\hat n&=\frac{1-p'}{p'-p}=\frac{1-${t(r.q)}}{${t(r.q)}-${t(r.p)}}=${r.n.toFixed(1)}\\[2pt]\hat N(s)&=\hat n\,p=${r.n.toFixed(1)}\times ${t(r.p)}=${r.N.toFixed(2)}\end{aligned}`,note:''}}}}
pseudoDemo.view={eye:[1.5,4.2,5],look:[0,.15,.05]};
