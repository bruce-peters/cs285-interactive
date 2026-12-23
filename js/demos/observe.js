// Clip 1: state vs observation. The inset really is a render from the robot's camera.
import {THREE,C,Arm} from '../stage.js';
export default function observe(st,ui){
  st.table();const arm=new Arm(st);
  const cube=st.mesh(new THREE.BoxGeometry(.26,.26,.26),C.red,[0,.13,.35]);
  const box=st.mesh(new THREE.BoxGeometry(1.1,.75,.1),0xb48a5a,[1.16,.375,.95]);
  const eye=new THREE.Vector3(.35,.85,2.6),cam=new THREE.PerspectiveCamera(52,1.5,.1,20);cam.position.copy(eye);cam.lookAt(0,.05,.1);
  const body=st.camera(eye.toArray(),[0,.05,.1]);
  const ls=st.label('state: true position',[0,.5,.35]),la=st.label('action: arm target',[0,1.25,.35]);st.label('robot camera',[eye.x,1.12,eye.z]);
  const ins=document.createElement('div');ins.className='inset';ins.dataset.t='observation';st.el.append(ins);
  const iw=()=>Math.round(Math.min(210,st.w*.34)),ih=()=>Math.round(iw()/1.5);
  st.after=r=>{const w=iw(),h=ih();ins.style.width=w+4+'px';ins.style.height=h+4+'px';st.keep=[[st.w-w-14,8,w+6,h+8]];body.visible=false;
    r.setScissorTest(true);r.setScissor(st.w-w-12,st.h-h-12,w,h);r.setViewport(st.w-w-12,st.h-h-12,w,h);r.render(st.scene,cam);r.setScissorTest(false);body.visible=true};
  const ray=new THREE.Raycaster();let seen=true,target=0,last=null,cur=0,h=.5,grip=.04,slide=null;
  const visible=()=>{if(!box.visible)return true;let n=0;for(const dx of[-.1,0,.1]){const d=new THREE.Vector3(cube.position.x+dx,.2,.35).sub(eye),L=d.length();ray.set(eye,d.normalize());ray.far=L;box.updateMatrixWorld();if(!ray.intersectObject(box).length)n++}return n>1};
  return{
    controls:[{id:'x',label:'True cube position (the state)',min:-1.5,max:1.5,step:.05,value:-.8,fmt:v=>(+v).toFixed(2)},
      {id:'block',type:'toggle',label:'Put a box in front of the camera',value:false},{id:'mem',type:'toggle',label:'Let the policy remember past observations',value:false}],
    steps:[
      {text:'The cube\'s real position is the state $s_t$. The small picture, top right, is all the robot gets: the observation $o_t$. Drag the slider and watch the policy $\\pi_\\theta(a_t|o_t)$ follow.',set:{x:-.8,block:false,mem:false}},
      {text:'Now a box blocks the view. The cube is still there, so the state is fine, but the observation no longer contains it. The arm falls back to its average guess, x = 0.',set:{x:.9,block:true,mem:false}},
      {text:'The cube moved a little behind the box. The state changes, the picture does not, so the action cannot change either. Same $o_t$ in, same $a_t$ out.',set:{x:1.2,block:true,mem:false}},
      {text:'Now with memory. Watch the cube slide behind the box. The policy uses $o_1,\\dots,o_t$ and reaches for the last place it saw the cube. That is still a guess, but a much better one. Clip 3 comes back to this.',set:{x:.1,block:true,mem:true},run:()=>{last=null;slide=.1}}],
    update(p,ch){if(slide!=null&&ch&&!ch.auto&&'x'in ch&&ch.x!==.1)slide=null;cube.position.x=+p.x;box.visible=p.block;box.updateMatrixWorld();seen=visible();if(seen)last=+p.x;target=seen?+p.x:p.mem&&last!=null?last:0;ls.pos.x=+p.x},
    // go down once above the guess: around the cube, onto the table, or onto the cube's top if the guess is slightly off
    frame(dt){if(slide!=null){slide=Math.min(.9,slide+dt*.35);const v=+slide.toFixed(2);if(slide>=.9)slide=null;ui.set({x:v,auto:1})}cur+=Math.sign(target-cur)*Math.min(Math.abs(target-cur),dt*1.6);const off=Math.abs(cur-cube.position.x),there=Math.abs(target-cur)<.02,low=there?(off<.04||off>.5?.1:.28):.5;h+=Math.sign(low-h)*Math.min(Math.abs(low-h),dt*1.2);const on=off<.04&&h<.12;grip+=((on?.0245:.04)-grip)*Math.min(1,dt*6);
      arm.tip(cur,h,.35,{grip});la.pos.x=cur},
    live:p=>({big:[[(+p.x).toFixed(2),'state (cube x)'],[seen?'cube visible':'cube hidden','observation'],[target.toFixed(2),'action (reach to x)'],[Math.abs(target-p.x).toFixed(2),'reach error',Math.abs(target-p.x)>.1],...(p.mem&&!seen?[[Math.abs(p.x).toFixed(2),'error without memory']]:[])],
      tex:seen?String.raw`o_t\ \text{contains the cube}\;\Rightarrow\;a_t=${(+p.x).toFixed(2)}`:p.mem?String.raw`\pi_\theta(a_t\mid o_1,\dots,o_t)\;\Rightarrow\;a_t=${target.toFixed(2)}\ \text{(last seen)}`:String.raw`\pi_\theta(a_t\mid o_t)\ \text{gives}\ a_t=0.00\ \text{for every hidden position}`})}}
observe.view={eye:[5.2,3.3,6.6],look:[.15,.85,-.5]};
