// Draws the grid world of Lecture 4: tiles (height and yellow = value), red arrows (policy), thin dark links (learned model).
import {THREE,C} from '../stage.js';import {tiles,ramp} from '../kit.js';import {NX,NZ,NS,DIRS} from './l4-grid.sim.js';
export const LOW=-1.35,hOf=v=>.05+.55*Math.max(0,Math.min(1,(v-LOW)/(1-LOW)));
export function gridView(st,{size=.62,click}={}){
  const T=tiles(st,{nx:NX,nz:NZ,size,gap:.04}),mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.6}),fl=st.mesh(new THREE.BoxGeometry(NX*size+.16,.05,NZ*size+.16),0x5d6263,[0,-.03,0]);fl.castShadow=false;
  const sh=new THREE.Shape();sh.moveTo(-.035,0);sh.lineTo(-.035,.13);sh.lineTo(-.085,.13);sh.lineTo(0,.24);sh.lineTo(.085,.13);sh.lineTo(.035,.13);sh.lineTo(.035,0);sh.closePath();const geo=new THREE.ShapeGeometry(sh);geo.rotateX(-Math.PI/2);
  const arr=Array.from({length:NS*4},(_,k)=>{const m=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({color:C.red,side:THREE.DoubleSide}));m.rotation.y=[0,-Math.PI/2,Math.PI,Math.PI/2][k%4];st.scene.add(m);return m});
  const sel=st.group(),links=st.group(),goal=st.mesh(new THREE.TorusGeometry(.17,.035,12,36),C.yellow,[0,0,0]);goal.rotation.x=-Math.PI/2;const lg=st.label('goal +1',[0,0,0]),lp=[0,1,2].map(()=>st.label('pit −1',[0,0,0]));
  if(click){let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const b=cv.getBoundingClientRect(),r=new THREE.Raycaster();r.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=r.intersectObjects(T.all.map(t=>t.m))[0];if(h)click(T.all.findIndex(t=>t.m===h.object))})}
  return{T,xyz:s=>[T.all[s].x,T.all[s].h,T.all[s].z],
    // V: value per cell or null (flat). pi(s): 4 chances or null. link(s): list of [cell, strength 0..1]
    set({M,V,pi,link,chosen,text}){let k=0;lg.on=false;goal.visible=false;links.wipe();sel.wipe();
      M.forEach((c,s)=>{const t=T.all[s],v=c==='G'?1:c==='P'?-1:V?V[s]:0,h=c==='#'?.62:c==='P'?.03:c==='G'?hOf(1):V?hOf(v):.12;
        t.set({color:c==='#'?ramp(1,0x6f7577,0x6f7577):c==='P'?ramp(1,0x2a2c2d,0x2a2c2d):c==='G'?ramp(1):V?ramp(((v-LOW)/(1-LOW))**2.4,C.yellow,0xf4f3ea):ramp(0,C.yellow,0xeceeea),h,text:''});
        if(c==='G'){goal.visible=true;goal.position.set(t.x,t.h+.03,t.z);lg.on=true;lg.pos.set(t.x+.05,t.h+.02,t.z-.44)}if(c==='P'&&k<3){lp[k].on=true;lp[k++].pos.set(t.x,.05,t.z)}
        const p=pi&&c==='.'?pi(s):null;for(let a=0;a<4;a++){const m=arr[s*4+a],w=p?p[a]:0;m.visible=w>.04;if(m.visible){m.position.set(t.x+DIRS[a][0]*.04,t.h+.012,t.z+DIRS[a][1]*.04);m.scale.setScalar(.45+.65*w)}}
        if(link)for(const[n,w]of link(s)){const q=T.all[n];if(n!==s)st.line([[t.x+(q.z-t.z)*.12,.64,t.z+(q.x-t.x)*.12],[q.x+(q.z-t.z)*.12,.64,q.z+(q.x-t.x)*.12]],{color:C.ink,width:1+3*w,opacity:.35+.6*w,parent:links})}});
      for(;k<3;k++)lp[k].on=false;if(chosen!=null){const t=T.all[chosen],r=size/2-.02,y=t.h+.02;st.line([[t.x-r,y,t.z-r],[t.x+r,y,t.z-r],[t.x+r,y,t.z+r],[t.x-r,y,t.z+r],[t.x-r,y,t.z-r]],{color:C.ink,width:4,parent:sel})}}}}
