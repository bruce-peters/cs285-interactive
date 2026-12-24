// Click a mesh without breaking drag to rotate. cb gets the index of the mesh that was hit.
import {THREE} from '../stage.js';
export function pick(st,meshes,cb){let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);
  cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const b=cv.getBoundingClientRect(),r=new THREE.Raycaster();
    r.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=r.intersectObjects(meshes)[0];if(h)cb(meshes.indexOf(h.object))})}
// Small flat arrow head that shows a policy's move on a tile. dir is [dx,dz].
export function head(st,g,color,size=.07){const m=new THREE.Mesh(new THREE.ConeGeometry(size,size*2.1,3),new THREE.MeshStandardMaterial({color,roughness:.6}));m.scale.z=.35;m.castShadow=true;g.add(m);
  m.put=(x,y,z,[dx,dz],off=0)=>{m.position.set(x+dx*off,y,z+dz*off);m.rotation.set(-Math.PI/2,0,Math.atan2(-dz,dx)-Math.PI/2,'XYZ');return m};return m}
// Many small balls drawn at once. put([[x,y,z],...], colors?) with colors as hex numbers.
export function cloud(st,max,{r=.03,color=0xf2c500}={}){const m=new THREE.InstancedMesh(new THREE.SphereGeometry(r,10,8),new THREE.MeshStandardMaterial({color:0xffffff,roughness:.6}),max),M=new THREE.Matrix4(),K=new THREE.Color();m.frustumCulled=false;m.count=0;st.scene.add(m);
  m.put=(P,cols)=>{m.count=Math.min(max,P.length);for(let i=0;i<m.count;i++){m.setMatrixAt(i,M.setPosition(...P[i]));m.setColorAt(i,K.setHex(cols?cols[i]:color))}m.instanceMatrix.needsUpdate=true;if(m.instanceColor)m.instanceColor.needsUpdate=true;return m};return m}
// Step back on narrow screens until a wide scene fits. The stage does this by itself only below a shape of 1.45 to 1.
export function wide(st,a=1.9){const e=st.eye.clone(),size=st.size.bind(st);st.size=()=>{const r=(st.el.clientWidth||600)/(st.el.clientHeight||400);st.eye.copy(e).sub(st.look).multiplyScalar(Math.max(1,a/r)/Math.max(1,1.45/r)).add(st.look);size()};st.size()}
// Labels right, left, back, front under four bars. On a phone they become arrows, since the words do not fit next to each other. one: put all four arrows in one label, for bars that stand very close.
export function moves(st,names,at,one){const L=names.map((n,a)=>st.label(n,at(a))),x=L.map(l=>l.pos.x),size=st.size.bind(st);st.size=()=>{const s=(st.el.clientWidth||600)<480,j=s&&one;L.forEach((l,a)=>l.text(j?a?'':'→\u2002←\u2002↑\u2002↓':s?'→←↑↓'[a]:names[a]));L[0].pos.x=j?(x[0]+x[3])/2:x[0];size()};st.size()}
