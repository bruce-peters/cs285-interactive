// The real Franka Emika Panda, drawn from its CAD-derived meshes and posed by its real joint angles.
import * as THREE from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {CHAIN,FINGER,TIP,solve} from './panda-math.js';
export const UNITS=5.4,BASE=[0,0,-2.6],PLATE=.06; // scene units per metre, so 1 unit is 18.5 cm and the table is about 80 cm wide
let model=null;const load=()=>model??=new GLTFLoader().loadAsync(new URL('../models/panda.glb',import.meta.url).href).then(g=>g.scene).catch(e=>{model=null;throw e});
const quat=([w,x,y,z])=>new THREE.Quaternion(x,y,z,w).normalize(),Z=new THREE.Vector3(0,0,1);
// robot x (forward) is scene z, robot y is scene x, robot z is scene y
const TURN=new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0,0,1),new THREE.Vector3(1,0,0),new THREE.Vector3(0,1,0))),Q=new THREE.Quaternion();
export const reachable=(x,y,z,yaw=0)=>solve((z-BASE[2])/UNITS,(x-BASE[0])/UNITS,(y-PLATE)/UNITS,yaw);
export class Arm{
  constructor(st){this.pos=new THREE.Vector3(0,.8,0);this.grip=.04;this.yaw=0;this.tool=0;
    const root=this.root=new THREE.Group();root.position.set(BASE[0],PLATE,BASE[2]);root.quaternion.copy(TURN);root.scale.setScalar(UNITS);st.scene.add(root);let p=root;const bodies=[root];
    this.rest=CHAIN.map(([t,q])=>{const g=new THREE.Group();g.position.set(...t);g.quaternion.copy(quat(q));p.add(g);bodies.push(g);p=g;return g.quaternion.clone()});
    this.joints=bodies.slice(1,8);this.hand=bodies[8];this.fingers=[0,1].map(i=>{const g=new THREE.Group();g.position.z=FINGER;g.rotation.z=i*Math.PI;this.hand.add(g);return g});
    st.mesh(new THREE.BoxGeometry(1.25,PLATE,1.5),0x55595c,[BASE[0],PLATE/2,BASE[2]-.2],{metalness:.75,roughness:.4});
    load().then(s=>{if(st.dead)return;const put=(n,g)=>{const m=s.getObjectByName(n).clone();m.traverse(o=>{if(o.isMesh)o.castShadow=o.receiveShadow=true});g.add(m)};
      ['link0','link1','link2','link3','link4','link5','link6','link7','hand'].forEach((n,i)=>put(n,bodies[i]));this.fingers.forEach(f=>put('left_finger',f))}).catch(()=>st.label('The robot model did not load. Refresh to try again.',[0,1.2,-1]));
    this.tip(0,.8,0)}
  // Put a glue syringe in the gripper. tip() then places the needle instead of the fingertips.
  holdGlue(){const g=new THREE.Group(),add=(r1,r2,h,z,c,o={})=>{const m=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,24),new THREE.MeshStandardMaterial({color:c,roughness:.35,...o}));m.rotation.x=Math.PI/2;m.position.z=z;m.castShadow=true;g.add(m)};
    this.tool=.055;this.grip=.0125;add(.0125,.0125,.085,TIP-.012,0xe9e6da);add(.0129,.0129,.022,TIP-.008,0xf2a900);add(.004,.0125,.014,TIP+.0375,0xe9e6da);add(.0014,.0022,.0105,TIP+.0498,0x9aa0a4,{metalness:.8});this.hand.add(g)}
  // Move the gripper so its tip is at scene position (x,y,z), pointing straight down. grip: half the finger opening in metres, 0 to 0.04.
  tip(x,y,z,{yaw=this.yaw,grip=this.grip}={}){this.pos.set(x,y,z);this.yaw=yaw;this.grip=grip;const s=reachable(x,y+this.tool*UNITS,z,yaw);this.q=s.q;this.ok=s.ok;
    this.joints.forEach((j,i)=>j.quaternion.copy(this.rest[i]).multiply(Q.setFromAxisAngle(Z,s.q[i])));this.fingers.forEach(f=>f.position.y=0);this.fingers[0].position.y=grip;this.fingers[1].position.y=-grip}
}
