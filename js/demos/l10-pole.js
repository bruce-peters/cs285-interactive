// A pole on a hinge, held out in front of the gripper by a short shaft so it can swing past the hand. Shared by the two clip 4 demos.
import {THREE,C} from '../stage.js';
export const U=5.4,PY=1.3,ZR=-.55,ZP=ZR+.5,PMAX=.34;
export function makePole(st,L){const g=st.group(),mat=(c,o={})=>new THREE.MeshStandardMaterial({color:c,roughness:.45,...o}),len=L*U;
  const shaft=new THREE.Mesh(new THREE.CylinderGeometry(.035,.035,ZP-ZR+.14,20),mat(0x70777b,{metalness:.7}));shaft.rotation.x=Math.PI/2;shaft.position.z=(ZR-ZP)/2+.02;
  const arm=new THREE.Group(),rod=new THREE.Mesh(new THREE.CylinderGeometry(.024,.024,len,16),mat(C.ink)),bob=new THREE.Mesh(new THREE.SphereGeometry(.095,28,20),mat(C.red));rod.position.y=len/2;bob.position.y=len;arm.add(rod,bob);
  [shaft,rod,bob].forEach(m=>m.castShadow=true);g.add(shaft,arm);
  return{group:g,set(p,th){g.position.set(p*U,PY,ZP);arm.rotation.z=-th},tip:(p,th)=>[p*U+len*Math.sin(th),PY+len*Math.cos(th),ZP]}}
