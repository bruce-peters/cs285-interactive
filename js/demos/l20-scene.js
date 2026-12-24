// Shared pieces of the Lecture 20 scenes: a table top seen as a grid, a laptop, and paths across it.
import {THREE,C} from '../stage.js';import {surface,ramp} from '../kit.js';
// a closed laptop of w by d, with its middle at x,z of the group
export function laptop(st,w,d){const g=st.group(),box=(a,b,c,col)=>{const m=new THREE.Mesh(new THREE.BoxGeometry(a,b,c),new THREE.MeshStandardMaterial({color:col,roughness:.45}));m.castShadow=m.receiveShadow=true;g.add(m);return m};
  box(w,.022,d,0x7b8388).position.y=.011;box(w,.022,d,0x969ea3).position.y=.036;const c=new THREE.Mesh(new THREE.CylinderGeometry(d*.09,d*.09,.004,24),new THREE.MeshStandardMaterial({color:0xd9dddf}));c.position.y=.049;g.add(c);return g}
// lane scene: columns along x, rows along z. at(x,z) gives the position of a cell
export function lanes(st,{nx,nz,size,lap:[x0,x1,z0,z1]}){
  const X=x=>(x-(nx-1)/2)*size,Z=z=>(z-(nz-1)/2)*size,b=st.mesh(new THREE.BoxGeometry(nx*size+.14,.08,nz*size+.14),0x5d6263,[0,-.05,0]);b.castShadow=false;
  const sf=surface(st,{x:[X(0)-size/2,X(nx-1)+size/2],z:[Z(0)-size/2,Z(nz-1)+size/2],n:42}),L=laptop(st,(x1-x0+1)*size,(z1-z0+1)*size);L.position.set((X(x0)+X(x1))/2,0,(Z(z0)+Z(z1))/2);st.label('laptop',[(X(x0)+X(x1))/2,.05,Z(z1)+size*.1]);
  const G=st.group(),jit=i=>((i*.618)%1-.5)*size*.62;
  return{X,Z,lap:L,
    // f(column, row) in reward units. Yellow = no cost, pale = costs reward
    paint(f){sf.set(()=>0,(x,z)=>ramp(Math.max(0,Math.min(1,f(x/size+(nx-1)/2,z/size+(nz-1)/2))),C.yellow,0xf4f4f0))},
    clear(){G.wipe()},
    // Z = one row per column. h lifts the line, so that lines lie above each other in a fixed order
    path(P,{color=C.red,width=2.4,opacity=1,h=.02,i=0}={}){st.line(P.map((z,x)=>[X(x),h,Z(z)+jit(i)]),{color,width,opacity,parent:G})},
    pos:(P,t,i=0)=>{const a=Math.max(0,Math.min(nx-1,t)),k=Math.min(nx-2,Math.floor(a)),f=a-k;return[X(a),Z(P[k]+(P[k+1]-P[k])*f)+jit(i)]}}}
// a cup: open cylinder with a dark top
export function cup(st,color=C.ink,s=1){const g=st.group(),a=new THREE.Mesh(new THREE.CylinderGeometry(.062*s,.05*s,.13*s,24),new THREE.MeshStandardMaterial({color,roughness:.5})),b=new THREE.Mesh(new THREE.CylinderGeometry(.05*s,.05*s,.004,24),new THREE.MeshStandardMaterial({color:0x3a2a20}));a.position.y=.065*s;b.position.y=.131*s;a.castShadow=true;g.add(a,b);return g}
