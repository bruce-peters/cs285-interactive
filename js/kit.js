// Building blocks for demos that are about numbers, not only arms. All take the Stage first.
import {THREE,C} from './stage.js';
const mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),hex=h=>[(h>>16&255)/255,(h>>8&255)/255,(h&255)/255];
// Pale to red for "bad / learned", pale to yellow for "value / goal / new". t in 0..1.
const lin=c=>new THREE.Color().setRGB(...c,THREE.SRGBColorSpace).toArray();
export const ramp=(t,to=C.yellow,from=0xf1f1ee)=>lin(mix(hex(from),hex(to),Math.max(0,Math.min(1,t))));

// Height map over the ground plane. f(x,z) gives the height, color(x,z,h) an [r,g,b] from ramp(). Call set() to change it.
export function surface(st,{x:[x0,x1],z:[z0,z1],n=48,f=()=>0,color=()=>ramp(0),opacity=1}){
  const g=new THREE.PlaneGeometry(1,1,n,n),m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({vertexColors:true,side:THREE.DoubleSide,roughness:.75,transparent:opacity<1,opacity}));
  const P=g.attributes.position;g.setAttribute('color',new THREE.BufferAttribute(new Float32Array(P.count*3),3));m.receiveShadow=true;st.scene.add(m);
  m.set=(f,color)=>{for(let i=0;i<P.count;i++){const x=x0+(x1-x0)*(i%(n+1))/n,z=z0+(z1-z0)*Math.floor(i/(n+1))/n,h=f(x,z);P.setXYZ(i,x,h,z);g.attributes.color.setXYZ(i,...color(x,z,h))}P.needsUpdate=true;g.attributes.color.needsUpdate=true;g.computeVertexNormals()};m.set(f,color);return m}

// Grid of tiles centred on the origin. tile(i,j) has: set({color:[r,g,b],h,text,dim}). i runs left to right, j back to front.
export function tiles(st,{nx,nz,size=.5,gap=.03,y=0}){
  const T=[],g=st.group(),at=(i,j)=>[(i-(nx-1)/2)*size,(j-(nz-1)/2)*size];
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){const[x,z]=at(i,j),m=new THREE.Mesh(new THREE.BoxGeometry(size-gap,1,size-gap),new THREE.MeshStandardMaterial({color:0xf1f1ee,roughness:.8}));m.receiveShadow=m.castShadow=true;g.add(m);
    let face=null,last='';const t={x,z,m,h:.04,set({color,h,text,ink='#111'}={}){if(color)m.material.color.setRGB(...color);if(h!=null)t.h=Math.max(.01,h);m.scale.y=t.h;m.position.set(x,y+t.h/2,z);
      if(text!=null&&(text+ink)!==last){last=text+ink;if(!face){const c=document.createElement('canvas');c.width=c.height=128;face=new THREE.Mesh(new THREE.PlaneGeometry(size*.86,size*.86),new THREE.MeshBasicMaterial({map:new THREE.CanvasTexture(c),transparent:true,depthWrite:false}));face.material.map.colorSpace=THREE.SRGBColorSpace;face.material.map.anisotropy=8;face.rotation.x=-Math.PI/2;g.add(face)}
        const c=face.material.map.image,k=c.getContext('2d');k.clearRect(0,0,128,128);k.fillStyle=ink;const s=String(text);k.font=`600 ${s.length>4?34:s.length>3?42:50}px "Hanken Grotesk",sans-serif`;k.textAlign='center';k.textBaseline='middle';k.fillText(s,64,66);face.material.map.needsUpdate=true}
      if(face)face.position.set(x,y+t.h+.004,z);return t}};T.push(t.set())}
  return{tile:(i,j)=>T[j*nx+i],all:T,at,group:g}}

// Row of bars, for a distribution. set(values 0..1, colors?) with colors as hex numbers.
export function bars(st,{n,x=[-1.5,1.5],z=0,y=0,width=.8,depth=.12,height=1,color=C.red}){const g=st.group(),w=(x[1]-x[0])/n,B=[];
  for(let i=0;i<n;i++){const m=new THREE.Mesh(new THREE.BoxGeometry(w*width,1,depth),new THREE.MeshStandardMaterial({color,roughness:.6}));m.castShadow=true;m.position.x=x[0]+(i+.5)*w;m.position.z=z;g.add(m);B.push(m)}
  return{group:g,bar:i=>B[i],x:i=>x[0]+(i+.5)*w,set(v,colors){v.forEach((a,i)=>{const h=Math.max(.004,a*height);B[i].scale.y=h;B[i].position.y=y+h/2;if(colors)B[i].material.color.setHex(colors[i])})}}}

// Solid arrow from a to b ([x,y,z] each). move(a,b) repositions it.
export function arrow(st,a,b,{color=C.ink,r=.018,parent=st.scene}={}){const g=new THREE.Group(),mat=new THREE.MeshStandardMaterial({color,roughness:.6}),s=new THREE.Mesh(new THREE.CylinderGeometry(r,r,1,12),mat),h=new THREE.Mesh(new THREE.ConeGeometry(r*2.8,r*7,16),mat);g.add(s,h);parent.add(g);
  const A=new THREE.Vector3(),D=new THREE.Vector3(),up=new THREE.Vector3(0,1,0);g.move=(a,b)=>{A.set(...a);D.set(...b).sub(A);const L=D.length();g.visible=L>1e-3;if(!g.visible)return g;const head=Math.min(r*7,L*.5);g.position.copy(A);g.quaternion.setFromUnitVectors(up,D.normalize());s.scale.y=L-head*.9;s.position.y=(L-head*.9)/2;h.scale.setScalar(head/(r*7));h.position.y=L-head/2;return g};g.color=c=>mat.color.setHex(c);return g.move(a,b)}

// Ball for a state, sample or agent.
export const ball=(st,pos,{color=C.red,r=.07}={})=>st.mesh(new THREE.SphereGeometry(r,24,16),color,pos);
// Calls f every s seconds of demo time: const tick=every(.5,step); frame:dt=>tick(dt)
export const every=(s,f)=>{let t=0;return dt=>{t+=dt;while(t>=s){t-=s;f()}}};
