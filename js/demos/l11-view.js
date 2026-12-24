// Drawing help for the Lecture 11 and 12 demos: a chart that lies on the table, and an arm that follows a moving target at a safe speed.
import {THREE,C} from '../stage.js';
// x and y are data ranges. Data y grows away from the viewer. Returns maps, a line drawer that clips to the board, and dots.
export function board(st,{x:[x0,x1],y:[y0,y1],sx=[-1.75,1.75],sz=[1.2,-1.15],color=0xe9ebea,frame=true}){
  const X=v=>sx[0]+(v-x0)/(x1-x0)*(sx[1]-sx[0]),Z=v=>sz[0]+(v-y0)/(y1-y0)*(sz[1]-sz[0]),clamp=v=>Math.max(y0,Math.min(y1,v));
  const m=st.mesh(new THREE.PlaneGeometry(sx[1]-sx[0]+.12,sz[0]-sz[1]+.12),color,[(sx[0]+sx[1])/2,.004,(sz[0]+sz[1])/2],{roughness:.95});m.rotation.x=-Math.PI/2;m.castShadow=false;
  if(frame)st.line([[sx[0],.008,sz[1]],[sx[0],.008,sz[0]],[sx[1],.008,sz[0]]],{color:0x6b6f6d,width:1.5});
  const line=(pts,o={})=>{const P=[];let seg=[];const flush=()=>{if(seg.length>1)P.push(seg);seg=[]};for(const[a,b]of pts){if(b<y0-.02*(y1-y0)||b>y1+.02*(y1-y0)){if(seg.length)seg.push([X(a),o.y??.02,Z(clamp(b))]);flush();continue}seg.push([X(a),o.y??.02,Z(b)])}flush();P.forEach(s=>st.line(s,o))};
  const dot=(a,b,{color=C.ink,r=.035,parent=st.scene}={})=>{const s=new THREE.Mesh(new THREE.SphereGeometry(r,16,12),new THREE.MeshStandardMaterial({color,roughness:.6}));s.castShadow=true;s.position.set(X(a),r+.004,Z(clamp(b)));parent.add(s);return s};
  return{X,Z,line,dot,at:(a,b,y=.02)=>[X(a),y,Z(clamp(b))],mesh:m}}
// Move the arm toward [x,y,z] in a straight line at no more than v units per second.
export function follow(arm,[x,y,z],dt,v=2){const p=arm.pos,d=Math.hypot(x-p.x,y-p.y,z-p.z),k=d<1e-6?1:Math.min(1,v*dt/d);arm.tip(p.x+(x-p.x)*k,p.y+(y-p.y)*k,p.z+(z-p.z)*k);return d*(1-k)}
