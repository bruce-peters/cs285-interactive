// Shared 3D stage: scene, camera, labels, fat lines and real-size props.
// Colours mean the same thing everywhere, and match the lecture slides:
// black = expert / training data, red = learned policy, yellow = robot and newly added data.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {Line2} from 'three/addons/lines/Line2.js';
import {LineGeometry} from 'three/addons/lines/LineGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
export {THREE};export {Arm} from './robot.js';
export const C={ground:0xd5d8d8,table:0xaeb3b1,ink:0x111111,red:0xd7261e,yellow:0xffd400,grey:0x8b8b86,pale:0xb9b9b3};
export const calm=matchMedia('(prefers-reduced-motion:reduce)').matches;

export function rng(seed=1){let a=seed>>>0;const u=()=>{a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
  u.normal=()=>Math.sqrt(-2*Math.log(1-u()))*Math.cos(2*Math.PI*u());return u}

export class Stage{
  constructor(el,{eye=[3.6,3.4,4.6],look=[0,.2,0]}={}){
    this.el=el;this.labels=[];this.scene=new THREE.Scene();this.scene.background=new THREE.Color(C.ground);
    this.cam=new THREE.PerspectiveCamera(38,1,.05,80);this.cam.position.set(...eye);this.eye=new THREE.Vector3(...eye);this.look=new THREE.Vector3(...look);
    try{this.r=new THREE.WebGLRenderer({antialias:true});this.r.setPixelRatio(Math.min(devicePixelRatio,2));this.r.shadowMap.enabled=true;this.r.shadowMap.type=THREE.PCFSoftShadowMap}
    catch{ // no 3D graphics: everything except the picture still works
      const c=document.createElement('p');c.className='flat';c.textContent='This browser could not start 3D graphics (WebGL). The steps, numbers, charts and sliders still work.';this.flat=true;const no=()=>{};this.r={domElement:c,setAnimationLoop:no,setSize:no,render:no,dispose:no,forceContextLoss:no,setViewport:no,setScissor:no,setScissorTest:no}}
    el.append(this.r.domElement);
    this.ctl=new OrbitControls(this.cam,this.r.domElement);this.ctl.target.copy(this.look);this.ctl.enableDamping=true;this.ctl.enableZoom=false;this.ctl.maxPolarAngle=1.5;this.ctl.addEventListener('start',()=>this.moved=true);
    const bar=document.createElement('div');bar.className='tools';bar.innerHTML='<span>Drag to rotate</span><button type="button">Pause</button>';el.append(bar);this.bar=bar;this.paused=calm;const pb=bar.lastChild,say=()=>pb.textContent=this.paused?'Play':'Pause';say();pb.onclick=()=>{this.paused=!this.paused;say()};if(this.flat)bar.remove();
    el.tabIndex=0;this.keys=e=>{const k={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.08],ArrowDown:[0,.08]}[e.key];if(!k||e.target!==el)return;e.preventDefault();this.moved=true;const s=new THREE.Spherical().setFromVector3(this.cam.position.clone().sub(this.ctl.target));s.theta+=k[0];s.phi=Math.max(.15,Math.min(1.5,s.phi+k[1]));this.cam.position.setFromSpherical(s).add(this.ctl.target)};el.addEventListener('keydown',this.keys);
    this.r.domElement.style.touchAction='pan-y';
    if(!this.flat){const pm=new THREE.PMREMGenerator(this.r),room=new RoomEnvironment();this.env=pm.fromScene(room,.04);this.scene.environment=this.env.texture;this.scene.environmentIntensity=.42;room.dispose();pm.dispose()}
    this.scene.add(new THREE.HemisphereLight(0xffffff,0x9a9a94,.55));
    const d=new THREE.DirectionalLight(0xffffff,2.1);d.position.set(4,8,3);d.castShadow=true;d.shadow.mapSize.set(1024,1024);
    Object.assign(d.shadow.camera,{left:-5,right:5,top:6,bottom:-5});d.shadow.radius=4;d.shadow.normalBias=.03;this.scene.add(d);
    this.vis=true;this.frame=()=>{};this.after=null;
    this.ro=new ResizeObserver(()=>this.size());this.ro.observe(el);
    this.io=new IntersectionObserver(e=>this.vis=e[0].isIntersecting);this.io.observe(el);
    this.size();this.t0=performance.now();
    this.r.setAnimationLoop(t=>{const dt=Math.max(0,Math.min((t-this.t0)/1000,.05));this.t0=t;if(!this.vis||document.hidden)return;if(!this.paused)this.frame(dt,t/1000);this.ctl.update();this.draw()});
  }
  // while paused, jump straight to the result of a change
  kick(){if(this.paused)for(let i=0;i<160;i++)this.frame(.05,0)}
  size(){const w=this.el.clientWidth||600,h=this.el.clientHeight||400;this.w=w;this.h=h;this.r.setSize(w,h);this.cam.aspect=w/h;
    // step back on narrow screens so the whole table stays in view
    const k=Math.max(1,1.45/this.cam.aspect);if(!this.moved){this.cam.position.copy(this.look).add(this.eye.clone().sub(this.look).multiplyScalar(k))}
    this.cam.updateProjectionMatrix();this.draw()}
  draw(){const r=this.r;r.setViewport(0,0,this.w,this.h);r.setScissorTest(false);r.render(this.scene,this.cam);
    if(this.after)this.after(r);
    if(this.flat)return;
    // Labels sit at their point. If two would overlap, the later one takes the nearest free spot, with a line if that is above.
    const v=new THREE.Vector3(),used=[...(this.keep||[])];for(const l of this.labels){v.copy(l.pos).project(this.cam);const on=l.on&&v.z<1&&l.el.textContent;l.el.hidden=!on;
      if(on){const w=l.w||=l.el.offsetWidth,h=23,ax=(v.x+1)/2*this.w,ay=(1-v.y)/2*this.h,x0=Math.max(4,Math.min(this.w-w-4,ax-w/2));let x=x0,y=Math.max(4,Math.min(this.h-h-4,ay-h/2));const y0=y;
        const free=(x,y)=>x>=4&&y>=4&&x+w<=this.w-4&&y+h<=this.h-4&&!used.some(q=>x<q[0]+q[2]+3&&x+w+3>q[0]&&y<q[1]+q[3]+3&&y+h+3>q[1]);
        if(!free(x,y)){let best=1e9;for(const q of used)for(const[cx,cy]of[[x0,q[1]-h-4],[x0,q[1]+q[3]+4],[q[0]-w-4,y0],[q[0]+q[2]+4,y0]]){const d=Math.abs(cx-x0)*.8+Math.abs(cy-y0);if(d<best&&free(cx,cy)){best=d;x=cx;y=cy}}}
        used.push([x,y,w,h]);l.el.style.transform=`translate(${x}px,${y}px)`;l.el.style.setProperty('--d',(y0-y>8&&x===x0?y0-y:0)+'px');l.el.style.setProperty('--x',Math.max(4,Math.min(w-4,ax-x))+'px')}}}
  label(text,pos){const el=document.createElement('div');el.className='lbl';el.textContent=text;this.el.append(el);
    const l={el,pos:new THREE.Vector3(...pos),on:true,w:0,text(t){if(el.textContent!==t){el.textContent=t;l.w=0}}};this.labels.push(l);return l}
  mesh(geo,color,pos=[0,0,0],opt={}){const m=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color,roughness:.62,metalness:.04,...opt}));m.position.set(...pos);m.castShadow=!opt.transparent;m.receiveShadow=true;this.scene.add(m);return m}
  // front edge at z = d/2; it runs back far enough to carry the robot's base
  table(w=4.4,d=2.9,back=3.45){const D=d/2+back,t=this.mesh(new THREE.BoxGeometry(w,.12,D),C.table,[0,-.06,d/2-D/2]);t.castShadow=false;return t}
  // 8 cm wide, 9 cm tall
  mug(x=0,z=0,color=0x4f6472){const g=this.group(),mat=new THREE.MeshStandardMaterial({color,roughness:.28,side:THREE.DoubleSide}),v=(a,b)=>new THREE.Vector2(a,b);
    const cup=new THREE.Mesh(new THREE.LatheGeometry([v(0,.02),v(.17,.02),v(.195,0),v(.21,.03),v(.216,.47),v(.206,.486),v(.194,.47),v(.188,.06),v(0,.05)],48),mat),h=new THREE.Mesh(new THREE.TorusGeometry(.115,.026,12,32,Math.PI*1.12),mat);
    h.position.set(.2,.25,0);h.rotation.z=-Math.PI*.56;[cup,h].forEach(m=>{m.castShadow=m.receiveShadow=true;g.add(m)});g.position.set(x,0,z);return g}
  // A depth camera the size of an Intel RealSense D435 (9 x 2.5 x 2.5 cm) on a post
  camera(pos,look){const g=this.group(),body=(geo,c,p,o={})=>{const m=new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color:c,roughness:.4,...o}));m.position.set(...p);m.castShadow=true;g.add(m);return m};
    body(new THREE.CapsuleGeometry(.0675,.35,8,24),0xc9cdd0,[0,0,0],{metalness:.7}).rotation.z=Math.PI/2;body(new THREE.BoxGeometry(.4,.1,.02),0x0c0d0e,[0,0,-.062]);
    for(const x of[-.15,-.02,.08,.16])body(new THREE.CylinderGeometry(.03,.03,.02,20),0x20262b,[x,0,-.07],{roughness:.1}).rotation.x=Math.PI/2;
    g.position.set(...pos);g.lookAt(new THREE.Vector3(...pos).multiplyScalar(2).sub(new THREE.Vector3(...look)));
    const post=this.mesh(new THREE.CylinderGeometry(.03,.03,pos[1]+1.2,16),0x2b2e30,[pos[0],(pos[1]-1.2)/2-.06,pos[2]+.06],{metalness:.6});g.post=post;return g}
  // pts: [[x,y,z],...]. colors: optional [[r,g,b],...]
  line(pts,{color=C.ink,width=2.5,opacity=1,colors=null,parent=this.scene}={}){
    if(pts.length<2)pts=[pts[0]??[0,0,0],pts[0]??[0,0,0]];
    const g=new LineGeometry();g.setPositions(pts.flat());if(colors)g.setColors(colors.flat());
    const m=new LineMaterial({color:colors?0xffffff:color,linewidth:width,vertexColors:!!colors,transparent:opacity<1,opacity,depthWrite:opacity>=1});
    const l=new Line2(g,m);parent.add(l);return l}
  group(){const g=new THREE.Group();this.scene.add(g);g.wipe=()=>{for(const c of [...g.children]){g.remove(c);c.geometry?.dispose();c.material?.dispose()}};return g}
  dispose(){this.dead=true;this.el.removeEventListener('keydown',this.keys);this.env?.dispose();this.r.setAnimationLoop(null);this.ro.disconnect();this.io.disconnect();this.ctl.dispose();
    this.scene.traverse(o=>{o.geometry?.dispose();const m=o.material;m&&(Array.isArray(m)?m:[m]).forEach(x=>x.dispose())});this.r.dispose();this.r.forceContextLoss();this.el.replaceChildren()}
}

// Small line chart. series: [{pts:[[x,y]],color,label,dash}]
// mark: optional x value to point at
export function chart(svg,{x:[x0,x1],y:[y0,y1],xl,yl,series,mark}){series=series.filter(s=>s.pts.length);
  const W=svg.clientWidth||560,H=150,L=46,R=120,T=20,B=30,X=v=>L+(v-x0)/(x1-x0||1)*(W-L-R),Y=v=>H-B-(Math.min(v,y1)-y0)/(y1-y0||1)*(H-T-B),f=v=>+v.toPrecision(3);
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);const used=[];
  const tag=s=>{const p=s.pts.at(-1);let y=Y(p[1])+4;used.sort((a,b)=>a-b);for(const u of used)if(Math.abs(u-y)<15)y=u+15;used.push(y);return `<text x="${W-R+8}" y="${y}" fill="${s.color}" font-weight="600">${s.label}</text>`};
  const tags=[...series].sort((a,b)=>b.pts.at(-1)[1]-a.pts.at(-1)[1]).map(tag).join('');
  svg.innerHTML=`<g fill="currentColor"><path d="M${L} ${T}V${H-B}H${W-R}" stroke="currentColor" fill="none" opacity=".5"/><text x="${L}" y="12">${yl}</text><text x="${W-R}" y="${H-6}" text-anchor="end">${xl}</text><text x="${L-6}" y="${T+8}" text-anchor="end">${f(y1)}</text><text x="${L-6}" y="${H-B}" text-anchor="end">${f(y0)}</text>${mark!=null?`<path d="M${X(mark)} ${T}V${H-B}" stroke="currentColor" stroke-width="1.5"/>`:''}<text x="${L}" y="${H-10}">${f(x0)}</text></g>`+
    series.map(s=>`<path d="M${s.pts.map(p=>X(p[0]).toFixed(1)+' '+Y(p[1]).toFixed(1)).join('L')}" fill="none" stroke="${s.color}" stroke-width="2.5" ${s.dash?'stroke-dasharray="5 5"':''}/>${s.dots?s.pts.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="${s.color}"/>`).join(''):''}`).join('')+tags}
