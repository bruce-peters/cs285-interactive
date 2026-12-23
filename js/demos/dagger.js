// Clip 5: a real DAgger loop. Policy = average action of the 3 nearest data points.
import {THREE,C,rng,Arm,chart} from '../stage.js';
export const curveZ=x=>.5*Math.sin(1.8*x),X0=-1.8,X1=1.8,SPEED=.055;
const LAB=0xf2a900;
const line=Array.from({length:361},(_,i)=>[X0+i*.01,curveZ(X0+i*.01)]);
export function near(x,z){let b=1e9,k=0;for(let i=0;i<361;i++){const d=(line[i][0]-x)**2+(line[i][1]-z)**2;if(d<b)b=d,k=i}return[k,Math.sqrt(b)]}
export function expert(x,z){const[k]=near(x,z),q=line[Math.min(k+7,360)],i=Math.min(k,353),tx=line[i+7][0]-line[i][0],tz=line[i+7][1]-line[i][1],n=Math.hypot(tx,tz);
  let ax=tx/n+3*(q[0]-x-(line[Math.min(k+7,360)][0]-line[k][0])),az=tz/n+3*(q[1]-z-(line[Math.min(k+7,360)][1]-line[k][1]));const m=Math.hypot(ax,az);return[ax/m*SPEED,az/m*SPEED]}
export const nn=D=>(x,z)=>{const b=[];for(const d of D){const e=(d[0]-x)**2+(d[1]-z)**2;if(b.length<3||e<b[2][0]){b.push([e,d]);b.sort((a,c)=>a[0]-c[0]);b.length>3&&b.pop()}}return[b.reduce((s,q)=>s+q[1][2],0)/b.length,b.reduce((s,q)=>s+q[1][3],0)/b.length]};
export function roll(pi,nudge,seed,gate=null){const u=rng(seed),P=[],lab=[];let x=X0,z=curveZ(X0),human=false,dev=0;
  for(let t=0;t<110&&x<X1-.05;t++){const d=near(x,z)[1];dev+=d;P.push([x,z]);if(gate){if(d>.22)human=true;else if(d<.05)human=false}
    const a=human?expert(x,z):pi(x,z);if(human)lab.push([x,z,...a]);x+=a[0]+nudge*u.normal();z+=a[1]+nudge*u.normal();x=Math.max(-2.2,x);z=Math.max(-1.45,Math.min(1.45,z))}
  P.push([x,z]);return{P,dev:dev/(P.length-1),lab}}
export const demoSet=(rec,seed=2)=>{const D=[];for(let k=0;k<3;k++){const{P}=roll(expert,rec?.05:0,seed+k);for(const p of P)D.push([...p,...expert(...p)])}return D};
export const score=(D,n)=>{const pi=nn(D);let s=0;for(let k=0;k<8;k++)s+=roll(pi,n,900+k).dev;return s/8};
export default function dagger(st,ui){
  st.table();const arm=new Arm(st);arm.holdGlue();
  st.line(line.map(p=>[p[0],.012,p[1]]),{width:9,color:C.pale});st.label('glue path to follow',[1.1,.05,curveZ(1.1)+.25]);
  const data=st.group(),runs=st.group(),tmp=st.group();
  let glow=0,D=[],round=0,phase=0,hist=[],last=null,fresh=[],P=[];
  let EX=0;const names=['1. Train on the data so far','2. Run the policy','3. Ask the expert for labels','4. Add the labels to the data'];
  const arrows=(A,color,g,k=1)=>{const pts=[];for(const[x,z,ax,az]of A){const s=2.3;pts.push([x,z,x+ax*s,z+az*s])}
    const m=new THREE.InstancedMesh(new THREE.ConeGeometry(.034*k,.16*k,8),new THREE.MeshStandardMaterial({color,roughness:.6}),A.length),o=new THREE.Object3D();
    pts.forEach((p,i)=>{o.position.set((p[0]+p[2])/2,.05,(p[1]+p[3])/2);o.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),new THREE.Vector3(p[2]-p[0],0,p[3]-p[1]).normalize());o.updateMatrix();m.setMatrixAt(i,o.matrix)});g.add(m)};
  const drawData=()=>{data.wipe();const b=D.filter(d=>!d.n);arrows((ui.p.rec?b:b.slice(0,b.length/3)).filter((_,i)=>i%(ui.p.rec?2:5)===0),C.ink,data,ui.p.rec?1:1.7);const y=D.filter(d=>d.n);y.length&&arrows(y,LAB,data)};
  function reset(p){D=demoSet(p.rec);round=0;phase=0;hist=[[0,score(D,+p.nudge)]];last=null;fresh=[];P=[];arm.play([[X0,.03,curveZ(X0)]],{once:true});EX=0;for(let k=0;k<8;k++)EX+=roll(expert,+p.nudge,900+k).dev/8;runs.wipe();tmp.wipe();drawData()}
  function doPhase(p){
    if(phase===0){tmp.wipe();runs.wipe();glow=1}
    if(phase===1){runs.wipe();last=roll(nn(D),+p.nudge,31+round,p.mode==='gate'?1:null);P=last.P;arm.play(P.map(a=>[a[0],.03,a[1]]));st.line(P.map(a=>[a[0],.05,a[1]]),{color:C.red,width:4,parent:runs})}
    if(phase===2){fresh=(p.mode==='gate'?last.lab:P.filter((_,i)=>i%2===0).map(a=>[...a,...expert(...a)])).map(a=>Object.assign(a,{n:1}));tmp.wipe();fresh.length&&arrows(fresh,LAB,tmp)}
    if(phase===3){D.push(...fresh);tmp.wipe();drawData();round++;hist.push([round,score(D,+p.nudge)])}
    phase=(phase+1)%4}
  const rounds=n=>{const p=ui.p;for(let i=0;i<n*4;i++)doPhase(p);phase=0;doPhase(p);doPhase(p)};
  let pending=null;
  return{
    controls:[{id:'mode',type:'choice',label:'How the expert helps',value:'label',options:[['label','Label every visited state'],['gate','Take over only when it drifts']]},
      {id:'nudge',label:'Random push per step',min:0,max:.06,step:.005,value:.03,fmt:v=>(v*185).toFixed(1)+' mm'},{id:'rec',type:'toggle',label:'First demos include slips and corrections',value:false},
      {id:'step',type:'button',go:1,label:'Next DAgger step',run:()=>doPhase(ui.p)},{id:'five',type:'button',label:'Run 5 rounds',run:()=>rounds(5)},{id:'reset',type:'button',label:'Reset',run:()=>reset(ui.p)}],
    steps:[
      {text:'Black arrows are expert demos: "from here, move this way". They are clean, so they sit right on the path. Press <b>Next DAgger step</b> twice to train and run the cloned policy.',set:{mode:'label',nudge:.03,rec:false},run:()=>pending=0},
      {text:'Small random pushes knock the red run off the path, and it never comes back. Off the path, the nearest arrow it knows says "keep going parallel". Nothing in $p_{data}$ shows how to return. (With the push at 0, cloning is perfect here.)',set:{mode:'label',nudge:.03,rec:false},run:()=>pending=2},
      {text:'Step 3: the expert labels the states the <i>robot</i> visited (yellow). Those arrows point back to the path. This is the information cloning never had.',set:{mode:'label',nudge:.03,rec:false},run:()=>pending=3},
      {text:'Repeat. After a few rounds, data covers the states the policy really visits, so $p_{data}(o)$ gets close to $p_{\\pi_\\theta}(o)$ and the error drops.',set:{mode:'label',nudge:.03,rec:false},run:()=>pending=22},
      {text:'From the 2026 lecture: labeling frame by frame is awkward for people, so on real arms the operator grabs control only when things go wrong. Fewer labels, and most of the improvement.',set:{mode:'gate',nudge:.03,rec:false},run:()=>pending=22},
      {text:'Zero rounds of DAgger, but the first demos contain slips and corrections. This is the "paradox" from clip 2. Messier demos can train a better policy. (Every stored action here is still a good one. In real demos the slips get stored too, and they hurt a little.)',set:{mode:'label',nudge:.03,rec:true},run:()=>pending=2},
      {text:'So why bother with DAgger? Double the pushes. Messy demos only cover slips about as big as the ones you recorded. Press <b>Run 5 rounds</b>: DAgger pulls ahead, because it labels wherever the robot really goes.',set:{mode:'label',nudge:.06,rec:true},run:()=>pending=2}],
    update(p,ch){if('step'in ch)return;const was=pending==null&&'nudge'in ch?Math.min(round,10):0;reset(p);if(was)rounds(was);if(pending!=null){const n=pending;pending=null;for(let i=0;i<n;i++)doPhase(p)}},
    frame(dt){arm.drive(dt);if(glow>0){glow=Math.max(0,glow-dt*.8);data.children.forEach(m=>{m.material.emissive.setHex(0xffd400);m.material.emissiveIntensity=glow})}},
    live:()=>({big:[['Step '+names[phase][0],'next: '+names[phase].slice(3).toLowerCase()],[round,'rounds done'],[D.length,'labeled examples'],[(hist.at(-1)[1]*18.5).toFixed(1),'average distance from the path (cm)',hist.at(-1)[1]>.12]],
      tex:String.raw`\mathcal D\leftarrow\mathcal D\cup\mathcal D_\pi\qquad |\mathcal D|=${D.length}\qquad \text{goal: }p_{data}(o_t)\approx p_{\pi_\theta}(o_t)`}),
    plotLabel:'Average distance from the path after each DAgger round',
    plot(svg){chart(svg,{x:[0,Math.max(5,hist.at(-1)[0])],y:[0,Math.max(...hist.map(h=>h[1]*18.5),1)*1.1],xl:'DAgger rounds',yl:'average distance from path (cm)',series:[{pts:[[0,EX*18.5],[Math.max(5,hist.at(-1)[0]),EX*18.5]],color:'currentColor',label:'expert',dash:1},{pts:hist.map(h=>[h[0],h[1]*18.5]),color:'var(--red)',label:'policy',dots:1}]})}}}
dagger.view={eye:[2.4,5.8,6.4],look:[0,.8,-.6]};
