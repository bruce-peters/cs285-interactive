// Clip 4: goal-conditioned cloning. Any trajectory is a correct demo for the places it reached.
import {THREE,C,rng,Arm} from '../stage.js';
const B=[1.9,1.2],P1=[1.5,-.7],START=[-1.6,.8],ST=.09;
export function wander(n,seed=4){const u=rng(seed),out=[];for(let k=0;k<n;k++){let x=(u()*2-1)*B[0],z=(u()*2-1)*B[1],a=u()*6.28,p=[[x,z]];
  for(let t=0;t<48;t++){a+=.2*u.normal();const nx=x+ST*Math.cos(a),nz=z+ST*Math.sin(a);if(Math.abs(nx)>B[0]||Math.abs(nz)>B[1]){a+=1.9;t--;continue}x=nx;z=nz;p.push([x,z])}out.push(p)}return out}
const hitAt=p=>p.findIndex(q=>Math.hypot(q[0]-P1[0],q[1]-P1[1])<.2);
export function pairs(tr,mode){const D=[],add=(p,t,g,h)=>{const q=p[t+1];D.push([...p[t],...g,q[0]-p[t][0],q[1]-p[t][1],h])};for(const p of tr){const T=p.length-1;
  if(mode==='one'){const k=hitAt(p);for(let t=0;t<k;t++)add(p,t,P1,0)}
  else for(let t=0;t<T;t++)for(let h=1;t+h<=T;h+=3)add(p,t,p[t+h],h)}return D}
// Policy: weighted average of the actions whose (state, goal) are closest to ours.
export function run(D,goal,mode,s=START,steps=75){const path=[s.slice()];let[x,z]=s;if(!D.length)return path;const E=new Float64Array(D.length);
  for(let t=0;t<steps;t++){if(Math.hypot(x-goal[0],z-goal[1])<.12)break;let m=1e9,vx=0,vz=0;
    for(let i=0;i<D.length;i++){const d=D[i],e=(d[0]-x)**2+(d[1]-z)**2+(mode==='one'?0:(d[2]-goal[0])**2+(d[3]-goal[1])**2);E[i]=e;if(e<m)m=e}
    for(let i=0;i<D.length;i++){const e=E[i]-m;if(e<.06){const w=Math.exp(-e/.012);vx+=w*D[i][4];vz+=w*D[i][5]}}
    const n=Math.hypot(vx,vz)||1;x=Math.max(-B[0],Math.min(B[0],x+vx/n*ST));z=Math.max(-B[1],Math.min(B[1],z+vz/n*ST));path.push([x,z]);
    if(mode==='one'&&Math.hypot(x-P1[0],z-P1[1])<.12)break}return path}
export default function goals(st,ui){
  const tb=st.table(),arm=new Arm(st),tr=st.group(),ro=st.group(),tiles=st.group();arm.grip=.004;
  const pin=st.mesh(new THREE.TorusGeometry(.13,.035,12,32),C.yellow,[0,.03,0]);pin.rotation.x=-Math.PI/2;
  const lg=st.label('goal g',[0,.3,0]);st.label('start',[START[0],.2,START[1]]);
  let all=wander(120),D=[],path=[START],dist=0,cov=0;
  // click the table to place the goal; a drag still rotates the view
  let down;const cv=st.r.domElement;cv.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY]);
  cv.addEventListener('pointerup',e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return;const b=cv.getBoundingClientRect(),r=new THREE.Raycaster();
    r.setFromCamera(new THREE.Vector2((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2),st.cam);const h=r.intersectObject(tb)[0];
    if(h)ui.set({gx:Math.max(-1.8,Math.min(1.8,+h.point.x.toFixed(1))),gz:Math.max(-1.1,Math.min(1.1,+h.point.z.toFixed(1)))})});
  let sig='';
  return{
    controls:[{id:'mode',type:'choice',label:'What the policy is trained on',value:'one',options:[['one','One task: π(a|s)'],['any','Relabeled goals: π(a|s,g)']]},
      {id:'n',label:'Play trajectories collected',min:2,max:120,step:2,value:100},{id:'gx',label:'Goal, left to right',min:-1.8,max:1.8,step:.1,value:1.5,fmt:v=>(+v).toFixed(1)},{id:'gz',label:'Goal, back to front',min:-1.1,max:1.1,step:.1,value:-.7,fmt:v=>(+v).toFixed(1)}],
    steps:[
      {text:'Someone teleoperated the arm with no plan, just playing (thin lines). We only care about one goal, so we keep the few runs that reached it (darker) and throw the rest away.',set:{mode:'one',n:100,gx:1.5,gz:-.7}},
      {text:'Ask that policy for a different goal. It has no input for the goal, so it cannot even hear the question. It heads for the old spot.',set:{mode:'one',n:100,gx:-.2,gz:-.9}},
      {text:'Relabel instead: a run that passed through a point is a valid demo of how to get there, though not always a short one. So later states in a run become goals $g$ (here every third one, to keep the demo fast). Same data, far more training examples.',set:{mode:'any',n:100,gx:-.2,gz:-.9}},
      {text:'Click anywhere on the table to set a goal and watch the arm go there. Nobody ever demonstrated these tasks.',set:{mode:'any',n:100,gx:1.2,gz:.9}},
      {text:'This one fails, even though the goal is on yellow. Runs did reach this spot, just never from near your start. The state is familiar and the goal is familiar, but the pair is new. That is the second distribution shift.',set:{mode:'any',n:100,gx:-1.4,gz:-1.1}},
      {text:'Now drop to 6 trajectories. The bare patches are places no run reached, and this goal is in one, so the arm fails. Many yellow goals fail too: a run passed through them, but no run shows the way there from this start.',set:{mode:'any',n:6,gx:1,gz:-1}}],
    update(p){const s=p.mode+p.n;if(s!==sig){sig=s;const use=all.slice(0,+p.n);D=pairs(use,p.mode);tr.wipe();tiles.wipe();
        const kept=p.mode==='one'?use.filter(q=>hitAt(q)>0):use;
        for(const q of use){const k=kept.includes(q);st.line(q.map(a=>[a[0],.015,a[1]]),{width:k?1.4:1,color:k?C.ink:C.grey,opacity:k?.32:.3,parent:tr})}
        let hit=0,tot=0;const N=new Uint32Array(19*12);for(const d of D){const i=Math.floor((d[2]+1.9)/.2),j=Math.floor((d[3]+1.2)/.2);if(i>=0&&i<19&&j>=0&&j<12)N[i*12+j]++}
        for(let i=0;i<19;i++)for(let j=0;j<12;j++){const x=-1.9+.1+i*.2,z=-1.2+.1+j*.2,c=N[i*12+j];tot++;if(c)hit++;else continue;
          const m=new THREE.Mesh(new THREE.BoxGeometry(.18,.01,.18),new THREE.MeshBasicMaterial({color:C.yellow,transparent:true,opacity:Math.min(.38,.12+c/160)}));m.position.set(x,.006,z);tiles.add(m)}cov=hit/tot}
      const g=[+p.gx,+p.gz];pin.position.set(g[0],.03,g[1]);lg.pos.set(g[0],.32,g[1]);path=run(D,g,p.mode);const e=path.at(-1);dist=Math.hypot(e[0]-g[0],e[1]-g[1]);arm.play(path.map(a=>[a[0],.12,a[1]]),{once:true});
      ro.wipe();st.line(path.map(a=>[a[0],.05,a[1]]),{color:C.red,width:5,parent:ro})},
    frame(dt){arm.drive(dt)},
    live:p=>({big:[[D.length.toLocaleString(),'training examples from the same play data'],[Math.round(cov*100)+'%','of the table covered by goals'],[dist<.15?'reached':'missed by '+Math.round(dist*18.5)+' cm','result for this goal',dist>=.15]],
      tex:p.mode==='one'?String.raw`\max_\theta \log\pi_\theta(a_t\mid s_t)\qquad\text{no }g\text{, so every request gets the same answer}`:String.raw`\text{for each run: }\max_\theta\;\log\pi_\theta(a_t\mid s_t,\,g=s_{t+h})\qquad\text{the goal is whatever came later}`})}}
goals.view={eye:[2.4,5.8,6.6],look:[0,.75,-.6]};
