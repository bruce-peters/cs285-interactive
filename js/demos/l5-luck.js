// 2026 recording: easy and hard starts. What each run tells the policy, before and after subtracting a baseline.
import {THREE,C,rng,chart} from '../stage.js';
import {VALUE,MEAN,TRUE,WIN,base,play,mult,push,wrongWay,noise} from './l5-luck.sim.js';
const H=.62,Z=1.75,FY=-1.25,G=[['easy','good'],['easy','bad'],['hard','good'],['hard','bad']],X=[-2.1,-.8,.8,2.1],W=.5,D=.62,SX=3.6;
const sg=v=>(v<0?'−':'+')+Math.abs(v).toFixed(2),avg=(s,m,k)=>2*WIN[s][m]-1-base(k,s);
export default function luck(st,ui){
  const floor=st.mesh(new THREE.BoxGeometry(6.6,.06,4.1),0xe4e5e2,[0,FY,.45]);floor.castShadow=false;
  X.forEach((x,i)=>{st.line([[x-W,0,-D],[x+W,0,-D],[x+W,0,D],[x-W,0,D],[x-W,0,-D]],{width:2.5});st.label(G[i][1]==='good'?'good choice':'bad choice',[x,-1.0,D+.1])});
  st.label('easy starts',[-1.45,1.1,-D]);st.label('hard starts',[1.45,1.1,-D]);const tags=X.map(x=>st.label('',[x,0,-D-.05]));
  const mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.6}),slabs=X.map(x=>st.mesh(new THREE.BoxGeometry(2*W,1,.09),C.yellow,[x,0,-D-.05]));
  const mk=(g,c)=>{const m=new THREE.InstancedMesh(g,mat(c),200);m.frustumCulled=false;m.castShadow=true;st.scene.add(m);return m},shaft=[C.yellow,C.ink].map(c=>mk(new THREE.CylinderGeometry(.014,.014,1,8),c)),head=[C.yellow,C.ink].map(c=>mk(new THREE.ConeGeometry(.042,.11,10),c)),M=new THREE.Matrix4(),O=new THREE.Vector3(),Q=new THREE.Quaternion(),S=new THREE.Vector3(),FL=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),Math.PI);
  st.line([[-3,FY+.05,Z],[3,FY+.05,Z]],{width:2});st.line([[0,FY+.05,Z-.28],[0,FY+.05,Z+.28]],{width:4});const dots=new THREE.InstancedMesh(new THREE.SphereGeometry(.035,10,8),mat(C.red),140);dots.frustumCulled=false;st.scene.add(dots);
  st.label('← wrong way',[-1.15,FY+.02,Z+.42]);st.label('right way →',[1.15,FY+.02,Z+.42]);st.mesh(new THREE.CylinderGeometry(.03,.03,.42,12),C.yellow,[TRUE*SX,FY+.2,Z]);st.label('true average push',[TRUE*SX+.1,FY+.52,Z]);
  let seed=3,R=[],wrong=0,sd=0,cache={};
  const share=(k,N)=>cache[k+N]??=wrongWay(k,N,rng(5),1500);
  return{
    controls:[{id:'k',type:'choice',label:'Baseline',value:'none',options:[['none','No baseline'],['one','One average'],['start','Average per start']]},{id:'N',label:'Runs per batch, N',min:10,max:200,step:5,value:20},{id:'new',type:'button',go:1,label:'New batch',run:()=>{seed++;ui.set({seed})}}],
    steps:[
      {text:'Each arrow is one run. Up: do that choice more. Down: do it less. The length is the weight. A run that succeeds gets +1 and a run that fails gets −1. Easy starts mostly succeed and hard starts mostly fail, whatever the arm chose. So the arrows mostly report which start you drew.',set:{k:'none',N:60},run:()=>seed=3},
      {text:'The thick bars are the long-run average weight for each group. Bad choices from easy starts average +0.60: "do it more". Good choices from hard starts average −0.60: "do it less". The gradient is still right on average, but only because the other two groups push harder the correct way.',set:{k:'none',N:60},run:()=>seed=3},
      {text:'Subtract one average, 0.31, from every reward. This helps a little. The hard starts still mostly point down, because their problem is not the overall average. It is the start.',set:{k:'one',N:60},run:()=>seed=3},
      {text:'Subtract the average <i>of the same start</i>: 0.78 for easy, −0.78 for hard. Now a run is compared with runs that had the same luck. Good choices average +0.18 and bad ones −0.18, in both groups. A failure from an easy start is a long arrow: that was news.',set:{k:'start',N:60},run:()=>seed=3},
      {text:'Look at the strip in front. Each dot is the push from one batch of 20 runs. Left of the black tick, the policy learns to make the bad choice more often. Switch between the three baselines and compare how many dots are on the wrong side.',set:{k:'none',N:20},run:()=>seed=3},
      {text:'Your turn. With no baseline, how many runs per batch until fewer than 2% of the batches push the wrong way? And with a baseline per start?',set:{k:'none',N:20},run:()=>seed=3}],
    update(p){const N=+p.N,u=rng(seed*13);R=Array.from({length:N},()=>play(u));const n=[0,0],c=[0,0,0,0];
      R.forEach(r=>{const g=G.findIndex(q=>q[0]===r.start&&q[1]===r.move),i=c[g]++,v=mult(r,p.k)*H,w=v>0?0:1,j=n[w]++,x=X[g]-W+.08+(2*W-.16)*((i*.618034+.13)%1),z=-D+.1+(2*D-.2)*((i*.7548777+.2)%1),L=Math.max(.02,Math.abs(v)-.1);
        shaft[w].setMatrixAt(j,M.compose(O.set(x,(v>0?1:-1)*L/2,z),Q.identity(),S.set(1,L,1)));head[w].setMatrixAt(j,M.compose(O.set(x,(v>0?1:-1)*(L+.05),z),v>0?Q:FL,S.set(1,1,1)))});
      [0,1].forEach(w=>{for(const q of[shaft[w],head[w]]){q.count=n[w];q.instanceMatrix.needsUpdate=true}});
      G.forEach(([s,m],i)=>{const a=avg(s,m,p.k),h=Math.max(.015,Math.abs(a)*H);slabs[i].scale.y=h;slabs[i].position.y=(a>0?1:-1)*h/2;slabs[i].material.color.setHex(a>0?C.yellow:C.ink);tags[i].text(sg(a));tags[i].pos.y=a>0?h+.13:-h-.12});
      wrong=share(p.k,N);const v=rng(77);for(let i=0;i<140;i++){let s=0;for(let k=0;k<N;k++)s+=push(play(v),p.k)/N;dots.setMatrixAt(i,M.makeTranslation(Math.max(-3,Math.min(3,s*SX)),FY+.07,Z+((i*.618)%1-.5)*.36))}dots.instanceMatrix.needsUpdate=true},
    live(p){const b=R.filter(r=>r.move==='bad'),up=b.filter(r=>mult(r,p.k)>0),one=k=>`${p.k==='none'?`${k}`:`${k}-(${base(p.k,'easy').toFixed(2)})=${(k-base(p.k,'easy')).toFixed(2)}`}`;
      return{big:[[(100*wrong).toFixed(wrong<.095?1:0)+'%',`of batches with ${p.N} runs push the wrong way`,wrong>.1],[sg(avg('easy','bad',p.k)),'average weight of a bad choice from an easy start',avg('easy','bad',p.k)>0],[sg(avg('hard','good',p.k)),'average weight of a good choice from a hard start',avg('hard','good',p.k)<0]],
        tex:String.raw`\begin{aligned}\nabla_\theta J&\approx\tfrac1{${p.N}}\textstyle\sum_i\nabla_\theta\log\pi_\theta(a_i|s_i)\,\big(R_i${p.k==='none'?'':p.k==='one'?'-b':'-b(s_i)'}\big)\\\text{easy start: }&\text{success }${one(1)},\quad\text{failure }${one(-1)}\end{aligned}`,
        note:wrong<.02&&wrong>=.01?`With ${p.k==='none'?'no baseline':p.k==='one'?'one average':'a baseline per start'} it takes about ${p.N} runs.`:''}},
    plotLabel:'Noise of one batch, as a multiple of the true push, against runs per batch',
    plot(svg,p){const f=k=>Array.from({length:39},(_,i)=>[10+5*i,noise(k,10+5*i)/TRUE]);chart(svg,{x:[10,200],y:[0,1.8],xl:'runs per batch',yl:'noise, as a multiple of the true push',mark:+p.N,series:[{pts:f('none'),color:'currentColor',label:'none',dash:p.k!=='none'},{pts:f('one'),color:'light-dark(#8a7400,#e0bf2e)',label:'one average',dash:p.k!=='one'},{pts:f('start'),color:'var(--red)',label:'per start',dash:p.k!=='start'}]})}}}
luck.view={eye:[.3,2.35,6.5],look:[0,-.2,.3]};
