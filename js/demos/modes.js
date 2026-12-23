// Clip 3: demos go left or right around a mug. Which action distribution can copy that?
import {THREE,C,rng,Arm} from '../stage.js';
export const MU=.75,SD=.13,MUG=.32;
export const pdf=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI));
export default function modes(st){
  st.table();const arm=new Arm(st);
  st.mug();arm.grip=.002; // MUG is the mug's radius plus room for the fingers
  st.label('mug',[0,.72,0]);st.label('start',[-1.8,.1,0]);st.label('goal',[1.8,.1,0]);
  const demos=st.group(),fan=st.group(),curve=st.group();const lbl=st.label('',[0,1.4,0]);
  const path=a=>Array.from({length:31},(_,i)=>{const u=i/30;return[-1.75+3.5*u,.06,a*Math.sin(Math.PI*u)**1.3]});
  // the arm stops at the first touch instead of pushing through
  const route=a=>{const q=path(a).map(v=>[v[0],.3,v[2]]),k=q.findIndex(v=>v[0]*v[0]+v[2]*v[2]<MUG*MUG);return k<0?q:q.slice(0,Math.max(2,k))};
  const bump=st.label('stopped: contact',[0,1,0]);bump.on=false;
  let acts=[],crash=0,ai=0,w=.5;
  const data=(z,w)=>w*pdf(z,-MU,SD)+(1-w)*pdf(z,MU,SD);
  function model(p){const m=(1-2*p.w)*MU,s=Math.sqrt(SD*SD+4*p.w*(1-p.w)*MU*MU),B=+p.bins,lo=-1.2,bw=2.4/B;
    if(p.head==='demos')return{d:()=>0,s:u=>(u()<p.w?-MU:MU)+SD*u.normal(),tex:String.raw`a=\text{sideways swing}\qquad a\approx+${MU}\text{ in front},\quad a\approx-${MU}\text{ behind}`};
    if(p.head==='mse')return{d:z=>pdf(z,m,.02),s:()=>m,tex:String.raw`\hat a=\arg\min_a\sum_i(a_i-a)^2=\text{average}(a_i)=${m.toFixed(2)}\quad\text{no spread at all: one action, every time}`};
    if(p.head==='gauss')return{d:z=>pdf(z,m,s),s:u=>m+s*u.normal(),tex:String.raw`\pi_\theta(a|o)=\mathcal N(\mu{=}${m.toFixed(2)},\,\sigma{=}${s.toFixed(2)})\quad\text{same average as MSE, plus a learned spread}`};
    if(p.head==='mix')return{d:z=>data(z,p.w),s:u=>(u()<p.w?-MU:MU)+SD*u.normal(),tex:String.raw`\pi_\theta(a|o)=\sum_i w_i\,\mathcal N(\mu_i,\Sigma_i)=${(+p.w).toFixed(2)}\,\mathcal N(-${MU},${SD}^2)+${(1-p.w).toFixed(2)}\,\mathcal N(${MU},${SD}^2)`};
    const m_=Array.from({length:B},(_,i)=>{let q=0;for(let k=0;k<20;k++)q+=data(lo+(i+(k+.5)/20)*bw,p.w)*bw/20;return q}),S=m_.reduce((a,b)=>a+b);
    return{d:z=>{const i=Math.floor((z-lo)/bw);return i<0||i>=B?0:m_[i]/S/bw},s:u=>{let r=u()*S,i=0;while(i<B-1&&(r-=m_[i])>0)i++;return lo+(i+u())*bw},
      tex:String.raw`\text{7 joints at once: }${B}^7\approx${(B**7).toExponential(0).replace(/e\+?(\d+)/,'\\times10^{$1}')}\text{ outputs. One joint at a time: }7\times${B}=${7*B}`}}
  let cur;
  return{
    controls:[{id:'head',type:'choice',label:'Policy output',value:'demos',options:[['demos','Demos only'],['mse','MSE: run the average'],['gauss','One Gaussian: sample from it'],['mix','Mixture of Gaussians'],['bins','Discrete bins']]},
      {id:'w',label:'Share of demos that go behind the mug',min:0,max:1,step:.05,value:.5,fmt:v=>Math.round(v*100)+'%'},{id:'bins',label:'Number of bins',min:2,max:40,step:1,value:12}],
    steps:[
      {text:'Black lines are teleop demos. Half go in front of the mug, half behind. Both are correct. The action we care about is how far to swing sideways.',set:{head:'demos',w:.5}},
      {text:'An MSE policy (red) outputs one action: the average. The standing shape shows how likely the policy finds each action. The average of "in front" and "behind" is straight into the mug, every single time.',set:{head:'mse',w:.5}},
      {text:'Let it learn a spread too, and sample. One wide Gaussian misses the mug sometimes, but only by luck, and its favorite action is still the mug. More data fixes neither of these.',set:{head:'gauss',w:.5}},
      {text:'A mixture has one bump per route, so sampled actions go one way or the other and almost never split the difference.',set:{head:'mix',w:.5}},
      {text:'Bins can take any shape. Try 2 bins, then 20. The catch is on the equation line: a 7-joint arm needs bins$^7$ outputs unless you predict one joint at a time.',set:{head:'bins',w:.5,bins:12}},
      {text:'Go back to MSE and slide the demo share to 0%. With one consistent route, MSE works fine. Sometimes the cheap fix is telling your operators to pick one side.',set:{head:'mse',w:0}}],
    update(p){w=+p.w;const u=rng(11);demos.wipe();fan.wipe();curve.wipe();
      for(let i=0;i<16;i++)st.line(path(((i+.5)/16<w?-1:1)*MU+SD*u.normal()),{width:1.8,opacity:.55,parent:demos});
      cur=model(p);acts=Array.from({length:14},()=>Math.max(-1.35,Math.min(1.35,cur.s(u))));
      if(p.head!=='demos')acts.forEach(a=>{const q=path(a);st.line(q.map(v=>[v[0],.09,v[2]]),{color:C.red,width:3,parent:fan});
        if(Math.abs(a)<MUG){const m=new THREE.Mesh(new THREE.SphereGeometry(.06,12,8),new THREE.MeshStandardMaterial({color:C.red}));m.position.set(-Math.sqrt(MUG*MUG-a*a),.1,a);fan.add(m)}});
      ai=0;arm.play(route(acts[0]),{next:()=>route(acts[ai=(ai+1)%acts.length])});
      let n=0;const v=rng(5);for(let i=0;i<4000;i++)if(Math.abs(cur.s(v))<MUG)n++;crash=n/4000;
      const sh=new THREE.Shape(),K=.42,N=240;sh.moveTo(-1.35,0);let top=0,tz=0;for(let i=0;i<=N;i++){const z=-1.35+2.7*i/N,h=Math.min(1.5,K*cur.d(z));if(h>top)top=h,tz=z;sh.lineTo(z,h)}sh.lineTo(1.35,0);
      const g=new THREE.ShapeGeometry(sh);const m=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:C.red,transparent:true,opacity:.6,side:THREE.DoubleSide,depthWrite:false}));m.rotation.y=-Math.PI/2;m.position.set(0,.62,0);curve.add(m);
      lbl.pos.set(0,.8+top,tz);lbl.text('most likely action');lbl.on=p.head!=='demos'},
    frame(dt){arm.drive(dt);const hit=Math.abs(acts[ai])<MUG&&arm.job.done;bump.on=hit;if(hit)bump.pos.set(arm.pos.x,.95,arm.pos.z)},
    live:p=>({big:[[Math.round(crash*100)+'%',p.head==='demos'?'of demos hit the mug':'of the policy\'s actions hit the mug',crash>.05],...(p.head==='demos'?[]:[[p.head==='gauss'||p.head==='mse'?((1-2*p.w)*MU).toFixed(2):p.head==='mix'?'±'+MU:p.bins+' bins',p.head==='gauss'||p.head==='mse'?'predicted average (0 is the mug)':'what the policy can express']])],tex:cur.tex})}}
modes.view={eye:[-4.5,4.5,6.4],look:[0,.85,-.6]};
