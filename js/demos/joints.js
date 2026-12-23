// Clip 3, second demo: two action dimensions that depend on each other. Independent bins mix them up, one after the other does not.
import {THREE,C,rng,Arm} from '../stage.js';
const M=.6,S=.075,HX=.75,HZ=.17,PAD=.1,B=12,LO=-.9,W=1.8/B;
const ease=t=>t*t*(3-2*t);
export const path=([a,b])=>Array.from({length:61},(_,i)=>{const x=-1.75+3.5*i/60;return[x,x<-.8?a*ease((x+1.75)/.95):x<.8?a+(b-a)*ease((x+.8)/1.6):b*(1-ease((x-.8)/.95))]});
export const crash=q=>q.findIndex(([x,z])=>Math.abs(x)<HX+PAD&&Math.abs(z)<HZ+PAD);
const bin=v=>Math.max(0,Math.min(B-1,Math.floor((v-LO)/W)));
export function fit(w,u,n=4000){const J=Array.from({length:B},()=>new Array(B).fill(0)),D=[];for(let i=0;i<n;i++){const s=(i+.5)/n<w?-M:M,a=s+S*u.normal(),b=s+S*u.normal();J[bin(a)][bin(b)]+=1/n;if(i%Math.ceil(n/16)===0)D.push([a,b])}return{J,D}}
const pick=(p,u)=>{let r=u()*p.reduce((a,b)=>a+b,0),i=0;while(i<B-1&&(r-=p[i])>0)i++;return i};
export function draw(J,how,u){const p1=J.map(r=>r.reduce((a,b)=>a+b,0)),i=pick(p1,u),p2=how==='chain'?J[i]:J[0].map((_,j)=>J.reduce((s,r)=>s+r[j],0)),j=pick(p2,u);return[LO+(i+u())*W,LO+(j+u())*W]}
export default function joints(st){
  st.table();const arm=new Arm(st);arm.grip=.002;
  st.mesh(new THREE.BoxGeometry(2*HX,.48,2*HZ),0xb48a5a,[0,.24,0],{roughness:.85});const tape=st.mesh(new THREE.BoxGeometry(2*HX+.004,.484,.07),0xd9c49b,[0,.24,0],{roughness:.4});tape.castShadow=false;
  st.label('start',[-1.8,.1,0]);st.label('goal',[1.85,.1,0]);st.label('a₁: side at this end',[-HX,.1,1.05]);st.label('a₂: side at this end',[HX,.1,1.05]);
  const demos=st.group(),fan=st.group(),hitL=st.label('stopped: contact',[0,1,0]);hitL.on=false;let acts=[],ai=0,J=null,K=null,bad=0;
  const route=a=>{const q=path(a),k=crash(q);return(k<0?q:q.slice(0,Math.max(2,k))).map(v=>[v[0],.3,v[1]])};
  return{
    controls:[{id:'how',type:'choice',label:'How the policy picks a₁ and a₂',value:'demos',options:[['demos','Demos only'],['indep','Each one on its own'],['chain','One after the other']]},{id:'w',label:'Share of demos that go behind',min:0,max:1,step:.05,value:.5,fmt:v=>Math.round(v*100)+'%'}],
    steps:[
      {text:'Now the arm passes a long carton, and one action has two numbers: which side to be on at the near end ($a_1$) and at the far end ($a_2$). Every demo stays on one side the whole way.',set:{how:'demos',w:.5}},
      {text:'Predict each number on its own. Each prediction is perfect: half in front, half behind. But the two picks do not know about each other, so half the runs start on one side, end on the other, and go through the carton.',set:{how:'indep',w:.5}},
      {text:'Pick $a_1$ first, then feed it in when predicting $a_2$. "In front" now leads to "in front". That is all the chain rule equation below says.',set:{how:'chain',w:.5}},
      {text:'If every demo goes the same way, picking each number on its own is fine again. You only need this when the numbers in an action depend on each other, as joints on an arm usually do.',set:{how:'indep',w:0}}],
    update(p){const u=rng(5);demos.wipe();fan.wipe();const f=fit(+p.w,u);J=f.J;for(const d of f.D)st.line(path(d).map(v=>[v[0],.03,v[1]]),{width:1.8,opacity:.6,parent:demos});
      const v=rng(9),src=p.how==='demos'?()=>f.D[Math.floor(v()*f.D.length)]:()=>draw(J,p.how,v);acts=Array.from({length:12},src);K=J.map(r=>r.map(()=>0));bad=0;for(let i=0;i<3000;i++){const a=src();K[bin(a[0])][bin(a[1])]+=1/3000;bad+=(crash(path(a))>=0)/3000}
      if(p.how!=='demos')for(const a of acts)st.line(route(a).map(q=>[q[0],.06,q[2]]),{color:C.red,width:3,parent:fan});ai=0;arm.play(route(acts[0]),{next:()=>route(acts[ai=(ai+1)%acts.length])})},
    frame(dt){arm.drive(dt);const h=crash(path(acts[ai]))>=0&&arm.job.done;hitL.on=h;if(h)hitL.pos.set(arm.pos.x,1,arm.pos.z)},
    live:p=>({big:[[Math.round(bad*100)+'%',p.how==='demos'?'of demos hit the carton':'of sampled actions hit the carton',bad>.05],[p.how==='chain'?'yes':p.how==='indep'?'no':'–','does a₂ know about a₁?']],
      tex:p.how==='chain'?String.raw`p(a_1,a_2\mid s)=p(a_1\mid s)\;p(a_2\mid s,a_1)`:p.how==='indep'?String.raw`p(a_1,a_2\mid s)\;\approx\;p(a_1\mid s)\;p(a_2\mid s)\quad\text{wrong when they depend on each other}`:String.raw`p(a_1,a_2\mid s):\ \text{both in front, or both behind}`}),
    plotLabel:'How often each pair of a1 and a2 comes up, in the demos and in the policy',
    plot(svg,p){const z=9,g=(M,x,t,c)=>{const top=Math.max(...M.flat());return`<text x="${x}" y="12" fill="currentColor">${t}</text><g transform="translate(${x},22)"><rect width="${B*z}" height="${B*z}" fill="none" stroke="currentColor" opacity=".45"/>${M.map((r,i)=>r.map((v,j)=>v>.002?`<rect x="${i*z}" y="${j*z}" width="${z}" height="${z}" fill="${c}" opacity="${(.2+.8*v/top).toFixed(2)}"/>`:'').join('')).join('')}<text x="${B*z/2}" y="${B*z+15}" text-anchor="middle" fill="currentColor">a₁</text><text x="${B*z+6}" y="${B*z/2}" fill="currentColor">a₂</text></g>`};
      svg.setAttribute('viewBox','0 0 460 150');svg.innerHTML=g(J,4,'pairs in the demos','currentColor')+(p.how==='demos'?'':g(K,210,'pairs the policy picks','var(--red)'))}}}
joints.view={eye:[-4.5,4.7,6.4],look:[0,.8,-.55]};
