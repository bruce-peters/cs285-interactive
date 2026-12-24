// Lecture 19 clip 5, second demo: the actor step of SAC pulls a Gaussian towards exp(Q/alpha), and a Gaussian has only one hump.
import {THREE,C,rng} from '../stage.js';import {bars,ball} from '../kit.js';import {Q,A,LO,HI,target,gauss,entropy,mean,KL,step,split} from './l19-sac.sim.js';
const n=61,X=a=>a*.8,TOP=1.45,BA=Array.from({length:n},(_,i)=>LO+(HI-LO)*(i+.5)/n);
export default function sac(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(5.6,.06,3.4),0xc4c9c7,[0,-.03,.25]);fl.castShadow=false;
  const T=bars(st,{n,x:[X(LO),X(HI)],z:-.75,width:.86,depth:.26,height:1,color:C.yellow}),curve=st.group(),mug=st.mug(0,.95);mug.scale.setScalar(1.05);
  const dots=Array.from({length:24},()=>ball(st,[0,.07,1],{r:.05}));st.label('steer left',[X(-1.4),.02,1.5]);st.label('steer right',[X(1.5),.02,1.5]);st.label('straight at the mug',[0,.02,1.5]);const lt=st.label('target exp(Q/α)/Z',[0,0,0]),lp=st.label('policy π',[0,0,0]);
  let m=0,l=0,u=rng(4),go=0,tg,sig='',al=.1;const start=()=>{m=+ui.p.m0;l=Math.log(.5);u=rng(4);go=0;shuffle();place()},shuffle=()=>{const v=rng(12),s=Math.exp(l);dots.forEach((d,i)=>{const a=m+s*v.normal();d.position.set(X(Math.max(-3.2,Math.min(3.2,a))),.07,.62+.62*((i*.618)%1))})};
  const place=()=>{const s=Math.exp(l),h=TOP/Math.max(...tg.p,gauss(m,m,s)),B=BA.map(a=>{const i=Math.round((a-LO)/(HI-LO)*(A.length-1));return tg.p[i]*h});T.set(B);curve.wipe();st.line(A.filter((_,i)=>i%2===0).map(a=>[X(a),gauss(a,m,s)*h+.02,-.55]),{color:C.red,width:6,parent:curve});lp.pos.set(X(m)+.1,gauss(m,m,s)*h+.18,-.55);const k=tg.p.indexOf(Math.max(...tg.p));lt.pos.set(X(A[k])+.55,tg.p[k]*h*.55,-.75)};
  const one=k=>{for(let i=0;i<k;i++){const r=step(m,l,al,.05,u);m=r.m;l=r.l}};
  return{
    controls:[{id:'al',label:'Temperature α',min:.1,max:2,step:.05,value:.3,fmt:v=>(+v).toFixed(2)},{id:'m0',label:'Where the policy starts',min:-2.5,max:2.5,step:.1,value:.4,fmt:v=>(v>0?'+':'')+(+v).toFixed(1).replace('-','−')},{id:'one',type:'button',label:'One gradient step',run:()=>{one(1);shuffle();place()}},{id:'run',type:'button',label:'Train 300 steps',go:1,run:()=>{go=300}}],
    steps:[
      {text:'One state, one action number: how far to steer left or right past the mug. Yellow is the target of the actor step, $\\exp(Q/\\alpha)/Z$. It has two humps, since both ways are good. Red is the policy, a Gaussian. The red balls are actions it would try.',set:{al:.3,m0:.4},run:()=>{go=0}},
      {text:'Press <b>Train 300 steps</b>. Every step nudges the mean and the width to shrink $D_{KL}(\\pi\\,\\|\\,\\text{target})$. A Gaussian has one hump, so it settles on one way and gives up the other.',set:{al:.3,m0:.4},run:()=>{go=0}},
      {text:'Start a little further left and train. Now it ends on the other side, although the peak on the right is higher. Which hump it finds depends on where it starts. SAC usually picks one way too.',set:{al:.3,m0:-.6},run:()=>{go=300}},
      {text:'Raise α to 1. Entropy now matters so much that the Gaussian stretches over both humps. Look at the balls: many actions go straight at the mug, where Q is low. A richer policy with two humps would not have to.',set:{al:1,m0:.4},run:()=>{go=300}},
      {text:'Your turn. SAC code often tunes α for you, so that the entropy hits a target. For one action number the usual target is −1. Find the α that gives an entropy near −1 on the right hump.',set:{al:.5,m0:1.6},run:()=>{go=300}}],
    update(p,ch){al=+p.al;const s=[p.al,p.m0].join();tg=target(al);const moved='m0'in(ch||{});if(s!==sig||moved){const g=go;sig=s;if(moved)start();go=g||(moved?0:300)}place()},
    frame(dt){if(go>0){const k=st.paused?6:3;one(Math.min(k,go));go-=k;shuffle();place();ui.refresh()}},
    live(){const s=Math.exp(l),F=v=>v.toFixed(2).replace('-','−').replace('−0.00','0.00'),[L,R]=split(m,s);return{big:[[F(KL(m,s,al)),'KL to the target'],[F(entropy(s)),'entropy of π'],[F(mean(Q,m,s)),'average Q'],[Math.round(L*100)+'% / '+(100-Math.round(L*100))+'%','of π steers left / right'],[`${F(m)} ± ${s.toFixed(2)}`,'π: mean ± width']],
      tex:String.raw`D_{KL}=-\mathcal H(\pi)-\tfrac1\alpha E_\pi[Q]+\log Z=${F(-entropy(s))}-\tfrac{${F(mean(Q,m,s))}}{${al.toFixed(2)}}+${F(tg.logZ)}=${F(KL(m,s,al))}`.replace(/−/g,'-').replace('--','+').replace('+-','-').replace('-\\tfrac{-','+\\tfrac{')}}}}
sac.view={eye:[.3,2.9,5.6],look:[0,.6,.1]};
