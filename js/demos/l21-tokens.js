// Lecture 21, 2026 page: a two-token language model trained with a verifier. Tile = one answer, height = its probability.
import {THREE,C,rng,chart} from '../stage.js';import {tiles,ramp} from '../kit.js';
import {V,SUM,right,fresh,probs,update,stats,noise,REFP} from './l21-tokens.sim.js';
export const K=8,LR=1,STEPS=200;
export default function tokens(st,ui){
  const fl=st.mesh(new THREE.BoxGeometry(4.6,.06,4.2),0xc6caca,[0,-.05,0]);fl.castShadow=false;
  const T=tiles(st,{nx:V,nz:V,size:.37,gap:.03}),balls=st.group();
  st.label('first digit →',[.1,.05,2.12]);st.label('second digit →',[-2.35,.05,-.2]);for(const i of[0,9]){st.label(String(i),[T.at(i,0)[0],.02,1.93]);st.label(String(i),[-1.98,.02,T.at(0,V-1-i)[1]])}const lm=st.label('',[0,0,0]);
  let auto=0,m=fresh(),u=rng(1),H=[],left=0,p={},key='',S=[],nz=0,ghost=null;
  const row=b=>V-1-b; // second digit 0 in front
  const paint=()=>{const{p:P}=probs(m);let top=[0,0,0];for(let a=0;a<V;a++)for(let b=0;b<V;b++){const q=P[a][b],ok=right(a,b);if(q>top[0])top=[q,a,b];T.tile(a,row(b)).set({h:.02+.95*Math.pow(q,.75),color:ok?ramp(.3+.7*Math.min(1,q*5)):ramp(Math.min(1,q*9),C.red),text:ok?`${a}+${b}`:''})}
    const[x,z]=T.at(top[1],row(top[2]));lm.pos.set(x,.02+.95*Math.pow(top[0],.75)+.16,z);lm.text(`${top[1]}, ${top[2]}: ${Math.round(top[0]*100)}%`);
    balls.wipe();S.forEach(([a,b],i)=>{const[x,z]=T.at(a,row(b)),h=.02+.95*Math.pow(P[a][b],.75),n=S.slice(0,i).filter(s=>s[0]===a&&s[1]===b).length;const d=new THREE.Mesh(new THREE.SphereGeometry(.05,12,8),new THREE.MeshStandardMaterial({color:C.ink}));d.position.set(x-.1+.1*(n%3),h+.05+.09*Math.floor(n/3),z+.1);balls.add(d)})};
  const opt=()=>({K,lr:LR,base:p.base==='yes'?1:0,beta:+p.beta,free:+p.free});
  const reset=()=>{m=fresh();u=rng(1);H=[[0,stats(m)]];left=0;S=[];nz=noise(m,opt(),rng(3),200);paint()};
  return{
    controls:[{id:'base',type:'choice',label:'Subtract the group average',value:'yes',options:[['no','Raw reward'],['yes','Minus group average']]},{id:'free',label:'Free points for every answer',min:0,max:10,step:1,value:0,fmt:v=>String(+v)},{id:'beta',label:'Weight of the KL, β',min:0,max:.6,step:.02,value:0,fmt:v=>(+v).toFixed(2)},
      {id:'go',type:'button',go:1,label:'Train 200 updates',disabled:()=>left>0,run(){if(left<=0)left=STEPS}}],
    steps:[
      {text:'Prompt: "Give two digits that add up to 7." An answer is two tokens, so there are 100 answers, one tile each. Height is how likely the model is to write it. The 8 numbered tiles are right. This is the model after pre-training: it has a rough idea, and 22% of its answers are right.',set:{base:'yes',free:0,beta:0},run(){key=''}},
      {text:'Each update samples 8 answers (black dots), and a verifier pays 1 for a right sum. Each answer is scored against the average of its group. Accuracy goes to 99%, but look at the tiles: nearly all of it is one single answer.',set:{base:'yes',free:0,beta:0},run(){auto=1}},
      {text:'Start over, now with a KL penalty towards the pre-trained model. About 85% end up right, and several different right answers stay alive. You trade a little accuracy for a model that still sounds like itself.',set:{base:'yes',free:0,beta:.2},run(){auto=1}},
      {text:'Now give every answer 10 free points, say for good manners, and drop the group average. Right answers still score 1 more. But every sampled answer gets pushed up, right or wrong, and the gradient is 27 times noisier. The model locks on to a wrong answer. With other random draws that happens in about 2 of 3 runs.',set:{base:'no',free:10,beta:0},run(){auto=1}},
      {text:'Your turn. Keep the 10 free points and switch the group average back on. Find a $\\beta$ with at least 75% right <b>and</b> at least 5 kinds of right answers after <b>Train 200 updates</b>. What goes wrong below that range, and what above it?',set:{base:'yes',free:10,beta:.06}}],
    update(q){p=q;const k=[q.base,q.free,q.beta].join();if(k!==key||auto){key=k;reset();if(auto){auto=0;left=STEPS}}},
    frame(){if(left<=0)return;for(let i=0;i<4&&left>0;i++,left--){S=update(m,opt(),u);const n=H.at(-1)[0]+1;H.push([n,stats(m)])}paint();ui.refresh()},
    live(q){const s=H.at(-1)[1],b=+q.beta,f=v=>v.toFixed(2),r0=+q.free,mean=S.length?S.reduce((a,x)=>a+x[2],0)/S.length:null,x=S[0];return{big:[[Math.round(s.acc*100)+'%','of answers are right',H.length>100&&s.acc<.5],[s.acc<.05?'none':s.kinds.toFixed(1),'kinds of right answers in use',s.kinds<1.5||s.acc<.05],[f(s.kl),'KL from the pre-trained model'],[nz.toFixed(2),'noise in one update at the start',nz>.4]],
      tex:x?String.raw`\hat A_1=\bar r_1${q.base==='yes'?String.raw`-\tfrac18\textstyle\sum_k\bar r_k`:''}=${f(x[2])}${q.base==='yes'?`-${mean<0?`(${f(mean)})`:f(mean)}=${f(x[2]-mean)}`:''}\quad\text{for the answer }(${x[0]},${x[1]})`:String.raw`\bar r=${r0?r0+'+':''}\mathbf 1[a+b=7]-\beta\,(\log\pi_\theta-\log\pi_{\text{ref}})`,
      note:`Update ${H.at(-1)[0]}. Groups of ${K} answers.`}},
    plotLabel:'Accuracy and kinds of right answers during training',
    plot(svg){if(H.length<3)return void(svg.innerHTML='');const s=H.filter((_,i)=>i%4===0||i===H.length-1);chart(svg,{x:[0,Math.max(200,H.at(-1)[0])],y:[0,1],xl:'updates',yl:'share',series:[{pts:s.map(([n,q])=>[n,q.acc]),color:'light-dark(#8a7400,#e0bf2e)',label:'right'},{pts:s.map(([n,q])=>[n,q.kinds/8]),color:'currentColor',label:'kinds ÷ 8',dash:1}]})}}}
tokens.view={eye:[-1.75,3.75,4.3],look:[-.02,-.12,.12]};
