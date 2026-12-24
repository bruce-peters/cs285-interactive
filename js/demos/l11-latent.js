// Lecture 11, clip 5. An encoder, a decoder and a transition learned together from 8x8 pictures, then used to imagine moves.
import {THREE,C,Arm,rng} from '../stage.js';import {tiles,every,ramp} from '../kit.js';
import {P,make,train,code,image,imagine,moves as draw,measure as test60} from './l11-latent.sim.js';
const STEPS=2600,SZ=.2,SC=(P-1)*SZ/2.3,LX=-1.08,RX=1.08,CM=18.5,Y=.2;
export default function latent(st,ui){
  st.table();const arm=new Arm(st);arm.grip=.012;const cam=tiles(st,{nx:P,nz:P,size:SZ,gap:.015}),img=tiles(st,{nx:P,nz:P,size:SZ,gap:.015});cam.group.position.set(LX,0,.25);img.group.position.set(RX,0,.25);
  const block=st.mesh(new THREE.BoxGeometry(.15,.2,.15),0x5a7f95,[LX,.14,.25]);st.label('what the camera sees now',[LX,.02,1.22]);const il=st.label('what the model imagines',[RX,.02,1.22]);
  const post=st.camera([-2.25,1.7,-1.1],[LX,0,.25]);const ring=st.mesh(new THREE.TorusGeometry(.13,.018,12,36),C.ink,[RX,.09,0]);ring.rotation.x=Math.PI/2;
  let cur=null,key='',M=null,u=null,v=rng(3),A=[],p0=[0,0],Q=[],R=null,j=0,wait=0,hop=null,test=null;
  const at=q=>[LX+q[0]*SC,.25+q[1]*SC],show=(B,o,c)=>B.all.forEach((t,i)=>t.set({color:ramp(o[i],c),h:.03}));
  function fresh(){key=cur.mode;u=rng(2);M=make(cur.mode,u);test=null}
  function moves(){({p:p0,A}=draw(v));start()}
  function start(){j=0;wait=0;dream();const s=at(p0);arm.play([[s[0],Y,s[1]]],{once:true})}
  function dream(){R=imagine(M,p0,A.slice(0,cur.k));}
  const measure=()=>test60(M,cur.k,rng)*CM;
  const slow=every(.2,()=>{dream();ui.refresh()});
  return{
    controls:[{id:'mode',type:'choice',label:'What the training asks for',value:'all',options:[['all','Pictures + dynamics'],['pic','Pictures only'],['dyn','Dynamics only']]},{id:'k',label:'Moves imagined',min:1,max:8,step:1,value:6},{id:'go',type:'button',go:1,label:'Other moves',run:moves}],
    steps:[
      {text:'The left board is the picture from the camera: 64 brightness values and no coordinates. The model squeezes it into two numbers $s=g(o)$, the latent state. It has three parts, trained together right now: the encoder $g$, a decoder that paints the picture back from $s$, and a transition $s\'=f(s,a)$.',set:{mode:'all',k:6}},
      {text:'The model sees only the first picture. Then it applies the transition for each arm move, without looking, and paints the result on the right. The black ring marks where the block really is. Dynamics is learned in two numbers, and pictures are only needed at the start and to check.',set:{mode:'all',k:6},run:moves},
      {text:'The chart shows the latent space. Each line is a straight row or column of block positions, sent through the encoder. With both terms, the net is nearly even, so that "move right" is the same step everywhere and a simple transition can do its job.',set:{mode:'all',k:6}},
      {text:'Train on pictures only. The painted pictures are just as good, but nothing asks for simple motion, so the net in the chart bends. The transition fitted on top of it makes larger errors, and they add up over the moves.',set:{mode:'pic',k:6}},
      {text:'Train on dynamics only. The easiest way to predict $s\'$ is to make all states nearly equal, so the net shrinks. The dynamics error is close to zero, and the painted picture is blurred. This is why the picture term (or a reward term) has to be there.',set:{mode:'dyn',k:6}},
      {text:'Your turn. Imagine only one move, then eight. Which training gives the smallest average error at eight moves, and how much larger is it than at one move?',set:{mode:'all',k:8}}],
    update(p,ch){cur=p;if(p.mode!==key)fresh();if(!A.length)moves();else start();if(M.t>=STEPS)test=measure()},
    frame(dt){if(M.t<STEPS){const t=performance.now();let n=0;while(M.t<STEPS&&(n<2||performance.now()-t<9)){train(M,2,u,M.t<1800?.006:.002);n++}if(M.t>=STEPS){test=measure();dream();ui.refresh()}else slow(dt)}
      arm.drive(dt);const back=(arm.job.way.length-arm.job.pts.length)>0&&arm.job.i<arm.job.way.length-1;
      const q=[(arm.pos.x-LX)/SC,(arm.pos.z-.25)/SC];block.position.set(arm.pos.x,arm.pos.y-Y+.14,arm.pos.z);
      if(arm.job.done){wait+=dt;if(wait>.45){wait=0;if(j<cur.k){j++;const s=at(R.Q[j]);arm.play([[arm.pos.x,Y,arm.pos.z],[s[0],Y,s[1]]],{once:true})}else if(wait===0){hop=(hop??0)+1;if(hop>4){hop=0;start()}}}}
      show(cam,image(q),C.ink);show(img,R.I[Math.min(j,R.I.length-1)].map(x=>Math.max(0,Math.min(1,x))),C.red);const r=R.Q[Math.min(j,R.Q.length-1)];ring.position.set(RX+r[0]*SC,.06,.25+r[1]*SC);il.text(j?`imagined after ${j} move${j>1?'s':''}`:'painted from the first picture')},
    live(p){const c=R.S.at(-1),f=v=>v.toFixed(2);return{big:[[M.pic.toFixed(2),'picture error (sum over 64 pixels)'],[M.dyn<.00005?'0.0000':M.dyn.toFixed(4),'dynamics error in the latent space'],[test==null?'…':test.toFixed(1)+' cm',`block misplaced after ${p.k} imagined move${p.k>1?'s':''}, average of 60`,test>1.2]],
      tex:String.raw`\min\ `+(p.mode==='dyn'?'':String.raw`\underbrace{\|\hat o(s)-o\|^2}_{${f(M.pic)}}`)+(p.mode==='all'?'+':'')+(p.mode==='pic'?'':String.raw`20\,\underbrace{\|f(s,a)-g(o')\|^2}_{${M.dyn.toFixed(4)}}`)+String.raw`,\qquad s=g(o)\in\mathbb R^2`,note:M.t<STEPS?`Training: step ${M.t} of ${STEPS}.`:`Trained for ${STEPS} steps.`}},
    plotLabel:'The latent space: rows and columns of block positions after the encoder',
    plot(svg,p){const W=svg.clientWidth||560,H=170,c=[],G=[-.9,-.6,-.3,0,.3,.6,.9],D=[];for(const a of G){D.push(G.map(b=>code(M,image([a,b]))),G.map(b=>code(M,image([b,a]))))}
      const s=36,X=v=>W/2+v*s,Yy=v=>H/2+8-v*s;svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
      svg.innerHTML=`<g fill="currentColor"><text x="4" y="12">first latent number (across), second (up)</text><path d="M${X(-2.6)} ${Yy(0)}H${X(2.6)}M${X(0)} ${Yy(-2)}V${Yy(2)}" stroke="currentColor" fill="none" opacity=".35"/></g>`+D.map(l=>`<path d="M${l.map(q=>X(Math.max(-3,Math.min(3,q[0]))).toFixed(1)+' '+Yy(Math.max(-2,Math.min(2,q[1]))).toFixed(1)).join('L')}" fill="none" stroke="var(--red)" stroke-width="1.6"/>`).join('')+(()=>{const l=R.S;return `<path d="M${l.map(q=>X(q[0]).toFixed(1)+' '+Yy(q[1]).toFixed(1)).join('L')}" fill="none" stroke="currentColor" stroke-width="2.5"/><circle cx="${X(l[0][0])}" cy="${Yy(l[0][1])}" r="4" fill="currentColor"/>`})()}}}
latent.view={eye:[0,5.3,4.6],look:[0,.1,-.2]};
