// Clip 1: Q, V and advantage of one fixed policy, solved exactly on a small grid.
import {THREE,C} from '../stage.js';import {tiles,ball,ramp} from '../kit.js';import {pick,head,wide,moves} from './l6-pick.js';
import {NX,NZ,MOVES,isTray,isGap,usual,probs,qs,solve,at} from './l6-values.sim.js';
const f=v=>(v<-.05?'−':'')+Math.abs(v).toFixed(1),t=v=>(v<-.05?'-':'')+Math.abs(v).toFixed(1),Hh=q=>Math.max(.03,(q+16)*.062);
export default function values(st,ui){
  wide(st);
  const T=tiles(st,{nx:NX,nz:NZ,size:.52}),ox=-1.15;T.group.position.x=ox;const heads=T.all.map(()=>head(st,T.group,C.red,.05));
  const me=ball(st,[0,0,0],{color:C.ink,r:.09}),B=tiles(st,{nx:4,nz:1,size:.5,gap:.1});B.group.position.set(2.05,0,.35);
  const slab=st.mesh(new THREE.BoxGeometry(2.2,.02,.62),C.ink,[2.05,0,.35],{transparent:true,opacity:.35,depthWrite:false});
  const lv=st.label('',[2.05,0,-.1]);
  moves(st,MOVES.map(m=>m[2]),a=>[2.05+(a-1.5)*.5,.02,.85]);
  let V=solve(.2),eps=.2;
  pick(st,T.all.map(x=>x.m),k=>{const i=k%NX,j=k/NX|0;if(!isTray(i,j)&&!isGap(i,j))ui.set({i,j})});
  return{
    controls:[{id:'a',type:'choice',label:'Action to look at',value:'0',options:MOVES.map((m,a)=>[String(a),m[2][0].toUpperCase()+m[2].slice(1)])},{id:'eps',label:'Chance of a random move',min:0,max:.8,step:.05,value:.2,fmt:v=>Math.round(v*100)+'%'},
      {id:'i',label:'Tile, left to right',min:0,max:NX-1,step:1,value:1,fmt:v=>+v+1},{id:'j',label:'Tile, back to front',min:0,max:NZ-1,step:1,value:2,fmt:v=>+v+1}],
    steps:[
      {text:'The policy moves a part to the tray. Red heads show its usual move, but 20% of its moves are random. The number on a tile is $V^\\pi(s)$: the total reward it collects from there on average. Each move costs 1, the gap costs 10.',set:{eps:.2,i:1,j:2,a:'0'}},
      {text:'The four bars are $Q^\\pi(s,a)$ at the black ball: make this move once, then go back to the policy. The dark sheet is $V^\\pi(s)$, the average of the bars weighted by how often the policy picks each one.',set:{eps:.2,i:3,j:2,a:'0'}},
      {text:'The advantage $A^\\pi$ is how far a bar sticks out above the sheet. Moving to the front from here falls into the gap, so its advantage is very negative. Click other tiles and compare.',set:{eps:.2,i:3,j:2,a:'3'}},
      {text:'Same tile, no random moves. The usual move now has advantage 0 and the rest are negative. When no advantage is above 0, there is nothing left to improve with a single change.',set:{eps:0,i:3,j:2,a:'0'}},
      {text:'Same tile, sloppier policy. Its value drops from 7 to almost 0. The tile did not change, the policy did. That is what the $\\pi$ in $V^\\pi$ is for.',set:{eps:.4,i:3,j:2,a:'0'}},
      {text:'Your turn. On this tile, left of the gap, moving right drops the part. Raise the randomness until dropping it on purpose has a positive advantage. Why does that happen?',set:{eps:.3,i:1,j:3,a:'0'}}],
    update(p){if(+p.eps!==eps){eps=+p.eps;V=solve(eps)}
      T.all.forEach((c,k)=>{const i=k%NX,j=k/NX|0;if(isTray(i,j))c.set({color:ramp(1),h:.1,text:'tray'});else if(isGap(i,j))c.set({color:ramp(1,C.ink),h:.01,text:'gap',ink:'#fff'});else{const v=at(V,i,j);c.set({color:v>=0?ramp(v/10*.85):ramp(-v/14*.6,C.red),h:.06,text:f(v)+'\u200b'})}
        const h=heads[k];h.visible=!isTray(i,j)&&!isGap(i,j);if(h.visible)h.put(c.x,.085,c.z,MOVES[usual(i,j)],.235)});
      const[x,z]=T.at(+p.i,+p.j);me.position.set(ox+x-.17,.15,z-.16);const end=isTray(+p.i,+p.j)||isGap(+p.i,+p.j);
      B.group.visible=slab.visible=lv.on=!end;if(end)return;const q=qs(V,+p.i,+p.j),v=at(V,+p.i,+p.j);q.forEach((y,a)=>B.tile(a,0).set({h:Hh(y),color:a===+p.a?ramp(1,y>=v-.005?C.yellow:C.red,0xffffff):ramp(0),text:f(y)}));slab.position.y=Hh(v);lv.text('V(s) = '+f(v));lv.pos.y=Hh(v)},
    live(p){const i=+p.i,j=+p.j,a=+p.a;if(isTray(i,j)||isGap(i,j))return{big:[['end','the run stops on this tile']],note:'Pick another tile.'};const q=qs(V,i,j),v=at(V,i,j),pr=probs(i,j,eps),A=q[a]-v,n=MOVES[a][2];
      return{big:[[f(v),'V(s), what the policy gets on average'],[f(q[a]),`Q(s, ${n}), if it moves ${n} first`],[(A>.05?'+':'')+f(A),`advantage of ${n}`,A<-.005]],
        tex:String.raw`\begin{aligned}V^\pi(s)&=${pr.map((w,k)=>`${w.toFixed(2)}\\cdot(${t(q[k])})`).join('+')}=${t(v)}\\A^\pi(s,\text{${n}})&=Q^\pi-V^\pi=${t(q[a])}-(${t(v)})=${t(A)}\end{aligned}`,
        note:i===1&&j===3&&a===0&&A>0?'Solved. This policy wanders so long that paying 10 once is cheaper than the steps it would still take.':''}}}}
values.view={eye:[.36,4.6,3.95],look:[.4,.2,-.02]};
