// 2026 recording 20: take any two guesses for the values. One backup brings them closer, measured by the largest gap.
import {THREE,C,rng,chart} from '../stage.js';import {bars} from '../kit.js';
import {S,BOX,star,guess,roll} from './l17-shrink.sim.js';
const K=60,X=[-1.75,2.05],HT=1.15,f2=v=>v>=10?v.toFixed(1):v.toFixed(2);
export default function shrink(st,ui){
  st.mesh(new THREE.BoxGeometry(4.7,.06,2.1),C.table,[0,-.03,.12]).castShadow=false;
  const o={n:S,x:X,width:.7,depth:.2,height:1},U=bars(st,{...o,z:-.55,color:C.ink}),V=bars(st,{...o,z:-.05,color:C.red}),D=bars(st,{...o,z:.65,color:C.yellow}),x=i=>X[0]+(i+.5)*.38;
  st.label('guess U',[-2.05,.02,-.5]);st.label('guess V',[-2.08,.02,0]);st.label('gap',[-2.05,.02,.68]);for(let i=0;i<S;i++)st.label(i===BOX?'box':String(i+1),[x(i),0,1.08]);
  const mk=st.line([[0,0,0],[0,.1,0]],{width:4}),lm=st.label('',[0,0,0]);let R=[],seed=0;
  return{
    controls:[{id:'w',type:'choice',label:'Start with',value:'rand',options:[['rand','Two random guesses'],['star','All zeros against V*'],['one','V* with one cell wrong']]},{id:'k',label:'Backups k',min:0,max:K,step:1,value:0},{id:'g',label:'Discount γ',min:.5,max:.95,step:.01,value:.9,fmt:v=>(+v).toFixed(2)},{id:'nw',type:'button',label:'New random guesses',run:()=>{seed++;ui.set({w:'rand'})}}],
    steps:[
      {text:'A part can sit in one of 10 cells. It can move left, stay, or move right, and the cell with the box pays 1 per step. Red ($V$) and black ($U$) are two random guesses for the value of each cell. Yellow is the gap between them.',set:{w:'rand',k:0,g:.9},run:()=>seed=0},
      {text:'One backup $\\mathcal T$ of both guesses: each cell becomes its reward plus $\\gamma$ times its best neighbour. The largest gap went from 7.21 to 5.20. It had to fall to at most $0.9\\cdot7.21=6.49$.',set:{w:'rand',k:1,g:.9},run:()=>seed=0},
      {text:'Keep going. After 40 backups the two guesses are almost the same, although nobody told them the right answer. So there is only one place they can both end up: $V^*$, the values that a backup does not change.',set:{w:'rand',k:40,g:.9},run:()=>seed=0},
      {text:'Start from zeros and compare with $V^*$. Here the largest gap shrinks by exactly 0.9 per backup, no faster. The cell with the box has to add up its rewards one at a time. So the bound cannot be improved in general.',set:{w:'star',k:10,g:.9},run:()=>seed=0},
      {text:'Now only cell 5 is wrong, by 3. After one backup the largest gap is 2.70, but <b>three</b> cells are wrong. The root of the summed squares went <b>up</b>, from 3.00 to 3.54. The proof works for the largest gap, and not for this one.',set:{w:'one',k:1,g:.9},run:()=>seed=0},
      {text:'Your turn. Start from zeros, with $\\gamma=0.8$. How many backups until the largest gap is below 1% of its first value? Work it out from $\\gamma^k$ first, then check with the slider.',set:{w:'star',k:0,g:.8},run:()=>seed=0}],
    update(p){const g=+p.g,Vs=star(g),u=rng(seed+1);let a,b;if(p.w==='rand'){a=guess(u,g);b=guess(u,g)}else if(p.w==='star'){a=Array(S).fill(0);b=Vs}else{b=Vs;a=Vs.slice();a[4]+=3}R=roll(a,b,g,K);
      const r=R[+p.k],m=Math.max(...R[0].V,...R[0].U,1/(1-g)*.7)/HT,d=r.V.map((v,i)=>Math.abs(v-r.U[i])),j=d.indexOf(Math.max(...d));V.set(r.V.map(v=>v/m));U.set(r.U.map(v=>v/m));D.set(d.map(v=>v/m));mk.geometry.setPositions([x(j)-.19,d[j]/m+.03,.77,x(j)+.19,d[j]/m+.03,.77]);lm.text(`largest: ${f2(d[j])}`);lm.pos.set(x(j),d[j]/m+.2,.7);lm.on=d[j]>.005},
    live(p){const k=+p.k,g=+p.g,r=R[k],s=R[0].max,b=s*g**k;return{big:[[f2(r.max),'largest gap'],[f2(b),'bound: first gap × γᵏ'],[f2(r.l2),'root of the summed squares',k>0&&r.l2>R[k-1].l2+1e-9],[k?(r.max/Math.max(1e-12,R[k-1].max)).toFixed(2)+' ×':'…','largest gap, compared with one backup ago']],
      tex:String.raw`\|\mathcal T^{${k}}V-\mathcal T^{${k}}U\|_\infty=${f2(r.max)}\;\le\;\gamma^{${k}}\,\|V-U\|_\infty=${g.toFixed(2)}^{${k}}\cdot${f2(s)}=${f2(b)}`,
      note:p.w==='star'&&g===.8&&r.max<.01*s&&k?R[k-1].max>=.01*s?'Solved: ln(0.01) / ln(0.8) = 20.6, so 21 backups. With γ = 0.95 it takes 90.':'It is below 1%, but fewer backups are enough.':''}},
    plotLabel:'Largest gap and root of the summed squares against backups',
    plot(svg,p){const s=R[0].max,g=+p.g,y=Math.max(...R.map(r=>r.l2),s)*1.05;chart(svg,{x:[0,K],y:[0,y],xl:'backups k',yl:'gap',mark:+p.k,series:[{pts:R.map((r,i)=>[i,r.l2]),color:'light-dark(#8a7400,#e0bf2e)',label:'root of squares'},{pts:R.map((r,i)=>[i,s*g**i]),color:'currentColor',label:'first gap × γᵏ',dash:1},{pts:R.map((r,i)=>[i,r.max]),color:'var(--red)',label:'largest gap'}]})}}}
shrink.view={eye:[.15,2.7,4],look:[0,.32,.15]};
