// Turns a demo definition into: 3D stage + guided walkthrough + live math + controls.
import {Stage} from './stage.js';
export function mountDemo(el,factory){
  el.className='demo';
  el.innerHTML=`<div class="stage" role="img" aria-label="Interactive 3D scene. Drag to rotate."></div><div class="walk"><p aria-live="polite"></p><div class="bs"><button class="btn back">Back</button><button class="btn next">Next</button></div></div><div class="live"></div><div class="ctl"></div>`;
  const $=s=>el.querySelector(s);let stage;
  try{stage=new Stage($('.stage'),factory.view)}catch(e){$('.stage').innerHTML='<p style="padding:20px">This browser could not start 3D graphics (WebGL). The rest of the page still works.</p>';$('.walk').remove();return()=>{}}
  el.stage=stage;const p={},inputs={},box=$('.ctl'),live=$('.live');
  const d=factory(stage,{p,refresh:()=>show(),set});
  for(const c of d.controls){
    if(c.type==='button'){const b=document.createElement('button');b.className='btn'+(c.go?' go':'');b.textContent=c.label;b.onclick=()=>{c.run();show()};box.append(b);inputs[c.id]={el:b};continue}
    p[c.id]=c.value;
    if(c.type==='choice'){const g=document.createElement('div');g.className='seg';g.setAttribute('role','group');g.setAttribute('aria-label',c.label);
      g.innerHTML=c.options.map(o=>`<button type="button" data-v="${o[0]}">${o[1]}</button>`).join('');g.onclick=e=>{const v=e.target.dataset?.v;if(v!=null)set({[c.id]:v})};
      box.append(g);inputs[c.id]={put:v=>g.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.v===v))}}
    else if(c.type==='toggle'){const l=document.createElement('label');l.className='tog';l.innerHTML=`<input type="checkbox"><span>${c.label}</span>`;const i=l.firstChild;i.onchange=()=>set({[c.id]:i.checked});box.append(l);inputs[c.id]={put:v=>i.checked=v}}
    else{const l=document.createElement('label');l.innerHTML=`${c.label} <output></output><input type="range" min="${c.min}" max="${c.max}" step="${c.step}">`;const i=l.querySelector('input'),o=l.querySelector('output');i.oninput=()=>set({[c.id]:+i.value});box.append(l);inputs[c.id]={put:v=>{i.value=v;o.textContent=c.fmt?c.fmt(v):v}}}
  }
  function set(vals){Object.assign(p,vals);for(const k in p)inputs[k]?.put(p[k]);d.update(p,vals);show()}
  function show(){const h=d.live(p),tex=h.tex?katex.renderToString(h.tex,{throwOnError:false}):'';
    if(!live.firstChild)live.innerHTML='<div class="big"></div><div class="tex"></div>'+(d.plot?'<svg role="img"></svg>':'');
    live.querySelector('.big').innerHTML=h.big.map(([v,t,bad])=>`<div><b${bad?' style="color:var(--red)"':''}>${v}</b><span>${t}</span></div>`).join('');live.querySelector('.tex').innerHTML=tex;
    if(d.plot){const s=live.querySelector('svg');s.setAttribute('aria-label',d.plotLabel);d.plot(s,p)}
    d.controls.forEach(c=>{if(c.disabled)inputs[c.id].el.disabled=c.disabled()})}
  let i=0;const go=n=>{i=n;const s=d.steps[i];$('.walk p').innerHTML=`<small>Step ${i+1} of ${d.steps.length}</small>`+s.text;renderMathInElement($('.walk p'),{delimiters:[{left:'$',right:'$',display:false}]});$('.back').disabled=!i;$('.next').textContent=i<d.steps.length-1?'Next':'Start over';if(s.run)s.run();set(s.set||{})};
  $('.back').onclick=()=>go(i-1);$('.next').onclick=()=>go((i+1)%d.steps.length);
  stage.frame=(dt,t)=>d.frame?.(dt,t,p);go(0);
  const ro=new ResizeObserver(()=>d.plot&&show());ro.observe(live);
  return()=>{ro.disconnect();stage.dispose()}}
