// Turns a demo definition into: 3D stage + guided walkthrough + live math + controls.
import {Stage} from './stage.js';
export function mountDemo(el,factory,{step=0,onStep=()=>{}}={}){
  el.classList.add('demo');
  el.innerHTML=`<div class="walk"><p aria-live="polite" tabindex="-1"></p><div class="bs"><button class="btn back">Back</button><button class="btn next">Next</button></div></div><div class="stage" role="group" aria-label="3D view. Drag, or use the arrow keys, to rotate it."></div><div class="big"></div><div class="ctl"></div><div class="live"><div class="tex"></div><p class="note2" hidden></p></div>`;
  const $=s=>el.querySelector(s);let stage;
  stage=new Stage($('.stage'),factory.view);
  el.stage=stage;const p={},inputs={},box=$('.ctl'),live=$('.live');
  const d=factory(stage,{p,refresh:()=>show(),set});
  for(const c of d.controls){
    if(c.type==='button'){const b=document.createElement('button');b.className='btn'+(c.go?' go':'');b.textContent=c.label;b.onclick=()=>{c.run();show();stage.kick()};box.append(b);inputs[c.id]={el:b};continue}
    p[c.id]=c.value;
    if(c.type==='choice'){const g=document.createElement('div');g.className='seg';g.setAttribute('role','group');g.setAttribute('aria-label',c.label);
      g.innerHTML=c.options.map(o=>`<button type="button" data-v="${o[0]}">${o[1]}</button>`).join('');g.onclick=e=>{const v=e.target.dataset?.v;if(v!=null)set({[c.id]:v})};
      box.append(g);inputs[c.id]={put:v=>g.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.v===v))}}
    else if(c.type==='toggle'){const l=document.createElement('label');l.className='tog';l.innerHTML=`<input type="checkbox"><span>${c.label}</span>`;const i=l.firstChild;i.onchange=()=>set({[c.id]:i.checked});box.append(l);inputs[c.id]={put:v=>i.checked=v}}
    else{const l=document.createElement('label');l.innerHTML=`${c.label} <output></output><input type="range" min="${c.min}" max="${c.max}" step="${c.step}">`;const i=l.querySelector('input'),o=l.querySelector('output');i.setAttribute('aria-label',c.label);i.oninput=()=>later({[c.id]:+i.value},()=>o.textContent=c.fmt?c.fmt(+i.value):i.value);box.append(l);inputs[c.id]={put:v=>{i.value=v;o.textContent=c.fmt?c.fmt(v):v}}}
  }
  // one update per frame, however fast the slider moves
  let queued=null;function later(v,now){now();if(queued)return void Object.assign(queued,v);queued={...v};requestAnimationFrame(()=>{const q=queued;queued=null;if(!stage.dead)set(q)})}
  function set(vals){Object.assign(p,vals);for(const k in p)inputs[k]?.put?.(p[k]);d.update(p,vals);show();stage.kick()}
  function show(){const h=d.live(p),tex=h.tex?katex.renderToString(h.tex,{throwOnError:false}):'';
    if(d.plot&&!live.querySelector(':scope>svg'))live.insertAdjacentHTML('beforeend','<svg role="img"></svg>');
    const n=live.querySelector('.note2');n.hidden=!h.note;n.textContent=h.note||'';
    $('.big').innerHTML=h.big.map(([v,t,bad])=>`<div><b${bad?' class="bad"':''}>${v}</b><span>${t}</span></div>`).join('');live.querySelector('.tex').innerHTML=tex;
    if(d.plot){const s=live.querySelector(':scope>svg');s.setAttribute('aria-label',d.plotLabel);d.plot(s,p)}
    d.controls.forEach(c=>{if(c.disabled)inputs[c.id].el.disabled=c.disabled()})}
  let i=0;const go=n=>{i=n;const s=d.steps[i];$('.walk p').innerHTML=`<small>Step ${i+1} of ${d.steps.length}</small>`+s.text;renderMathInElement($('.walk p'),{delimiters:[{left:'$',right:'$',display:false}]});$('.back').disabled=!i;$('.next').textContent=i<d.steps.length-1?'Next':'Start over';if(s.run)s.run();set(s.set||{})};
  $('.back').onclick=()=>{go(i-1);onStep(i);if(!i)$('.next').focus()};$('.next').onclick=()=>{go((i+1)%d.steps.length);onStep(i)};
  stage.frame=(dt,t)=>d.frame?.(dt,t,p);go(Math.min(step,d.steps.length-1));
  const ro=new ResizeObserver(()=>d.plot&&show());ro.observe(live);
  return()=>{ro.disconnect();stage.dispose()}}
