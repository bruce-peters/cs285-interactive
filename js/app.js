import {lectures,extra26,guests,workbooks} from './lectures.js';import {mountDemo} from './demo.js';import {mountLab} from './lab.js';
const app=document.getElementById('app'),crumbs=document.getElementById('crumbs');
const store={get(k,d){try{return JSON.parse(localStorage.getItem('cs285.'+k))??d}catch{return d}},set(k,v){try{localStorage.setItem('cs285.'+k,JSON.stringify(v))}catch{}}};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]),md=s=>s.replace(/`([^`]+)`/g,'<code>$1</code>');
const math=el=>renderMathInElement(el,{delimiters:[{left:'$',right:'$',display:false}],throwOnError:false});
const clock=s=>{s=Math.floor(s);const h=s/3600|0,m=(s%3600)/60|0;return(h?h+':'+String(m).padStart(2,'0'):m)+':'+String(s%60).padStart(2,'0')};
let clean=[],player=null,token=0;

// ---- video ----
let api=null;const ytApi=()=>api??=new Promise((ok,no)=>{if(window.YT?.Player)return ok();window.onYouTubeIframeAPIReady=ok;const s=document.createElement('script');s.src='https://www.youtube.com/iframe_api';s.onerror=()=>{api=null;no()};document.head.append(s)});
// Berkeley blocks embedding for every Spring 2026 recording, so those open on YouTube in their own window.
const blocked=new Set([...Object.values(extra26).map(v=>v[0]),'uHiD_k96OL8','ntncGdwDUiY']);let watchUrl=null;
const goTo=t=>{if(player?.seekTo){player.seekTo(t,true);player.playVideo()}else if(watchUrl)open(watchUrl+'&t='+Math.floor(t)+'s','cs285video')};
function mountVideo(el,id,title){player=null;watchUrl='https://www.youtube.com/watch?v='+id;
  if(blocked.has(id)){el.innerHTML=`<a class="ext" href="${watchUrl}" target="cs285video" style="background-image:linear-gradient(#0009,#0009),url(https://i.ytimg.com/vi/${id}/hqdefault.jpg)"><b>Watch on YouTube</b><span>Berkeley does not allow this recording to play on other sites. Open it in a second window beside this page.</span></a>`;return}
  const f=document.createElement('iframe');f.src=`https://www.youtube.com/embed/${id}?enablejsapi=1&rel=0&playsinline=1&origin=${encodeURIComponent(location.origin)}`;f.title=title;f.allow='accelerometer; autoplay; encrypted-media; gyroscope; picture-in-picture; fullscreen';f.allowFullscreen=true;f.referrerPolicy='strict-origin-when-cross-origin';el.replaceChildren(f);player=null;const me=token;
  ytApi().then(()=>{if(me===token&&f.isConnected)new YT.Player(f,{events:{onReady:e=>{if(me===token)player=e.target}}})}).catch(()=>{})}

// ---- notes ----
function mountNotes(el,key,ext){let list=store.get('notes.'+key,[]);
  el.innerHTML=`<div class="row"><h3>My notes</h3><button class="chip copy">Copy all</button></div><form><input aria-label="New note" placeholder="${ext?'Start with a time: 42:10 flow matching':'Type a note. It saves with the video time.'}"><button class="btn">Add</button></form><div class="list"></div>`;
  const box=el.querySelector('.list');box.style.cssText='display:grid;gap:6px';
  const draw=()=>{box.replaceChildren(...list.map((n,i)=>{const d=document.createElement('div');d.className='note';d.innerHTML=`<button class="chip" aria-label="Jump video to ${clock(n.t)}">${clock(n.t)}</button><p contenteditable="plaintext-only"></p><button class="x" aria-label="Delete note">✕</button>`;const[t,p,x]=d.children;p.textContent=n.x;
    t.onclick=()=>goTo(n.t);p.oninput=()=>{n.x=p.textContent;store.set('notes.'+key,list)};x.onclick=()=>{list.splice(i,1);store.set('notes.'+key,list);draw()};return d}))};
  el.querySelector('form').onsubmit=e=>{e.preventDefault();const i=e.target.elements[0],x=i.value.trim();if(!x)return;const m=!player&&x.match(/^(?:(\d+):)?(\d+):(\d\d)\s+(.+)/);list.push(m?{t:(+m[1]||0)*3600+ +m[2]*60+ +m[3],x:m[4]}:{t:player?.getCurrentTime?.()||0,x});list.sort((a,b)=>a.t-b.t);store.set('notes.'+key,list);i.value='';draw()};
  el.querySelector('.copy').onclick=async e=>{const b=e.currentTarget;try{await navigator.clipboard.writeText(list.map(n=>clock(n.t)+'  '+n.x).join('\n'));b.textContent='Copied'}catch{b.textContent='Copy failed'}setTimeout(()=>b.textContent='Copy all',1500)};draw()}

// ---- questions ----
function question(q,cls){const d=document.createElement('div');d.className=cls;d.innerHTML=`<p>${md(q.q)}</p>`;
  if('num'in q){const f=document.createElement('form');f.className='num';f.innerHTML='<input inputmode="decimal" autocomplete="off" aria-label="Your answer" placeholder="Your answer"><button class="btn">Check</button><button type="button" class="btn">Show answer</button>';const fb=document.createElement('p');fb.className='fb';fb.setAttribute('role','status');
    const say=h=>{fb.innerHTML=h;math(fb)};f.onsubmit=e=>{e.preventDefault();const v=parseFloat(f.elements[0].value.replace(/,/g,''));if(isNaN(v))return say('Type a number first.');say(Math.abs(v-q.num)<=q.tol+1e-9?`<b class="y">Correct.</b> ${q.why}`:'<b class="n">Not quite.</b> Try again, or show the answer.')};
    f.lastChild.onclick=()=>say(`<b>${q.num.toLocaleString()}.</b> ${q.why}`);d.append(f,fb)}
  else{const o=document.createElement('div');o.className='opts';let h=0;for(const c of q.q)h=(h*31+c.charCodeAt(0))>>>0;const n=q.o.length,ord=q.o.map((_,i)=>(i+h)%n);
    for(const i of ord){const[t,ok,why]=q.o[i],b=document.createElement('button');b.className='opt';b.innerHTML=md(t);b.onclick=()=>{if(b.dataset.on)return;b.dataset.on=1;b.classList.add(ok?'yes':'no');b.insertAdjacentHTML('beforeend',`<small><b>${ok?'Correct.':'Not this one.'}</b> ${why}</small>`);math(b)};o.append(b)}d.append(o)}
  return d}

// ---- pages ----
function home(){document.title='CS285 workbook';crumbs.innerHTML='';const done=store.get('done',{}),n=Object.keys(done).filter(k=>k.startsWith('2-')).length;
  app.innerHTML=`<div class="home"><h1>Learn CS285 by poking at it</h1><p class="lead">Play a lecture clip next to a synopsis, a 3D demo of its math, practice questions, robot-arm decisions and a Python exercise.</p>
  <div class="start"><div><h2>Lecture 2: imitation learning and DAgger</h2><p>${n?`${n} of 6 parts done.`:'The first full lecture. Five clips, plus the 2026 update on flow matching.'}</p></div><a class="btn" href="#l2-1">${n?'Keep going':'Start here'}</a></div>
  <h2>All lectures</h2>${lectures.map(l=>`<a class="lec" href="#l${l.n}-1"><span>${l.n}</span><b>${l.title}</b><span class="${workbooks[l.n]?'ready':''}">${workbooks[l.n]?'Full workbook':l.clips.length+' clips, notes and Python'}</span></a>`).join('')}
  <h2 style="margin-top:44px">Guest lectures</h2>${guests.map((g,i)=>`<a class="lec" href="#g${i+1}"><span></span><b>${g[1]}</b><span>${g[2]}</span></a>`).join('')}
  <p class="src" style="margin-top:28px">Lectures by Sergey Levine and guests, UC Berkeley, played from YouTube. Lecture 3 (PyTorch tutorial) is not in the Fall 2023 playlist. This is an unofficial study aid. Your notes, code and progress are saved in this browser only.</p></div>`}

async function lesson(l,part){
  const load=workbooks[l.n],W=load?(await load()).default:null,ex=l.ex.filter(n=>extra26[n]);
  const tabs=[...l.clips.map((_,i)=>[String(i+1),'Clip '+(i+1)]),...(W?.x?[['x','2026 extra']]:W?[]:ex.map(n=>['s'+n,'2026: '+n]))];
  if(!tabs.some(t=>t[0]===part))part='1';const c=W?.[part],id=c?.video??(part[0]==='s'?extra26[part.slice(1)][0]:l.clips[part-1][0]),len=/^\d/.test(part)?l.clips[part-1][1]:'';
  const done=store.get('done',{}),key=l.n+'-'+part,title=c?.title??(part[0]==='s'?extra26[part.slice(1)][1]:l.title+', part '+part);document.title=title+' · CS285 workbook';
  crumbs.innerHTML=tabs.map(([p,t])=>`<a href="#l${l.n}-${p}" ${p===part?'aria-current="page"':''} class="${done[l.n+'-'+p]?'done':''}">${t}</a>`).join('');
  const nx=tabs[tabs.findIndex(t=>t[0]===part)+1];
  app.innerHTML=`<div class="lesson"><aside class="watch"><div class="video"></div><div class="jumps">${c?.videoNote??(len?`Clip length ${len}.`:'')} ${c?'<button class="chip" data-go="demo">3D demo</button><button class="chip" data-go="practice">Practice</button><button class="chip" data-go="job">On the job</button><button class="chip" data-go="code">Python</button>':''}</div><div class="notes"></div></aside>
  <article class="study"><p class="kicker">Lecture ${l.n}: ${l.title}</p><h1>${title}</h1>${c?`<p class="quick">${c.quick}</p>
   <section><h2>In depth</h2>${c.topics.map((t,i)=>`<details class="topic" ${i<2?'open':''}><summary>${t[0]}</summary><div>${t[1]}</div></details>`).join('')}
   <div class="decode"><h3>Read the equation</h3><div class="eq"></div><dl>${c.decode.terms.map(t=>`<dt>$${t[0]}$</dt><dd>${t[1]}</dd>`).join('')}</dl></div>
   <p class="src">Written from the official slides, not from a transcript: <a href="${c.slides[0]}" target="_blank" rel="noopener">${c.slides[1]}</a>.</p></section>
   <section id="demo"><h2>${c.demoTitle}</h2><div class="dm"></div><p class="key"><i style="background:currentColor"></i>expert or training data<i style="background:#d7261e"></i>learned policy<i style="background:#ffd400"></i>robot, goals and new data</p></section>
   <section id="practice"><h2>Practice</h2></section>
   <section id="job"><h2>On the job: robot arms</h2></section>
   <section id="code"><h2>${c.lab.title}</h2><p>${md(c.lab.task)}</p><div class="lb"></div></section>`
   :`<div class="soon"><p><b>This lecture does not have its workbook page yet.</b></p><p style="margin:0">The clip, your timed notes and the Python editor work now. The synopsis, 3D demo, practice and robot-arm questions are only written for <a href="#l2-1">Lecture 2</a> so far.</p></div><section id="code"><h2>Python scratchpad</h2><div class="lb"></div></section>`}
   <div class="finish"><button class="btn go fin"></button>${nx?`<a class="btn" href="#l${l.n}-${nx[0]}">Next: ${nx[1]}</a>`:'<a class="btn" href="#home">All lectures</a>'}</div></article></div>`;
  const $=s=>app.querySelector(s);mountVideo($('.video'),id,title);mountNotes($('.notes'),key,blocked.has(id));
  app.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>document.getElementById(b.dataset.go).scrollIntoView({behavior:'smooth'}));
  if(c){katex.render(c.decode.tex,$('.decode .eq'),{displayMode:false,throwOnError:false});math($('.study'));
    c.practice.forEach(q=>$('#practice').append(question(q,'q')));c.job.forEach(q=>$('#job').append(question(q,'job')));math($('#practice'));math($('#job'));
    clean.push(mountDemo($('.dm'),c.demo),mountLab($('.lb'),{...c.lab,key:'cs285.code.'+key}))}
  else clean.push(mountLab($('.lb'),{starter:'import numpy as np\n\nprint("hello", np.arange(3))\n',key:'cs285.code.scratch'}));
  const fin=$('.fin'),lab=()=>{const on=!!done[key];fin.textContent=on?'Marked as done ✓':'Mark this part as done';fin.setAttribute('aria-pressed',on);crumbs.querySelector('[aria-current]').classList.toggle('done',on)};
  fin.onclick=()=>{done[key]?delete done[key]:done[key]=1;store.set('done',done);lab()};lab()}

function guest(i){const g=guests[i-1];crumbs.innerHTML='';document.title=g[1];app.innerHTML=`<div class="lesson"><aside class="watch"><div class="video"></div></aside><article class="study"><p class="kicker">Guest lecture, ${g[2]}</p><h1>${g[1]}</h1><div class="notes" style="margin-top:24px;padding:0"></div></article></div>`;mountVideo(app.querySelector('.video'),g[0],g[1]);mountNotes(app.querySelector('.notes'),'g'+i,blocked.has(g[0]))}

async function route(){token++;clean.forEach(f=>f());clean=[];player=null;const h=location.hash.slice(1),m=h.match(/^l(\d+)-(\w+)$/),g=h.match(/^g(\d)$/),l=m&&lectures.find(x=>x.n==m[1]);scrollTo(0,0);
  try{if(l)await lesson(l,m[2]);else if(g&&guests[g[1]-1])guest(+g[1]);else home()}catch(e){console.error(e);app.innerHTML=`<p class="boot">This page failed to load: ${esc(e.message)}. Refresh to try again.</p>`}}
addEventListener('hashchange',route);route();
