import {lectures,extra26,guests,workbooks} from './lectures.js';import {define,symbols} from './glossary.js';
const app=document.getElementById('app'),crumbs=document.getElementById('crumbs');
const store={get(k,d){try{return JSON.parse(localStorage.getItem('cs285.'+k))??d}catch{return d}},set(k,v){try{localStorage.setItem('cs285.'+k,JSON.stringify(v))}catch{noSave()}}};
const noSave=()=>{if(!document.querySelector('.saveoff')){const p=document.createElement('p');p.className='saveoff';p.setAttribute('role','status');p.textContent='This browser is not letting the page save. Notes, answers and code will be gone when you close it.';document.querySelector('.top').after(p)}};
try{localStorage.setItem('cs285.test','1');localStorage.removeItem('cs285.test')}catch{noSave()}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]),md=s=>s.replace(/`([^`]+)`/g,'<code>$1</code>');
const math=el=>window.renderMathInElement&&renderMathInElement(el,{delimiters:[{left:'$',right:'$',display:false}],throwOnError:false});
const clock=s=>{s=Math.floor(s);const h=s/3600|0,m=(s%3600)/60|0;return(h?h+':'+String(m).padStart(2,'0'):m)+':'+String(s%60).padStart(2,'0')};
let clean=[],player=null,token=0;
const KEY='<p class="key"><i style="background:currentColor"></i>expert or training data<i style="background:#d7261e"></i>learned policy<i style="background:#ffd400"></i>goals and new data</p>';

// ---- video ----
let api=null;const ytApi=()=>api??=new Promise((ok,no)=>{if(window.YT?.Player)return ok();window.onYouTubeIframeAPIReady=ok;const s=document.createElement('script');s.src='https://www.youtube.com/iframe_api';s.onerror=()=>{api=null;no()};document.head.append(s)});
// Berkeley blocks embedding for every Spring 2026 recording, so those open on YouTube in their own window.
const blocked=new Set([...Object.values(extra26).map(v=>v[0]),'uHiD_k96OL8','ntncGdwDUiY']);let watchUrl=null;
const goTo=t=>{if(player?.seekTo){player.seekTo(t,true);player.playVideo()}else if(watchUrl)open(watchUrl+'&t='+Math.floor(t)+'s','cs285video')};
let saveAt=null;
function mountVideo(el,id,title,key){player=null;const at=store.get('time',{})[key]||0;clearInterval(saveAt);watchUrl='https://www.youtube.com/watch?v='+id;
  if(blocked.has(id)){el.innerHTML=`<a class="ext" href="${watchUrl}" target="cs285video" style="background-image:linear-gradient(#0009,#0009),url(https://i.ytimg.com/vi/${id}/hqdefault.jpg)"><b>Watch on YouTube</b><span>Berkeley does not allow this recording to play on other sites. Open it in a second window beside this page.</span></a>`;return}
  const f=document.createElement('iframe');f.src=`https://www.youtube.com/embed/${id}?enablejsapi=1&rel=0&playsinline=1${at>5?'&start='+at:''}&origin=${encodeURIComponent(location.origin)}`;f.title=title;f.allow='accelerometer; autoplay; encrypted-media; gyroscope; picture-in-picture; fullscreen';f.allowFullscreen=true;f.referrerPolicy='strict-origin-when-cross-origin';el.replaceChildren(f);player=null;const me=token;
  ytApi().then(()=>{if(me===token&&f.isConnected)new YT.Player(f,{events:{onReady:e=>{if(me!==token)return;player=e.target;saveAt=setInterval(()=>{const t=Math.floor(player?.getCurrentTime?.()||0);if(t>5&&t!==store.get('time',{})[key]){const a=store.get('time',{});a[key]=t;store.set('time',a)}},4000)}}})}).catch(()=>{})}

// ---- notes ----
function mountNotes(el,key,ext){let list=store.get('notes.'+key,[]);
  el.innerHTML=`<div class="row"><h3>My notes</h3><button class="chip copy">Copy all</button></div><form><input aria-label="New note" placeholder="${ext?'Start with a time: 42:10 flow matching':'Type a note. It saves with the video time.'}"><button class="btn">Add</button></form><div class="list"></div>`;
  const box=el.querySelector('.list');box.style.cssText='display:grid;gap:6px';
  const fresh=()=>list=store.get('notes.'+key,[]),put=()=>{list.sort((a,b)=>(a.t??-1)-(b.t??-1));store.set('notes.'+key,list);draw()};
  const draw=()=>{box.replaceChildren(...list.map((n,i)=>{const d=document.createElement('div');d.className='note';d.innerHTML=`<button class="chip" ${n.t==null?'disabled aria-label="No video time"':`aria-label="Jump video to ${clock(n.t)}"`}>${n.t==null?'–':clock(n.t)}</button><p contenteditable="plaintext-only"></p><button class="x" aria-label="Delete note">✕</button>`;const[t,p,x]=d.children;p.textContent=n.x;
    t.onclick=()=>goTo(n.t);const same=o=>o.t===n.t&&o.x===n.x;p.oninput=()=>{fresh();const o=list.find(same);n.x=p.textContent;o?o.x=n.x:list.push(n);store.set('notes.'+key,list)};x.onclick=()=>{fresh();const j=list.findIndex(same);if(j>=0)list.splice(j,1);put();const u=document.createElement('button');u.className='chip';u.textContent='Undo delete';u.onclick=()=>{fresh();list.push(n);put()};box.prepend(u)};return d}))};
  el.querySelector('form').onsubmit=e=>{e.preventDefault();const i=e.target.elements[0],x=i.value.trim();if(!x)return;fresh();const m=!player&&x.match(/^(?:(\d+):)?(\d+):(\d\d)\s+(.+)/);list.push(m?{t:(+m[1]||0)*3600+ +m[2]*60+ +m[3],x:m[4]}:{t:player?.getCurrentTime?Math.floor(player.getCurrentTime()):null,x});i.value='';put()};
  el.querySelector('.copy').onclick=async e=>{const b=e.currentTarget;try{await navigator.clipboard.writeText(list.map(n=>(n.t==null?'':clock(n.t)+'  ')+n.x).join('\n'));b.textContent='Copied'}catch{b.textContent='Copy failed'}setTimeout(()=>b.textContent='Copy all',1500)};draw();
  const sync=e=>{if(e.key==='cs285.notes.'+key&&!box.contains(document.activeElement)){fresh();draw()}};addEventListener('storage',sync);clean.push(()=>removeEventListener('storage',sync))}

// ---- questions ----
// Saved per question: f = right on the first try, p = options picked, d = solved, r = fixed later in review.
const hash=t=>{let h=0;for(const c of t)h=(h*31+c.charCodeAt(0))>>>0;return h},qid=(key,q)=>key+'.'+hash(q.q).toString(36);
const saved=id=>store.get('q',{})[id]??{},keep=(id,v)=>{const a=store.get('q',{});a[id]={...a[id],...v};store.set('q',a);progress()};
let progress=()=>{};
function order(q){let h=hash(q.q)||1;const a=q.o.map((_,i)=>i);for(let i=a.length-1;i>0;i--){h=Math.imul(h^h>>>13,1274126177)>>>0;const j=h%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function question(q,cls,id,review){const d=document.createElement('div');d.className=cls;d.setAttribute('role','group');d.innerHTML=`<p>${md(q.q)}</p>`;const s=review?{}:saved(id);let first=true;
  const result=(ok,more)=>{const v={...more};if(ok)v.d=1;if(review){if(first)v.r=ok?1:0}else if(saved(id).f==null)v.f=ok?1:0;first=false;keep(id,v)};
  if('num'in q){const f=document.createElement('form');f.className='num';f.innerHTML='<input inputmode="text" autocomplete="off" aria-label="Your answer" placeholder="Your answer"><button class="btn">Check</button><button type="button" class="btn">Show answer</button>';const fb=document.createElement('p');fb.className='fb';fb.setAttribute('role','status');
    const say=h=>{fb.innerHTML=h;math(fb)},right=()=>say(`<b class="y">Correct.</b> ${q.why}`);f.onsubmit=e=>{e.preventDefault();const v=parseFloat(f.elements[0].value.replace(/,/g,'').replace(/−/g,'-'));if(isNaN(v))return say('Type a number first.');const ok=Math.abs(v-q.num)<=q.tol+1e-9;result(ok,{v});ok?right():say('<b class="n">Not quite.</b> Try again, or show the answer.')};
    f.lastChild.onclick=()=>{result(false,{});say(`<b>${q.num.toLocaleString()}.</b> ${q.why}`)};d.append(f,fb);if(s.d){f.elements[0].value=s.v;right()}}
  else{const o=document.createElement('div');o.className='opts';const again=document.createElement('button');again.className='chip again';again.textContent='Try again';again.hidden=true;
    const mark=(b,i)=>{const[,ok,why]=q.o[i];if(b.dataset.on)return;b.dataset.on=1;b.classList.add(ok?'yes':'no');const w=document.createElement('p');w.className='why '+(ok?'yes':'no');w.innerHTML=`<b>${ok?'Correct.':'Not this one.'}</b> ${why}`;math(w);b.after(w);again.hidden=false};
    const bs=order(q).map(i=>{const b=document.createElement('button');b.className='opt';b.innerHTML=md(q.o[i][0]);b.onclick=()=>{if(b.dataset.on)return;mark(b,i);result(!!q.o[i][1],review?{}:{p:[...(saved(id).p||[]),i]})};o.append(b);return[b,i]});
    again.onclick=()=>{o.querySelectorAll('.why').forEach(w=>w.remove());bs.forEach(([b])=>{delete b.dataset.on;b.classList.remove('yes','no')});again.hidden=true;bs[0][0].focus()};
    if(s.p)for(const[b,i]of bs)if(s.p.includes(i))mark(b,i);const live=document.createElement('div');live.setAttribute('role','status');live.append(o,again);d.append(live)}
  return d}
const parts=W=>Object.keys(W).filter(k=>W[k].practice),asks=(l,W,k)=>[...W[k].practice,...W[k].job].map(q=>({q,id:qid(l.n+'-'+k,q),k}));
const tally=(l,W,k)=>{const a=asks(l,W,k),s=store.get('q',{});return{done:a.filter(x=>s[x.id]?.d).length,all:a.length,py:!!store.get('py',{})[l.n+'-'+k]}};

// ---- pages ----
function home(){document.title='CS285 workbook';crumbs.innerHTML='';const done=store.get('done',{}),last=store.get('last','l1-1'),n=l=>Object.keys(done).filter(k=>k.startsWith(l.n+'-')).length,of=l=>l.clips.length+(l.ex.length?1:0),was=lectures.find(l=>last.startsWith(`l${l.n}-`));
  app.innerHTML=`<div class="home"><h1>Learn CS285 by poking at it</h1><p class="lead">Play a lecture clip next to a synopsis, a 3D demo of its math, practice questions, robot-arm decisions and a Python exercise.</p>
  <div class="start"><div><h2>${was?`Lecture ${was.n}: ${was.title}`:'Pick up where you left off'}</h2><p>${was&&n(was)?`${n(was)} of ${of(was)} parts done.`:'Go in order, or jump to the lecture you need.'}</p></div><a class="btn" href="#${last}">${store.get('last')?'Keep going':'Start here'}</a></div>
  <h2>All lectures</h2>${lectures.map(l=>`<a class="lec" href="#l${l.n}-1"><span>${l.n}</span><b>${l.title}</b><span class="${workbooks[l.n]?'ready':''}">${n(l)?`${n(l)} of ${of(l)} parts done`:l.clips.length+' clips'+(workbooks[l.n]?'':', page not written yet')}</span></a>`).join('')}
  <h2 style="margin-top:44px">Guest lectures</h2>${guests.map((g,i)=>`<a class="lec" href="#lg${i+1}-1"><span></span><b>${g[1]}</b><span>${g[2]}</span></a>`).join('')}
  <p class="src" style="margin-top:28px">Lectures by Sergey Levine and guests, UC Berkeley, played from YouTube. Lecture 3 (PyTorch tutorial) is not in the Fall 2023 playlist. This is an unofficial study aid. Your notes, code and progress are saved in this browser only.</p></div>`}

function drawTabs(l,W,tabs,part){const done=store.get('done',{});crumbs.innerHTML=tabs.map(([p,t])=>{const c=W?.[p]?.practice&&tally(l,W,p),n=c?c.done+c.py:0;return`<a href="#l${l.n}-${p}" ${p===part?'aria-current="page"':''} class="${done[l.n+'-'+p]?'done':''}">${t}${c&&n?` <small aria-label="${n} of ${c.all+1} tasks done">${n}/${c.all+1}</small>`:''}</a>`}).join('');crumbs.querySelector('[aria-current]')?.scrollIntoView({block:'nearest',inline:'center'})}

// If one piece fails to load, say so in its place and keep the rest of the page.
async function piece(el,name,f){const me=token;try{const stop=await f();me===token?clean.push(stop):stop()}catch(e){console.error(e);if(el?.isConnected)el.innerHTML=`<p class="soon">The ${name} did not load (${esc(e.message)}). Refresh to try again. The rest of the page still works.</p>`}}

async function lesson(l,part){
  const load=workbooks[l.n],W=load?(await load()).default:null,ex=l.ex.filter(n=>extra26[n]);
  const tabs=[...l.clips.map((_,i)=>[String(i+1),l.guest?'Talk':'Clip '+(i+1)]),...(W?.x?Object.keys(W).filter(k=>k[0]==='x').map(k=>[k,W[k].tab??'2026 extra']):ex.map(n=>['s'+n,'2026: '+n])),...(W?.review?[['r','Review']]:[])];
  if(part==='r'&&W?.review)return review(l,W,tabs);
  if(!tabs.some(t=>t[0]===part))part='1';const c=W?.[part],id=c?.video??(part[0]==='s'?extra26[part.slice(1)][0]:l.clips[part-1][0]),len=/^\d/.test(part)?l.clips[part-1][1]:'';
  const done=store.get('done',{}),key=l.n+'-'+part,title=c?.title??(l.guest?l.title:part[0]==='s'?extra26[part.slice(1)][1]:l.title+', part '+part);document.title=title+' · CS285 workbook';
  drawTabs(l,W,tabs,part);
  const nx=tabs[tabs.findIndex(t=>t[0]===part)+1];
  app.innerHTML=`<div class="lesson"><aside class="watch"><div class="video"></div><div class="jumps"><span class="vn">${c?.videoNote??(len?`Clip length ${len}.`:'')}${part[0]==='x'&&ex.length>1?` All 2026 recordings on this: ${ex.map(n=>`<a href="https://www.youtube.com/watch?v=${extra26[n][0]}" target="cs285video">Lecture ${n}</a>`).join(', ')}.`:''}</span> ${c?'<button class="chip wd">Larger video</button><button class="chip" data-go="demo">3D demo</button><button class="chip" data-go="depth">In depth</button><button class="chip" data-go="practice">Practice</button><button class="chip" data-go="job">On the job</button><button class="chip" data-go="code">Python</button>':'<button class="chip wd">Larger video</button>'} <a class="ytl" href="https://www.youtube.com/watch?v=${id}" target="cs285video">Open on YouTube</a></div><div class="notes"></div></aside>
  <article class="study"><p class="kicker">${l.guest?'Guest lecture':`Lecture ${l.n}: ${l.title}`}</p><h1>${title}</h1>${c?`<p class="quick">${c.quick}</p>
   <section id="demo"><h2>${c.demoTitle}</h2><div class="dm"></div>${KEY}</section>
   <section><div class="decode"><h2>Read the equation</h2><div class="eq"></div><dl>${c.decode.terms.map(t=>`<dt>$${t[0]}$</dt><dd>${t[1]}</dd>`).join('')}</dl></div>
   <details class="topic sym"><summary>What the symbols mean</summary><div><dl>${[...(W.symbols??[]),...symbols].map(t=>`<dt>$${t[0]}$</dt><dd>${t[1]}</dd>`).join('')}</dl></div></details></section>
   ${c.demo2?`<section><h2>${c.demo2Title}</h2><div class="dm2"></div></section>`:''}
   <section id="depth"><h2>In depth</h2>${c.topics.map((t,i)=>`<details class="topic" ${i<2?'open':''}><summary>${t[0]}</summary><div>${t[2]?`<button class="chip at" data-at="${t[2]}">Watch from ${clock(t[2])}</button>`:''}${t[1]}</div></details>`).join('')}
   <p class="src">${c.source??'Written from the official slides, not from a transcript:'} <a href="${c.slides[0]}" target="_blank" rel="noopener">${c.slides[1]}</a>.</p></section>
   <section id="practice"><h2>Practice</h2></section>
   <section id="job"><h2>On the job: robot arms</h2></section>
   <section id="code"><h2>${c.lab.title}</h2><p>${md(c.lab.task)}</p><div class="lb"></div></section>`
   :`<div class="soon"><p><b>This lecture does not have its workbook page yet.</b></p><p style="margin:0">The clip, your timed notes and the Python editor work now. The synopsis, 3D demo, practice and robot-arm questions are still being written.</p></div><section id="code"><h2>Python scratchpad</h2><div class="lb"></div></section>`}
   ${c?'<p class="tally" role="status"></p>':''}<div class="finish"><button class="btn go fin"></button>${nx?`<a class="btn" href="#l${l.n}-${nx[0]}">Next: ${nx[1]}</a>`:'<a class="btn" href="#home">All lectures</a>'}</div></article></div>`;
  const $=s=>app.querySelector(s);mountVideo($('.video'),id,title,key);store.set('last',`l${l.n}-${part}`);
  const wd=$('.wd'),wide=on=>{document.body.classList.toggle('wide',on);wd.textContent=on?'Smaller video':'Larger video'};wide(store.get('wide',false));wd.onclick=()=>{const on=!document.body.classList.contains('wide');store.set('wide',on);wide(on)};mountNotes($('.notes'),key,blocked.has(id));
  app.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>document.getElementById(b.dataset.go).scrollIntoView({behavior:'smooth'}));
  if(c){window.katex?.render(c.decode.tex,$('.decode .eq'),{displayMode:false,throwOnError:false});math($('.study'));app.querySelectorAll('#depth .topic>div,.quick').forEach(e=>define(e,W.terms));app.querySelectorAll('[data-at]').forEach(b=>b.onclick=()=>goTo(+b.dataset.at));
    c.practice.forEach(q=>$('#practice').append(question(q,'q',qid(key,q))));c.job.forEach(q=>$('#job').append(question(q,'job',qid(key,q))));math($('#practice'));math($('#job'));
    progress=()=>{const t=tally(l,W,part);$('.tally').textContent=`${t.done} of ${t.all} questions right. Python exercise ${t.py?'passed':'not passed yet'}.`;drawTabs(l,W,tabs,part)};progress();
    $('.lb').addEventListener('pass',()=>{const a=store.get('py',{});a[key]=1;store.set('py',a);progress()});
    const at=n=>({step:store.get('step',{})[key+n]||0,onStep:i=>{const a=store.get('step',{});a[key+n]=i;store.set('step',a)}});
    await piece($('.dm'),'3D demo',async()=>(await import('./demo.js')).mountDemo($('.dm'),(await c.demo()).default,at('')));if(c.demo2)await piece($('.dm2'),'3D demo',async()=>(await import('./demo.js')).mountDemo($('.dm2'),(await c.demo2()).default,at('b')));
    await piece($('.lb'),'Python editor',async()=>(await import('./lab.js')).mountLab($('.lb'),{...c.lab,key:'cs285.code.'+key}));
    const io=new IntersectionObserver(es=>{es.forEach(e=>e.target.dataset.in=e.isIntersecting?1:'');document.body.classList.toggle('in-demo',[...app.querySelectorAll('.demo')].some(e=>e.dataset.in))},{rootMargin:'-35% 0px -35% 0px'});app.querySelectorAll('.demo').forEach(e=>io.observe(e));clean.push(()=>{io.disconnect();document.body.classList.remove('in-demo')})}
  else await piece($('.lb'),'Python editor',async()=>(await import('./lab.js')).mountLab($('.lb'),{starter:'import numpy as np\n\nprint("hello", np.arange(3))\n',key:'cs285.code.'+key}));
  const fin=$('.fin'),lab=()=>{const on=!!done[key];fin.textContent=on?'Marked as done ✓':'Mark this part as done';fin.setAttribute('aria-pressed',on)};
  fin.onclick=()=>{done[key]?delete done[key]:done[key]=1;store.set('done',done);lab();drawTabs(l,W,tabs,part)};lab()}

// Missed questions first, then a mix of everything, with no hint about which clip they come from.
function review(l,W,tabs){document.title=`Review lecture ${l.n} · CS285 workbook`;drawTabs(l,W,tabs,'r');const all=parts(W).flatMap(k=>asks(l,W,k)),name=k=>tabs.find(t=>t[0]===k)[1];
  app.innerHTML=`<div class="home rev"><p class="kicker">Lecture ${l.n}: ${l.title}</p><h1>Review</h1><section><h2>Mixed quiz</h2><p class="st"></p><div class="qs"></div><button class="btn go more">Give me 6 more</button></section>
   <section><h2>${W.review.title??'What went wrong, and what to try first'}</h2><div class="tw"><table><thead><tr>${(W.review.head??['What you see on the arm','Likely cause','First thing to try']).map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${W.review.aid.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div></section>
   <section><h2>The whole lecture on one page</h2>${parts(W).map(k=>`<div class="recap"><h3><a href="#l${l.n}-${k}">${name(k)}: ${W[k].title}</a></h3><p>${W[k].quick}</p><div class="eq" data-k="${k}"></div></div>`).join('')}</section></div>`;
  const $=s=>app.querySelector(s),seen=new Set();math(app);app.querySelectorAll('.recap .eq').forEach(e=>katex.render(W[e.dataset.k].decode.tex,e,{throwOnError:false}));
  const status=()=>{const s=store.get('q',{}),m=all.filter(x=>s[x.id]?.f===0&&!s[x.id].r).length,n=all.filter(x=>s[x.id]?.d).length;$('.st').textContent=n||m?`You have solved ${n} of ${all.length} questions. ${m?`${m} you missed the first time come up first.`:'None left that you missed.'}`:'Six questions from the whole lecture, in random order.';return s};
  const deal=()=>{const s=status(),rank=x=>s[x.id]?.f===0&&!s[x.id].r?0:s[x.id]?.d?2:1;if(all.every(x=>seen.has(x.id)))seen.clear();const pick=all.filter(x=>!seen.has(x.id)).map(x=>[rank(x)+Math.random()*.9,x]).sort((a,b)=>a[0]-b[0]).slice(0,6);
    $('.qs').replaceChildren(...pick.map(([,x])=>{seen.add(x.id);const e=question(x.q,'q',x.id,true);math(e);const a=document.createElement('a');a.className='src';a.href=`#l${l.n}-${x.k}`;a.textContent='From '+name(x.k);a.hidden=true;e.append(a);e.addEventListener('click',()=>{if(e.querySelector('.why,.fb b'))a.hidden=false});return e}))};
  progress=()=>{status();drawTabs(l,W,tabs,'r')};deal();$('.more').onclick=()=>{deal();$('.st').scrollIntoView({block:'center'})}}

const talk=n=>{const g=n[0]==='g'&&guests[n.slice(1)-1];return g&&{n,guest:true,title:g[1],clips:[[g[0],g[2]]],ex:[]}};

async function route(){token++;clean.forEach(f=>f());clean=[];player=null;progress=()=>{};const h=location.hash.slice(1).replace(/^g(\d)$/,'lg$1-1'),m=h.match(/^l(g?\d+)-(\w+)$/),l=m&&(lectures.find(x=>x.n==m[1])??talk(m[1]));scrollTo(0,0);
  try{if(l)await lesson(l,m[2]);else home()}catch(e){console.error(e);app.innerHTML=`<p class="boot">This page failed to load: ${esc(e.message)}. Refresh to try again.</p>`}}
addEventListener('hashchange',route);route();
