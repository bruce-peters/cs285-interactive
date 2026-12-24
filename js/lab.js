// Python editor. One worker is shared by the page and restarted when the user presses Stop.
import{assist,loadVim}from'./assist.js';import{mountDocs}from'./docs.js';
let worker=null,handler=()=>{},up=false,busy=false;
const boot=()=>{up=false;worker=new Worker('js/py-worker.js');worker.onerror=e=>handler({k:'fatal',d:e.message||'Python could not start'});worker.onmessage=e=>{if(e.data.k==='ready')up=true;handler(e.data)}};
export function mountLab(el,{starter,check,key,solution,hint,after}){
  let saved=null;try{saved=localStorage.getItem(key)}catch{}
  el.classList.add('lab');el.innerHTML=`<div class="ed"></div><p class="tip"></p><div class="bar"><button class="btn go run">Run</button><button class="btn stop" disabled>Stop</button>${hint?'<button class="btn hint">Hint</button>':''}${solution?'<button class="btn sol">Show solution</button>':''}<button class="btn reset">Reset code</button><span class="st" role="status"></span><button class="btn vim" aria-pressed="false">Vim keys</button></div>
   <div class="tabs" role="tablist" aria-label="Output and docs"><button role="tab" id="t-out" aria-controls="p-out">Output</button><button role="tab" id="t-docs" aria-controls="p-docs">Docs</button></div>
   <div class="po" role="tabpanel" id="p-out" aria-labelledby="t-out"><p class="none">Press Run to see what your code prints.</p><pre class="out help" hidden></pre><pre class="out main" hidden></pre><div class="pics"></div><div class="stage" hidden></div></div><div class="pd" role="tabpanel" id="p-docs" aria-labelledby="t-docs"></div>`;
  const $=s=>el.querySelector(s),out=$('.main'),help=$('.help'),st=$('.st');let view=null,lines,arm,mine=null;
  const cm=CodeMirror($('.ed'),{value:saved??starter,mode:'python',lineNumbers:true,indentUnit:4,viewportMargin:Infinity,
    // In Vim's normal mode Tab moves on to the next button, so nobody gets stuck in the editor.
    extraKeys:{Tab:c=>!as.typing()?CodeMirror.Pass:c.somethingSelected()?c.indentSelection('add'):c.replaceSelection('    '),'Shift-Tab':c=>as.typing()?c.indentSelection('subtract'):CodeMirror.Pass,'Ctrl-Enter':()=>run(),'Cmd-Enter':()=>run(),
      Esc:c=>{const had=as.escape();if(as.isVim())return CodeMirror.Pass;if(!had)c.getInputField().blur()},'Ctrl-Space':()=>as.suggest(),'Shift-Ctrl-Space':()=>as.hint(),F1:()=>look()}});
  const full=solution?solution.reduce((s,[a,b])=>s.replace(a,()=>b),starter):starter,D=mountDocs($('.pd'),{starter,full,code:()=>cm.getValue()});
  const show=n=>{const d=n==='docs';$('.po').hidden=d;$('.pd').hidden=!d;for(const[t,on]of[[$('#t-out'),!d],[$('#t-docs'),d]]){t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1}if(d)D.refresh()};
  $('#t-out').onclick=()=>show('out');$('#t-docs').onclick=()=>show('docs');$('.tabs').onkeydown=e=>{if(/^Arrow(Left|Right)$/.test(e.key)){const d=$('.pd').hidden;show(d?'docs':'out');$(d?'#t-docs':'#t-out').focus()}};show('docs');$('.pd').onkeydown=e=>{if(e.key==='Escape')cm.focus()};
  const openDocs=k=>{show('docs');D.open(k);const r=$('.tabs').getBoundingClientRect();if(r.top<60||r.bottom+160>innerHeight)$('.tabs').scrollIntoView({block:'center'})},look=()=>{const h=as.here();if(!h)return;if(typeof h.e==='string')openDocs(h.e);else if(h.e)st.textContent=`${h.word} is defined in your code.`;else openDocs(h.word)};
  const as=assist(cm,{openDocs});
  // Vim keys, remembered in this browser.
  const VIM='cs285.vim',vb=$('.vim'),tip=$('.tip'),mode=(m='normal')=>{vb.textContent='Vim: '+m},vimOn=on=>{cm.setOption('keyMap',on?'vim':'default');cm.setOption('showCursorWhenSelecting',on);el.classList.toggle('vi',on);vb.setAttribute('aria-pressed',on);on?mode():vb.textContent='Vim keys';
    tip.innerHTML=on?'<b>K</b> explains the name at the cursor, <b>:run</b> or Ctrl+Enter runs your code. To leave the editor, press Esc, then Tab.':matchMedia('(hover:none)').matches?'Suggestions open as you type. Tap one to use it.':'Suggestions open as you type, and Tab accepts one. <b>F1</b> explains the name at the cursor. To leave the editor, press Esc, then Tab.'};
  const setVim=async on=>{if(on){vb.textContent='Loading…';try{await loadVim()}catch(e){vimOn(false);st.textContent='Vim keys did not load. Check your connection and try again.';return}if(!el.isConnected)return}vimOn(on)};
  cm.on('vim-mode-change',e=>mode(e.mode==='visual'&&e.subMode?`visual ${e.subMode.replace('wise','')}`:e.mode));cm.state.lab={run:()=>run(),docs:()=>look(),save:()=>{st.textContent='Saved in this browser.'}};
  vb.onclick=async()=>{const on=!as.isVim();try{on?localStorage.setItem(VIM,'1'):localStorage.removeItem(VIM)}catch{}await setVim(on);cm.focus()};
  vimOn(false);try{if(localStorage.getItem(VIM))setVim(true)}catch{}
  cm.getInputField().setAttribute('aria-label','Python code. Press Escape to leave the editor.');
  cm.on('change',()=>{try{cm.getValue()===starter?localStorage.removeItem(key):localStorage.setItem(key,cm.getValue())}catch{}});
  const add=(s,c)=>{$('.none').hidden=true;out.hidden=false;const n=document.createElement('span');if(c)n.className=c;n.textContent=s+'\n';out.append(n);out.scrollTop=1e9};
  const tell=(s,c,fresh)=>{show('out');$('.none').hidden=true;help.hidden=false;if(fresh)help.textContent='';const n=document.createElement('span');if(c)n.className=c;n.textContent=s+'\n';help.append(n)};
  const idle=m=>{busy=false;$('.run').disabled=false;$('.stop').disabled=true;st.textContent=m||''};
  async function draw(ds){const s=$('.stage');let S;try{S=await import('./stage.js')}catch{return}if(!s.isConnected)return;const{Stage,Arm,C}=S;s.hidden=false;if(!view){try{view=new Stage(s,{eye:[2.4,5.8,6.4],look:[0,.8,-.6]})}catch{s.hidden=true;return}view.table();arm=new Arm(view);arm.holdGlue();lines=view.group();view.frame=dt=>arm.drive(dt)}
    lines.wipe();const col={red:C.red,black:C.ink,yellow:C.yellow,grey:C.grey};ds.forEach((d,i)=>view.line(d.p.map(p=>[p[0],.02+i*.012,p[1]]),{color:col[d.c]??C.red,width:4,parent:lines}));arm.play((ds.filter(d=>d.c==='red').at(-1)??ds.at(-1)).p.map(p=>[p[0],.03,p[1]]))}
  function run(){if(busy)return;busy=true;show('out');$('.none').hidden=true;out.textContent='';out.hidden=false;$('.pics').textContent='';$('.run').disabled=true;$('.stop').disabled=false;if(!worker)boot();st.textContent=up?'Running…':'Starting Python. The first run downloads it and can take a while…';
    handler=mine=({k,d})=>{if(k==='out')add(d);else if(k==='status')st.textContent=d;else if(k==='fatal'){add('Python could not start: '+d+'\nCheck your connection, then press Run again.','e');worker?.terminate();worker=null;idle()}
      else if(k==='done'){d.figs.forEach(b=>{const i=new Image();i.alt='Plot from your code';i.src='data:image/png;base64,'+b;$('.pics').append(i)});if(d.draws.length)draw(d.draws);
        if(!d.ok)add(d.err,'e');else if(d.pass===false)add('\nNot passing yet. '+d.err,'e');else if(d.pass){add('\n✓ Correct.','p');if(after){const a=document.createElement('span');a.textContent=after.replace(/`/g,'');window.renderMathInElement?.(a,{delimiters:[{left:'$',right:'$',display:false}],throwOnError:false});out.append(a)}el.dispatchEvent(new CustomEvent('pass',{bubbles:true}))}idle(d.pass?'Passed':d.ok?'Finished':'Error')}};
    worker.postMessage({code:cm.getValue(),check})}
  $('.run').onclick=run;$('.stop').onclick=()=>{worker?.terminate();worker=null;add('Stopped.','e');idle()};
  let sure=0;$('.reset').onclick=e=>{const b=e.currentTarget;if(!sure){sure=1;b.textContent='Erase my code?';setTimeout(()=>{sure=0;b.textContent='Reset code'},3000)}else{sure=0;b.textContent='Reset code';cm.setValue(starter)}};
  let hn=0;if(hint)$('.hint').onclick=e=>{tell(`Hint ${hn+1} of ${hint.length}: ${hint[hn]}`,'',!hn);hn=(hn+1)%hint.length;e.currentTarget.textContent=hn?'Next hint':'Hint'};
  if(solution)$('.sol').onclick=()=>{let s=starter;for(const[a,b]of solution)s=s.replace(a,()=>b);tell('Solution, for comparison with yours. Your code above has not been changed.\n','',true);
    const i=[...s.matchAll(/^def .*$/gm)],changed=solution[0][1].trim().split('\n')[0],at=s.indexOf(changed),d=i.filter(m=>m.index<at).at(-1),nl=s.indexOf('\n',d.index)+1,end=s.slice(nl).search(/^\S/m);tell(s.slice(d.index,end<0?undefined:nl+end).trimEnd())};
  setTimeout(()=>cm.refresh(),50);
  return()=>{if(busy&&handler===mine){worker?.terminate();worker=null;busy=false}handler=()=>{};as.dispose();view?.dispose()}}
