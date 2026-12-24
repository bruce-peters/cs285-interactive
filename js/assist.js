// Autocomplete, argument hints, hover help and Vim keys for the Python editor.
import * as H from './pyhelp.js';
let data=null;export const docs=()=>data??=fetch('js/content/pydocs.json').then(r=>{if(!r.ok)throw Error('the reference did not load');return r.json()}).catch(e=>{data=null;throw e});
export const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]);
const NAMES={ndarray:'NumPy array',Generator:'random number generator',list:'list',dict:'dictionary',str:'text',set:'set'};

// The Vim files are big, so they load only when somebody turns Vim on.
let vim=null;const script=f=>new Promise((ok,no)=>{const s=document.createElement('script');s.src=`vendor/codemirror/${f}.js`;s.onload=ok;s.onerror=()=>no(Error('could not load '+f));document.head.append(s)});
export const loadVim=()=>vim??=(async()=>{for(const f of['dialog','searchcursor','matchbrackets','vim'])await script(f);const V=CodeMirror.Vim,on=(ex,short,f)=>V.defineEx(ex,short,cm=>cm.state.lab?.[f]());
  V.defineAction('labDocs',cm=>cm.state.lab?.docs());V.mapCommand('K','action','labDocs',{},{context:'normal'});on('run','run','run');on('docs','docs','docs');CodeMirror.commands.save=cm=>cm.state.lab?.save()})().catch(e=>{vim=null;throw e});

export function assist(cm,{openDocs}){
  let D=null,mv=null,call=null,quiet=null,timer=0,shown='';docs().then(d=>D=d,()=>{});
  const box=c=>{const e=document.createElement('div');e.className='pytip '+c;e.hidden=true;document.body.append(e);return e},sig=box('sig'),side=box('side'),hov=box('hov');sig.setAttribute('role','status');
  const M=()=>mv??=H.model(cm.getValue(),D),isVim=()=>cm.getOption('keyMap').startsWith('vim'),typing=()=>!isVim()||cm.state.vim?.insertMode,at=()=>cm.indexFromPos(cm.getCursor()),plain=i=>M().t[i-1]===cm.getValue()[i-1];
  // Where the page starts under the fixed top bar, and under the video on a phone.
  const lid=()=>{const v=document.querySelector('.video'),r=v?.getBoundingClientRect();return r&&innerWidth<=980&&r.top<=61&&getComputedStyle(v).position==='sticky'?Math.max(60,r.bottom):60};
  const put=(e,x,top,bottom)=>{const roof=lid()-2;e.hidden=false;const w=e.offsetWidth,h=e.offsetHeight;e.style.left=Math.max(8,Math.min(x,document.documentElement.clientWidth-w-8))+'px';const up=top-h-5;e.style.top=(up>=roof||bottom==null?up:bottom+5)+'px';return up>=roof||bottom!=null};
  // Signature with the current argument marked.
  const head=(e,i,kw)=>{const a=H.argsOf(D,e),n=a.map(x=>x.replace(/^\*+/,'').split(/[=:]/)[0].trim()),k=kw?n.indexOf(kw):i<0?-1:a[i]&&!a.slice(0,i+1).includes('*')?i:a.findIndex(x=>/^\*\w/.test(x)),call=typeof e!=='string'||D[e].s.includes('(');
    return`<code>${esc(H.titleOf(D,e))}${call?`(${a.map((x,j)=>j===k?`<b>${esc(x)}</b>`:esc(x)).join(', ')})`:''}</code>`};
  const about=e=>typeof e==='string'&&D[e].v?` <code>${esc(D[e].v)}</code>`:'';

  const hideSig=()=>{sig.hidden=true;call=null};
  const placeSig=()=>{if(!call)return;const r=cm.charCoords(cm.posFromIndex(call.open),'window'),w=cm.getWrapperElement().getBoundingClientRect();if(r.bottom<Math.max(lid(),w.top)||r.top>Math.min(innerHeight,w.bottom)){sig.hidden=true;return}if(!put(sig,r.left-20,r.top,cm.state.completionActive?null:r.bottom))sig.hidden=true};
  function hint(force){if(!D||!typing()&&!force){hideSig();return}const i=at(),c=H.callAt(M(),i,cm.getCursor().line);if(!c||!force&&!call&&quiet===c.open||!plain(i)&&!force&&!call){hideSig();if(!c)quiet=null;return}call=c;quiet=null;sig.innerHTML=head(c.e,c.n,c.kw)+`<span>${esc(H.textOf(D,c.e))}</span>`;placeSig()}

  const hideSide=()=>side.hidden=true;
  function suggest(manual){if(!D||!typing()||!cm.showHint)return;const list=()=>{const i=at();if(!manual&&!plain(i)||cm.somethingSelected())return null;const m=M(),r=H.complete(m,i,cm.getCursor().line);if(!r.list.length||r.list.length===1&&r.list[0].text===r.word)return null;
      const n=r.word.length,L=r.list.slice(0,120).map(o=>({text:o.text,o,render(el){const x=o.text,k=x.toLowerCase().indexOf(r.word.toLowerCase());el.innerHTML=`<span>${k<0||!n?esc(x):esc(x.slice(0,k))+'<b>'+esc(x.slice(k,k+n))+'</b>'+esc(x.slice(k+n))}</span><i>${esc(o.kind)}</i>`}}));
      const out={list:L,from:cm.posFromIndex(r.from),to:cm.getCursor()};
      CodeMirror.on(out,'select',(c,el)=>{const e=c.o.key;if(!e||!el.parentNode){hideSide();return}side.innerHTML=head(e,-1)+`<span>${esc(H.textOf(D,e))}${about(e)}</span>`;side.hidden=false;const l=el.parentNode.getBoundingClientRect(),w=side.offsetWidth,W=document.documentElement.clientWidth;
        if(l.right+w+10<W){side.style.left=l.right+4+'px';side.style.top=l.top+'px'}else if(l.left-w>8){side.style.left=l.left-w-4+'px';side.style.top=l.top+'px'}else{side.style.left=Math.max(8,Math.min(l.left,W-w-8))+'px';side.style.top=l.bottom+4+'px'}});
      CodeMirror.on(out,'close',hideSide);return out};
    cm.showHint({hint:list,completeSingle:false,closeCharacters:/[\s()[\]{};:,]/,customKeys:{Up:(c,h)=>h.moveFocus(-1),Down:(c,h)=>h.moveFocus(1),PageUp:(c,h)=>h.moveFocus(-h.menuSize()+1,true),PageDown:(c,h)=>h.moveFocus(h.menuSize()-1,true),Tab:(c,h)=>h.pick(),
      // Enter after a name that is already complete starts a new line, as you would expect.
      Enter:(c,h)=>{const a=h.data.list[document.querySelector('.CodeMirror-hint-active')?.hintId??0],w=cm.getRange(h.data.from,cm.getCursor());if(a?.text===w){h.close();cm.execCommand('newlineAndIndent')}else h.pick()},
      Esc:(c,h)=>{h.close();if(isVim())CodeMirror.Vim.handleKey(cm,'<Esc>','user')}}})}

  const input=(c,ch)=>{if(!D||ch.origin==='paste')return;const s=ch.text.join('\n');
      if(!cm.state.completionActive){const w=/[A-Za-z_]\w*$/.exec(cm.getRange({line:cm.getCursor().line,ch:0},cm.getCursor()));if(s==='.'||/^\w$/.test(s)&&w?.[0].length>=2)suggest(false)}
      if(s==='('||s===',')hint(plain(at()))},
    moved=()=>{if(call)hint(false);hov.hidden=true;requestAnimationFrame(()=>{if(!cm.hasFocus())return;const y=cm.cursorCoords(null,'window').top-lid();if(y<4&&y>-innerHeight)scrollBy({top:y-28,behavior:'instant'})})},changed=()=>{mv=null},blur=()=>setTimeout(()=>{if(!cm.hasFocus())hideSig()},120);
  cm.on('changes',changed);cm.on('inputRead',input);cm.on('cursorActivity',moved);cm.on('blur',blur);cm.on('endCompletion',placeSig);

  // Name under the mouse.
  const wrap=cm.getWrapperElement(),find=i=>{const s=cm.getValue();let e=i;while(/\w/.test(s[e]??''))e++;return/\w/.test(s[e-1]??'')&&(plain(e))?e:-1};
  const over=ev=>{clearTimeout(timer);if(!D||ev.pointerType!=='mouse'||ev.buttons||cm.state.completionActive)return;const{clientX:x,clientY:y}=ev;
    timer=setTimeout(()=>{const p=cm.coordsChar({left:x,top:y},'window'),c=cm.charCoords(p,'window');if(Math.abs(c.left-x)>14||y<c.top||y>c.bottom){hov.hidden=true;return}const end=find(cm.indexFromPos(p));if(end<0){hov.hidden=true;return}
      const m=M(),e=H.lookup(m,end,p.line),w=/\w+$/.exec(cm.getValue().slice(0,end))[0];let h='';
      if(e)h=head(e,-1)+`<span>${esc(H.textOf(D,e))}${about(e)}</span>${typeof e==='string'?'<button>Open in Docs</button>':''}`;
      else{const T=H.typeOf(H.before(m.t,end),m,p.line),n=NAMES[T]??(T.startsWith('!')?'your class '+T.slice(1):/^lab.*\./.test(T)?T:'');if(n)h=`<code>${esc(w)}</code><span>${esc(n[0].toUpperCase()+n.slice(1))}</span>`}
      if(!h){hov.hidden=true;return}hov.innerHTML=h;const b=hov.querySelector('button');if(b)b.onclick=()=>{hov.hidden=true;openDocs(e)};const s=cm.charCoords(cm.posFromIndex(end-w.length),'window');put(hov,s.left,s.top,s.bottom)},320)},
    out=()=>{clearTimeout(timer);timer=setTimeout(()=>{if(!hov.matches(':hover'))hov.hidden=true},220)};
  wrap.addEventListener('pointermove',over);wrap.addEventListener('pointerleave',out);hov.addEventListener('pointerleave',out);
  const scroll=()=>{hov.hidden=true;placeSig()};addEventListener('scroll',scroll,{passive:true});cm.on('scroll',scroll);
  // In Vim mode Ctrl-C means Escape. With text selected, let the browser copy it.
  // Right after a letter the list is still waiting to refresh and would swallow a fast Enter or Tab. Refresh it now.
  cm.on('keydown',(c,e)=>{const l=cm.state.completionActive;if(l?.widget&&/^(Enter|Tab)$/.test(e.key)&&!l.widget.keyMap?.Down)l.update();
    if(e.ctrlKey&&!e.metaKey&&!e.altKey&&e.key==='c'&&isVim()&&cm.somethingSelected())e.codemirrorIgnore=true});
  return{suggest:()=>suggest(true),hint:()=>hint(true),isVim,typing,
    escape(){if(sig.hidden)return false;quiet=call?.open??null;hideSig();return true},
    here(){if(!D)return null;const e=find(at());if(e<0)return null;return{e:H.lookup(M(),e,cm.getCursor().line),word:/\w+$/.exec(cm.getValue().slice(0,e))[0]}},
    dispose(){clearTimeout(timer);cm.closeHint?.();removeEventListener('scroll',scroll);[sig,side,hov].forEach(e=>e.remove())}}}
