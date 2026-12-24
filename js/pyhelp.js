// What the Python editor knows without running Python: names, arguments and explanations. No DOM in here, so Node can test it.
// D is js/content/pydocs.json: 'np.mean' -> {s: signature, d: one line, m: more, x: example, u: page in the manual, k: f|c|v|m, t: type, v: value, n: hand written}
export const url=u=>u&&(u[0]==='N'?'https://numpy.org/doc/1.26/':'https://docs.python.org/3.12/')+u.slice(1);
const KW='and as assert break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield'.split(' ');
const OWNERS=['ndarray','Generator','list','dict','str','set'],LIB={numpy:'np','numpy.linalg':'np.linalg','numpy.random':'np.random'},own=k=>k.slice(0,Math.max(0,k.lastIndexOf('.'))),last=k=>k.slice(k.lastIndexOf('.')+1);
const PAIR={')':'(',']':'[','}':'{'};let byOwner=null,forD=null;
export const members=(D,o)=>{if(forD!==D){forD=D;byOwner=new Map();for(const k in D){const p=own(k);byOwner.has(p)||byOwner.set(p,[]);byOwner.get(p).push(k)}}return byOwner.get(o)??[]};
const isMod=(D,k)=>D[k]?.k==='m'||['np','np.linalg','np.random','collections','itertools','math'].includes(k);

// Same length, with comments and plain text blanked out. The {parts} of f-strings stay.
export function bare(src){let o='',i=0;while(i<src.length){const c=src[i];
  if(c==='#'){while(i<src.length&&src[i]!=='\n'){o+=' ';i++}continue}
  if(c==='"'||c==="'"){const f=/(^|\W)(r?f|fr)$/i.test(src.slice(Math.max(0,i-3),i)),q=src.startsWith(c.repeat(3),i)?c.repeat(3):c;o+='"'+' '.repeat(q.length-1);i+=q.length;let d=0,b=0;
    while(i<src.length&&!src.startsWith(q,i)&&(q.length===3||src[i]!=='\n')){const h=src[i];if(h==='\\'){o+='  ';i+=2;continue}
      if(f&&h==='{'&&src[i+1]==='{'||f&&h==='}'&&src[i+1]==='}'&&!d){o+='  ';i+=2;continue}
      if(f&&h==='{'&&!d){d=1;b=0;o+='(';i++;continue}if(f&&h==='}'&&d&&b<=0){d=0;o+=')';i++;continue}
      if(d)b+='([{'.includes(h)?1:PAIR[h]?-1:0;if(d===1&&h===':'&&b<=0){while(i<src.length&&src[i]!=='}'&&src[i]!=='\n'){o+=' ';i++}continue}
      o+=d||h==='\n'?h:' ';i++}
    if(src.startsWith(q,i)){o+=' '.repeat(q.length-1)+'"';i+=q.length}continue}
  o+=c;i++}return o.slice(0,src.length)}

// The expression that ends at `end`, for example `S[k].mean(0)` in `x = S[k].mean(0)`.
export function before(t,end){let i=end;for(;;){let j=i;while(j>0&&t[j-1]===' ')j--;const c=t[j-1];
    if(c&&PAIR[c]){let d=0,k=j-1;for(;k>=0;k--){if(PAIR[t[k]])d++;else if('([{'.includes(t[k])&&!--d)break}if(k<0)return t.slice(i,end);i=k;if(/[\w)\]"]/.test(t[i-1]??''))continue}
    else if(c==='"'){let k=j-2;while(k>=0&&t[k]!=='"')k--;if(k<0)return t.slice(i,end);i=k}
    else{const m=/[A-Za-z_]\w*$/.exec(t.slice(0,j));if(!m)return t.slice(i,end);i=m.index;if(KW.includes(m[0]))return t.slice(i+m[0].length,end)}
    let p=i;while(p>0&&t[p-1]===' ')p--;if(t[p-1]==='.'&&!/\d/.test(t[p-2]??'')){i=p-1;continue}return t.slice(i,end)}}
const close=(t,i)=>{let d=0;for(;i<t.length;i++){if('([{'.includes(t[i]))d++;else if(PAIR[t[i]]&&!--d)return i+1}return t.length};
const split=(s,sep=',')=>{const o=[''];let d=0;for(const c of s){if('([{'.includes(c))d++;else if(PAIR[c])d--;c===sep&&!d?o.push(''):o[o.length-1]+=c}return o.map(x=>x.trim())};

// Imports, assignments, functions and classes of the program.
export function model(src,D){const t=bare(src),names=new Map(),defs=new Map(),classes=new Map(),lines=t.split('\n'),raw=src.split('\n');
  const M={t,names,defs,classes,D,set:[],fns:[]};let at=0,cls=null;
  lines.forEach((L,n)=>{const ind=L.search(/\S/),s=L.trim(),pos=at;at+=L.length+1;if(ind<0)return;if(cls&&ind<=cls.ind)cls=null;let m;
    if(m=/^import\s+(.+)$/.exec(s)){for(const p of split(m[1])){const[a,b]=p.split(/\s+as\s+/),k=LIB[a]??a;names.set(b??a.split('.')[0],b?k:LIB[a.split('.')[0]]??a.split('.')[0])}return}
    if(m=/^from\s+([\w.]+)\s+import\s+\(?(.+?)\)?$/.exec(s)){for(const p of split(m[2])){const[a,b]=p.split(/\s+as\s+/);if(a)names.set(b??a,(LIB[m[1]]??m[1])+'.'+a)}return}
    if(m=/^(def|class)\s+(\w+)\s*(\(.*)?/.exec(s)){let args='';if(m[3]!=null){const p=pos+L.indexOf('(');args=t.slice(p+1,close(t,p)-1).replace(/\s+/g,' ')}
      let doc='';const nx=raw.slice(n+1,n+12).join('\n'),q=/^\s*(?:r?"""([\s\S]*?)"""|r?"([^"\n]*)"|r?'([^'\n]*)')/.exec(nx);if(q)doc=(q[1]??q[2]??q[3]).trim().replace(/\s*\n\s*/g,' ');
      const e={name:m[2],args:split(args).filter(a=>a&&a!=='self'),doc,line:n,ind,pos};
      if(m[1]==='class'){cls={...e,attrs:new Map(),methods:new Map()};classes.set(m[2],cls)}else{if(cls)cls.methods.set(m[2],e),m[2]==='__init__'&&(cls.args=e.args);else defs.set(m[2],e);e.end=raw.length;for(let k=n+1;k<lines.length;k++){const i=lines[k].search(/\S/);if(i>=0&&i<=ind){e.end=k;break}}M.fns.push(e)}return}
    if(m=/^([^=()[\]]+?|[\w.]+(?:\[.*?\])?)\s*=(?!=)\s*(.+)$/.exec(s)){const L=split(m[1]),p=pos+ind+s.indexOf(m[2],m[1].length),end=(()=>{let d=0,i=p;for(;i<t.length;i++){if('([{'.includes(t[i]))d++;else if(PAIR[t[i]])d--;else if(t[i]==='\n'&&d<=0)break}return i})(),R=split(t.slice(p,end).replace(/\n/g,' '));
      L.forEach((v,i)=>{if(!/^[\w.]+$/.test(v))return;const e=R.length===L.length?R[i]:L.length>1&&R.length===1?'*'+R[0]:R.join(', '),row={v,e:R.length>1&&L.length===1?'()':e,line:n};if(v.startsWith('self.')&&cls){cls.attrs.set(v.slice(5),row)}else if(!v.includes('.'))M.set.push(row)})}
    for(const f of s.matchAll(/\bfor\s+(.+?)\s+in\s+/g))for(const v of f[1].replace(/[()]/g,'').split(','))if(/^\s*\w+\s*$/.test(v))M.set.push({v:v.trim(),e:null,line:n})});
  return M}

const ONE='sum mean std var max min argmax argmin any all cumsum clip round copy ravel reshape astype swapaxes T transpose flatten dot take cumprod prod squeeze repeat real imag flat diagonal nonzero sort argsort'.split(' ');
const RET={'np.random.default_rng':'Generator','np.linalg.lstsq':'?','np.linalg.eig':'?','np.linalg.slogdet':'?','np.linalg.svd':'?','np.histogram':'?','np.meshgrid':'?','np.nonzero':'?','np.unique':'?','py.list':'list','py.sorted':'list','py.dict':'dict','py.set':'set','py.str':'str','py.tuple':'?','collections.defaultdict':'dict','collections.Counter':'dict','str.join':'str','str.format':'str','str.split':'list','ndarray.tolist':'list','list.copy':'list','dict.copy':'dict','set.copy':'set'};
// Type of an expression: 'ndarray', 'lab14.Table', '=np' for a module, '@Name' for a class of the reader, or '?' if we cannot tell.
export function typeOf(e,M,line=1e9,deep=0){const D=M.D;if(e==null||deep>12)return'?';e=e.trim();if(!e)return'?';if(e[0]==='*')return typeOf(e.slice(1),M,line,deep+1)==='ndarray'?'ndarray':'?';
  let i=0,T='?';const id=/^[A-Za-z_]\w*/.exec(e);
  if(/^[rfb]{0,2}"/i.test(e)){const q=e.indexOf('"',e.indexOf('"')+1);i=q<0?e.length:q+1;T='str'}else if(e[0]==='['){i=close(e,0);T='list'}
  else if(e[0]==='{'){i=close(e,0);const b=e.slice(1,i-1).trim();T=!b||split(b)[0].includes(':')?'dict':'set'}
  else if(e[0]==='('){i=close(e,0);const b=split(e.slice(1,i-1));T=b.length>1?'?':typeOf(b[0],M,line,deep+1)}
  else if(id&&!KW.includes(id[0])){i=id[0].length;T=nameType(id[0],M,line,deep)}
  else if(e[0]==='-'||e[0]==='~')return typeOf(e.slice(1),M,line,deep+1);
  else if(/^\d/.test(e))i=/^[\d.e]+/i.exec(e)[0].length,T='#';
  while(i<e.length){const r=e.slice(i),m=/^\s*\.\s*(\w+)/.exec(r);
    if(m){T=attr(T,m[1],M,line,deep);i+=m[0].length;continue}
    const c=/^\s*([([])/.exec(r);if(c){const j=close(e,i+c[0].length-1);T=c[1]==='('?call(T):T==='ndarray'?'ndarray':T[0]==='>'&&/\.[cr]_$/.test(T)?'ndarray':'?';i=j;continue}
    // an operator: with an array on either side the result is an array
    const o=/^\s*(\*\*|\/\/|<=|>=|==|!=|[-+*\/@<>%&|^]|if\b|else\b|for\b|and\b|or\b|in\b|is\b|not\b)/.exec(r);if(!o)return'?';const rest=e.slice(i+o[0].length);
    if(o[1]==='if'){const k=rest.search(/\belse\b/);return T!=='?'&&T!=='#'?T:typeOf(rest.slice(k+4),M,line,deep+1)}if(/^\w/.test(o[1]))return'?';
    const R=typeOf(rest,M,line,deep+1);return T==='ndarray'||R==='ndarray'?'ndarray':T===R||R==='#'&&T==='str'||T==='list'?T:'?'}
  return T}
const call=T=>{if(T[0]==='@')return'!'+T.slice(1);if(T[0]!=='>')return'?';const k=T.slice(1);if(RET[k])return RET[k];const o=own(k);if(o==='np'||o==='np.linalg'||o==='Generator'||o==='ndarray')return'ndarray';return forD?.[k]?.k==='c'?k:'?'};
function attr(T,a,M,line,deep){const D=M.D;if(T[0]==='='){const k=T.slice(1)+'.'+a;return isMod(D,k)?'='+k:D[k]?.k==='v'?D[k].t||(own(k)==='np'?'#':'?'):D[k]?'>'+k:'?'}
  if(T==='>np.add')return D['np.add.'+a]?'>np.add.'+a:'?';
  if(T[0]==='!'){const c=M.classes.get(T.slice(1));return c?.attrs.has(a)?typeOf(c.attrs.get(a).e,M,line,deep+1):c?.methods.has(a)?'>'+T+'.'+a:'?'}
  const k=T+'.'+a;if(D[k])return D[k].k==='v'?T==='ndarray'?(ONE.includes(a)?'ndarray':'?'):D[k].t||'?':'>'+k;return'?'}
function nameType(n,M,line,deep){const D=M.D;members(D,'');
  if(n==='self'){let c=null;for(const x of M.classes.values())if(x.line<=line)c=x;return c?'!'+c.name:'?'}
  // Look in the function around this line first, then in the ones around it, then in the main program.
  const around=M.fns.filter(f=>line>=f.line&&line<f.end).reverse(),home=l=>M.fns.filter(f=>l>f.line&&l<f.end).at(-1)??null;let best=null;
  for(const f of[...around,null]){for(const r of M.set)if(r.v===n&&home(r.line)===f&&(r.line<=line||!best))best=r;if(best)break;if(f?.args.some(a=>a.split(/[=:]/)[0].trim().replace(/^\*+/,'')===n))return/^(rng|gen)$/.test(n)?'Generator':'?'}
  if(M.classes.has(n))return'@'+n;if(M.defs.has(n)&&!best)return'>~'+n;
  if(best){const T=typeOf(best.e,M,best.line-(best.e&&new RegExp('\\b'+n+'\\b').test(best.e)?1:0),deep+1);if(T!=='?'||!M.names.has(n))return T}
  const k=M.names.get(n);if(k)return isMod(D,k)?'='+k:D[k]?.k==='v'?D[k].t||'?':D[k]?'>'+k:'?';
  if(/^(rng|gen)$/.test(n))return'Generator';
  return D['py.'+n]?'>py.'+n:'?'}

// Classes of the course modules that the program imports.
const kinds=M=>[...new Set([...M.names.values()].map(k=>k.split('.')[0]))].flatMap(m=>members(M.D,m).filter(k=>M.D[k].k==='c'));

// Entry for the name that ends at `end`: a key of D, or {name,args,doc} from the reader's own code.
export function lookup(M,end,line){const t=M.t,m=/[A-Za-z_]\w*$/.exec(t.slice(0,end));if(!m)return null;const a=m[0],D=M.D;let p=m.index;while(p>0&&t[p-1]===' ')p--;
  if(t[p-1]==='.'){const T=typeOf(before(t,p-1),M,line);
    if(T==='>np.add')return D['np.add.'+a]?'np.add.'+a:null;if(T[0]==='=')return D[T.slice(1)+'.'+a]?T.slice(1)+'.'+a:null;if(T[0]==='!')return M.classes.get(T.slice(1))?.methods.get(a)??null;if(D[T+'.'+a])return T+'.'+a;
    if(T!=='?'&&T!=='#')return null;const o=[...OWNERS,...kinds(M)].find(o=>D[o+'.'+a]);return o?o+'.'+a:null}
  const imp=new RegExp(`(?:^|\\n)\\s*(?:from|import)\\s[^\\n]*$`).exec(t.slice(0,end));if(imp){const f=/from\s+([\w.]+)\s+import/.exec(imp[0]),k=f?(LIB[f[1]]??f[1])+'.'+a:LIB[a]??a;return D[k]?k:null}
  const T=nameType(a,M,line,0);if(T[0]==='@')return M.classes.get(a);if(T.startsWith('>~'))return M.defs.get(a);if(T[0]==='>'&&D[T.slice(1)])return T.slice(1);const k=M.names.get(a);if(k&&!M.set.some(r=>r.v===a))return D[k]?k:null;return M.set.some(r=>r.v===a)?null:D['py.'+a]?'py.'+a:null}

// The call around the cursor, which argument the cursor is in, and what we know about the function.
export function callAt(M,pos,line){const t=M.t;let d=0,n=0,i=pos-1,kw=null,seg=pos;for(let steps=0;i>=0&&steps<4000;i--,steps++){const c=t[i];if(PAIR[c])d++;else if('([{'.includes(c)){if(d){d--;continue}if(c!=='(')return null;break}else if(c===','&&!d){n++;if(seg===pos)seg=i+1}else if(c==='\n'&&!d&&/^(def|class|if|for|while|return|import|from)\b/.test(t.slice(i+1)))return null}
  if(i<0)return null;if(seg===pos)seg=i+1;const k=/^\s*(\w+)\s*=(?!=)/.exec(t.slice(seg,pos));kw=k?.[1]??null;const h=t.slice(0,i);if(/(^|\n)\s*(def|class)\s+\w+\s*$/.test(h))return null;const e=lookup(M,h.trimEnd().length,line);return e?{e,n,kw,open:i,start:seg}:null}
export const argsOf=(D,e)=>typeof e==='string'?(/\((.*)\)$/s.exec(D[e].s)?split(/\((.*)\)$/s.exec(D[e].s)[1]):[]).filter(Boolean):e.args??[];
export const titleOf=(D,e)=>typeof e==='string'?D[e].s.replace(/\(.*$/s,''):e.name;
export const textOf=(D,e)=>typeof e==='string'?D[e].d:e.doc||(e.attrs?'Your class.':'Your function.');

// Suggestions at the cursor. Returns {from, list:[{text, key?, kind}]}, best first.
export function complete(M,pos,line,src=M.t){const t=M.t,D=M.D,w=/[A-Za-z_]?\w*$/.exec(t.slice(0,pos))[0],from=pos-w.length,sol=t.lastIndexOf('\n',from-1)+1,head=t.slice(sol,from),out=[],seen=new Set(),put=(text,kind,key,rank)=>{if(!seen.has(text)){seen.add(text);out.push({text,kind,key,rank})}};
  if(/^\d/.test(w)||/\d$/.test(t[from-1]??'')&&w)return{from,list:[]};
  let p=from;while(p>0&&t[p-1]===' ')p--;const LABEL={ndarray:'array',Generator:'random',list:'list',dict:'dict',str:'text',set:'set'},group=(o,label,base)=>{for(const k of members(D,o))put(last(k),label,k,base+(D[k].n?0:1))};
  const fromImp=/^\s*from\s+([\w.]+)\s+import\b/.exec(head),mods=()=>{for(const k in D)if(D[k].k==='m')put(k,'course',k,0);for(const k of['numpy','collections','itertools','math'])put(k,'library',LIB[k]&&'np.ndarray',1)};
  if(fromImp){group(LIB[fromImp[1]]??fromImp[1],'name',0)}
  else if(/^\s*(import|from)\s+$/.test(head))mods();
  else if(/^\s*(def|class)\s+$/.test(head)||/^\s*(for|import)\s[^()]*$/.test(head)&&!/\bin\b/.test(head))return{from,list:[]};
  else if(t[p-1]==='.'){if(/(^|[^\w)\]"])\d+$/.test(t.slice(0,p-1)))return{from,list:[]};const T=typeOf(before(t,p-1),M,line);
    if(T[0]==='='){const o=T.slice(1);if(o==='np')for(const s of['linalg','random'])put(s,'module',undefined,0);group(o,o==='np'?'numpy':o.startsWith('lab')?'course':o,0)}
    else if(T==='>np.add')put('at','numpy','np.add.at',0);
    else if(T[0]==='!'){const c=M.classes.get(T.slice(1));c?.methods.forEach((e,k)=>k[0]==='_'||put(k,'yours',e,0));c?.attrs.forEach((e,k)=>put(k,'yours',undefined,0))}
    else if(OWNERS.includes(T))group(T,LABEL[T],0);else if(members(D,T).length)group(T,'course',0);
    else if(T==='?'||T==='#'){OWNERS.forEach((o,i)=>o==='Generator'||group(o,LABEL[o],i*2));for(const o of kinds(M))group(o,'course',3)}}
  else{const c=callAt(M,from,line);if(c&&!c.kw&&/[(,]\s*$/.test(t.slice(0,from)))for(const a of argsOf(D,c.e)){const n=/^(\w+)\s*(?==|$)/.exec(a)?.[1];if(n&&(a.includes('=')||typeof c.e!=='string')&&!new RegExp(`\\b${n}\\s*=(?!=)`).test(t.slice(c.open,from)))put(n+'=','argument',undefined,0)}
    M.defs.forEach((e,k)=>line>=e.line&&line<e.end&&e.args.forEach(a=>{const n=/^\*{0,2}(\w+)/.exec(a)?.[1];n&&put(n,'yours',undefined,1)}));
    M.set.forEach(r=>r.line===line&&r.v===w||put(r.v,'yours',undefined,1));M.defs.forEach((e,k)=>put(k,'yours',e,1));M.classes.forEach((e,k)=>put(k,'yours',e,1));M.names.forEach((k,n)=>put(n,'import',D[k]?k:undefined,1));
    KW.forEach(k=>put(k,'keyword',undefined,2));for(const k of members(D,'py'))put(last(k),'python',k,D[k].n?2:3)}
  const l=w.toLowerCase(),score=o=>{const x=o.text.toLowerCase();return o.text.startsWith(w)?0:x.startsWith(l)?1:l.length>2&&x.includes(l)?2:9};
  return{from,word:w,list:out.map(o=>[score(o),o]).filter(a=>a[0]<9).sort((a,b)=>a[0]-b[0]||a[1].rank-b[1].rank||(a[1].text<b[1].text?-1:1)).map(a=>a[1])}}

// Every entry of D that a program uses, in order of appearance.
export function uses(src,D){const M=model(src,D),t=M.t,out=new Set();let line=0,at=0;
  for(const m of t.matchAll(/[A-Za-z_]\w*/g)){while(at<m.index){if(t[at]==='\n')line++;at++}
    const e=lookup(M,m.index+m[0].length,line);if(typeof e==='string'&&(!e.startsWith('py.')||/^\s*\(/.test(t.slice(m.index+m[0].length))||/=\s*$/.test(t.slice(0,m.index))))out.add(e)}
  if(/\baxis\s*=/.test(t)||/\.(sum|mean|max|min|argmax|argmin|any|all|std)\(\s*-?\d/.test(t))out.add('topic.axis');if(/\[[^\]\n]*\bNone\b/.test(t))out.add('topic.broadcasting');return[...out]}
// Search over everything: exact names first, then names that contain the words, then descriptions.
export function search(D,q,n=40){const ws=q.toLowerCase().replace(/[()]/g,'').split(/\s+/).filter(Boolean);if(!ws.length)return[];const r=[];
  for(const k in D){const key=k.toLowerCase(),nm=last(key),d=(D[k].d+' '+(D[k].m??'')).toLowerCase(),full=ws.join(' ');if(!ws.every(w=>key.includes(w)||d.includes(w)))continue;
    r.push([(nm===full||key===full?0:nm.startsWith(ws[0])?1:ws.every(w=>key.includes(w))?2:3)*2+(D[k].n?0:1),k])}
  return r.sort((a,b)=>a[0]-b[0]).slice(0,n).map(x=>x[1])}
