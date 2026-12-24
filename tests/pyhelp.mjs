// node tests/pyhelp.mjs     does the editor's help know what it is talking about? Compares its guesses with the real types in every exercise.
import {spawn} from 'child_process';import {readFileSync,readdirSync} from 'fs';import * as H from '../js/pyhelp.js';
const at=f=>new URL(f,import.meta.url).pathname,D=JSON.parse(readFileSync(at('../js/content/pydocs.json')));let bad=0;const fail=(...m)=>{bad++;console.log('FAIL',...m)};
const P=[];for(const f of readdirSync(at('../js/content')).filter(f=>/^(lecture|guest)\d+\.js$/.test(f))){const W=(await import('../js/content/'+f)).default;for(const k in W)if(W[k].lab)P.push([f.slice(0,-3)+'-'+k,(W[k].lab.solution??[]).reduce((s,[a,b])=>s.replace(a,()=>b),W[k].lab.starter)])}
const run=ps=>new Promise((ok,no)=>{const p=spawn('python3',[at('real_types.py')]);let o='',e='';p.stdout.on('data',x=>o+=x);p.stderr.on('data',x=>e+=x);p.on('close',c=>c?no(Error(e.slice(-600))):ok(JSON.parse(o)));p.stdin.end(JSON.stringify(ps))});
const T=Object.assign({},...await Promise.all([0,1,2].map(i=>run(P.filter((_,j)=>j%3===i)))));
let right=0,open=0,wrong=[];
for(const[id,src]of P){const M=H.model(src,D),L=src.split('\n'),off=[0];L.forEach(x=>off.push(off.at(-1)+x.length+1));
  // Python counts bytes, JavaScript counts characters.
  const pos=(ln,c)=>off[ln-1]+Buffer.from(L[ln-1]).subarray(0,c).toString().length;
  for(const[ln,c,name,real]of T[id]){const end=pos(ln,c),dot=M.t.lastIndexOf('.',end-name.length),ty=H.typeOf(H.before(M.t,dot),M,ln-1),e=H.lookup(M,end,ln-1),say=[id,'line '+ln,name,'is on',real.join('/')];
    if(ty==='?'||ty==='#'){open++;const o=typeof e==='string'?e.slice(0,e.lastIndexOf('.')):null;if(o&&!real.includes(o))wrong.push([...say,'help says',o])}else if(real.includes(ty))right++;else fail(...say,'but the editor thinks',ty)}
  for(const u of H.uses(src,D))if(!D[u].n&&!u.startsWith('lab'))fail(id,`uses ${u}. Explain it in docs/python-methods.txt, then run tools/build_docs.py`)}
// Two names are ambiguous without running the code: .size on a network, .count on a text.
if(wrong.length>2)wrong.forEach(w=>fail(...w));if(right<1850)fail('only',right,'types found');
for(const k in D){const d=D[k];if(!d.d)fail(k,'has no description');if(k!==k.trim()||/``|:\w+:`|\s$/.test(d.d))fail(k,'odd text');if(d.x&&!/^>>> /.test(d.x))fail(k,'example does not start with >>>')}
for(const f of readdirSync(at('../py')).filter(f=>f.endsWith('.py'))){const m=f.slice(0,-3);for(const[,n]of readFileSync(at('../py/'+f),'utf8').matchAll(/^(?:def|class) ([a-zA-Z]\w*)/gm))if(!D[m+'.'+n])fail(m+'.'+n,'is missing. Run tools/build_docs.py')}
console.log(bad?`editor help: ${bad} problems`:`editor help: ${P.length} exercises, ${right} types right, ${open} left open (${wrong.length} looked up wrongly), ${Object.keys(D).length} names`);process.exit(bad?1:0);
