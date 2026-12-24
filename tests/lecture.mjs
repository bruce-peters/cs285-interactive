// node tests/lecture.mjs 5        checks one page: structure, equations, quizzes, Python exercises, demo claims
import {readdirSync,readFileSync,writeFileSync,mkdtempSync,existsSync} from 'fs';import {tmpdir} from 'os';import {spawn,spawnSync} from 'child_process';import {lectures} from '../js/lectures.js';
const n=process.argv[2],guest=n[0]==='g',l=lectures.find(x=>x.n==n),root=new URL('..',import.meta.url).pathname,file=`../js/content/${guest?'guest'+n.slice(1):'lecture'+n}.js`;let bad=0;
const fail=(...m)=>{bad++;console.log('FAIL',...m)},need=(ok,...m)=>ok||fail(...m);
const W=(await import(file)).default,mod={exports:{}};new Function('module','exports','define',readFileSync(root+'vendor/katex/katex.min.js','utf8'))(mod,mod.exports);const K=mod.exports;
const tex=(s,at)=>{try{K.renderToString(s,{throwOnError:true,strict:'ignore'})}catch(e){fail(at,'equation:',e.message.slice(0,140))}};
const walk=(v,at)=>{if(typeof v==='string'){for(const m of v.matchAll(/\$([^$]+)\$/g))tex(m[1],at);if(/\$\$/.test(v))fail(at,'uses $$, the page only supports single $:',v.slice(0,70));for(const m of v.matchAll(/\$([^$]+)\$/g))if(/<[A-Za-z\/!]/.test(m[1]))fail(at,'has < right before a letter inside math, which HTML reads as a tag. Write \\lt or add a space:',m[1].slice(0,60));if(v.includes('—'))fail(at,'has a long dash, use a comma or full stop:',v.slice(0,70));if((v.match(/\$/g)||[]).length%2)fail(at,'has an unclosed $:',v.slice(0,70))}else if(v&&typeof v==='object')for(const k in v)if(!['starter','solution','check','wrong'].includes(k))walk(v[k],at+'.'+k)};
// ---- structure ----
const want=[...(guest?['1']:l.clips.map((_,i)=>String(i+1))),...(!guest&&l.ex.length?['x']:[])],pages=Object.keys(W).filter(k=>W[k].practice);
for(const k of want)need(W[k],'missing page',k);if(!guest)need(W.review?.aid?.length>=6&&W.review.aid.every(r=>r.length===3),'review.aid needs 6 or more rows of 3');
walk(W,'page');for(const s of W.symbols??[])tex(s[0],'symbols');for(const t of W.terms??[])need(t[0]instanceof RegExp&&t[1],'terms are [regex, definition]');
const rank=[0,0,0];let ratio=0,N=0;
for(const k of pages){const c=W[k],at=`page ${k}`;for(const f of['title','quick','slides','topics','decode','demo','demoTitle','practice','job','lab'])need(c[f],at,'needs',f);if(k[0]==='x')need(c.video&&c.videoNote,at,'needs video and videoNote');
  need(c.topics.length>=4,at,'needs 4 or more topics');need(c.practice.length>=3,at,'needs 3 or more practice questions');need(c.job.length>=2,at,'needs 2 or more job questions');need(c.quick.length<420,at,'quick is too long:',c.quick.length);
  tex(c.decode.tex,at);c.decode.terms.forEach(t=>/[\\_^]|^.{1,3}$/.test(t[0])?tex(t[0],at):0);need(typeof c.demo==='function',at,'demo must be ()=>import(...)');if(c.demo2)need(c.demo2Title,at,'needs demo2Title');
  for(const q of[...c.practice,...c.job]){const a=at+': '+q.q.slice(0,50);if('num'in q){need(q.why&&q.tol!=null&&isFinite(q.num),a,'number question needs num, tol, why');continue}
    need(q.o?.length>=3,a,'needs 3 options');need(q.o.filter(o=>o[1]).length===1,a,'needs one right answer');need(q.o.every(o=>o[2]),a,'every option needs a why');const r=q.o.find(o=>o[1])[0].length,w=q.o.filter(o=>!o[1]).map(o=>o[0].length);rank[w.filter(x=>x<r).length===w.length?2:w.some(x=>x<r)?1:0]++;ratio+=r/(w.reduce((a,b)=>a+b)/w.length);N++}}
need(Math.max(rank[0],rank[2])<=N*.5,`the right answer is shortest/middle/longest ${rank.join('/')} times. Length must not give it away`);need(ratio/N>.8&&ratio/N<1.25,'right answers are',(ratio/N).toFixed(2),'times as long as wrong ones on average');
// ---- Python: starter runs but fails its check, solution passes, each listed wrong answer is caught ----
const d=mkdtempSync(tmpdir()+'/lab-');let id=0;
const py=src=>new Promise(ok=>{const f=`${d}/x${id++}.py`;writeFileSync(f,src+'\nimport sys as _s,time as _t;print("@cpu",_t.process_time(),file=_s.stderr)\n');const p=spawn('python3',[f],{env:{...process.env,PYTHONPATH:root+'py',PYTHONDONTWRITEBYTECODE:'1',OPENBLAS_NUM_THREADS:'1'}});let out='',err='';p.stdout.on('data',x=>out+=x);p.stderr.on('data',x=>err+=x);p.on('close',code=>ok({code,out,err,ms:Math.round(1000*(err.match(/@cpu (\S+)/)?.[1]??0))}))});
const edit=(c,e,at)=>{for(const[a,b]of e){if(!c.includes(a))fail(at,'edit text not found:',a.slice(0,60));c=c.replace(a,()=>b)}return c};
const labs=new Map(pages.filter(k=>W[k].lab).map(k=>[W[k].lab,k])),jobs=[];
for(const[L,k]of labs){const at=`Python ${k}`;need(L.title&&L.task&&L.after,at,'needs title, task, after');need(Array.isArray(L.hint)&&L.hint.length===3,at,'needs 3 hints');need((L.wrong??[]).length>=(k==='x'?1:2)||n==='2',at,'needs 2 or more wrong answers that the check must catch');
  const sol=edit(L.starter,L.solution,at);jobs.push(async()=>{const a=await py(L.starter),b=await py(L.starter+'\n'+L.check);need(a.code===0,at,'starter crashes:',a.err.slice(-300));need(/AssertionError/.test(b.err),at,'starter should fail the check with a message. Got:',b.err.slice(-200)||'a pass')});
  jobs.push(async()=>{const a=await py(sol+'\n'+L.check);need(a.code===0,at,'solution fails:',a.err.slice(-400));need(a.ms<6000,at,'solution takes',a.ms,'ms of processor time here. In the browser it is several times slower');console.log(`--- ${at}: ${L.title} (${a.ms} ms)\n`+a.out.trimEnd().replace(/^/gm,'    '))});
  for(const w of L.wrong??[])jobs.push(async()=>{const b=await py(edit(sol,w,at)+'\n'+L.check),m=b.err.match(/AssertionError: (.*)/);need(m,at,'accepts or crashes on a wrong answer:',w[0][1].slice(0,60),b.err.slice(-160));if(m)console.log(`    ${at} catches: ${m[1].slice(0,130)}`)})}
await Promise.all([0,1].map(async()=>{while(jobs.length)await jobs.shift()()}));
// ---- demo files parse ----
for(const f of readdirSync(root+'js/demos').filter(f=>f.startsWith(guest?n+'-':`l${n}-`))){const c=spawnSync('node',['--input-type=module','--check'],{input:readFileSync(root+'js/demos/'+f),encoding:'utf8'});need(c.status===0,'js/demos/'+f,'does not parse:',c.stderr.split('\n').slice(0,5).join(' '))}
// ---- demo claims ----
const claims=root+`tests/claims/${guest?n:'l'+n}.mjs`;if(existsSync(claims))await new Promise(ok=>spawn('node',[claims],{stdio:'inherit'}).on('close',c=>{need(c===0,'demo claims failed');ok()}));else fail('missing',claims.replace(root,''));
console.log(bad?`${bad} problems`:`page ${n} ok: ${pages.length} parts, ${N} choice questions, right answer shortest/middle/longest ${rank.join('/')}`);process.exit(bad?1:0);
