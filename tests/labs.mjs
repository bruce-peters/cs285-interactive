// Every starter must run but fail its check. Every solution must pass.
import {labs} from '../js/content/labs2.js';import {spawnSync} from 'child_process';import {writeFileSync,mkdtempSync} from 'fs';import {tmpdir} from 'os';
const d=mkdtempSync(tmpdir()+'/lab-');let bad=0;
for(const[k,l]of Object.entries(labs))for(const s of['starter','solution']){let c=l.starter;if(s==='solution')for(const[a,b]of l.solution){if(!c.includes(a))throw Error(k+' solution does not match starter');c=c.replace(a,()=>b)}
  const run=x=>{writeFileSync(d+'/x.py',x);return spawnSync('python3',[d+'/x.py'],{encoding:'utf8',env:{...process.env,PYTHONPATH:new URL('../py',import.meta.url).pathname}})};
  const a=run(c),b=run(c+l.check),good=a.status===0&&(s==='solution'?b.status===0:/AssertionError/.test(b.stderr));bad+=!good;
  console.log(good?'ok  ':'FAIL',k,s,good?'':a.stderr+b.stderr);if(s==='solution')console.log(a.stdout.trimEnd().replace(/^/gm,'       '))}
process.exit(bad?1:0)
