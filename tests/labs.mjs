// Every starter must run but fail its check. Every solution must pass.
import {labs} from '../js/content/labs2.js';import {spawnSync} from 'child_process';import {writeFileSync,mkdtempSync} from 'fs';import {tmpdir} from 'os';
const d=mkdtempSync(tmpdir()+'/lab-');let bad=0;
for(const[k,l]of Object.entries(labs))for(const s of['starter','solution']){let c=l.starter;if(s==='solution')for(const[a,b]of l.solution){if(!c.includes(a))throw Error(k+' solution does not match starter');c=c.replace(a,()=>b)}
  const run=x=>{writeFileSync(d+'/x.py',x);return spawnSync('python3',[d+'/x.py'],{encoding:'utf8',env:{...process.env,PYTHONPATH:new URL('../py',import.meta.url).pathname}})};
  const a=run(c),b=run(c+l.check),good=a.status===0&&(s==='solution'?b.status===0:/AssertionError/.test(b.stderr));bad+=!good;
  console.log(good?'ok  ':'FAIL',k,s,good?'':a.stderr+b.stderr);if(s==='solution')console.log(a.stdout.trimEnd().replace(/^/gm,'       '))}
// Common wrong answers must not pass.
const wrong={clone:[['np.linalg.lstsq(X, A','np.linalg.lstsq(X[:3], A[:3]']],bins:[['bins=n_bins, range','bins=24, range'],['rng.choice(n_bins,','rng.choice(24,']],
  dagger:[[['lab.rollout(policy, seed=i)','lab.rollout(lab.expert, seed=i)']],[['        policy = lab.fit(S, A)\n    return','    policy = lab.fit(S, A)\n    return']],[['lab.rollout(policy, seed=i)','np.random.default_rng(i).uniform(-1.4, 1.4, (100, 2))']],[['lab.expert(visited)','np.array([policy(s) for s in visited])']]]};
for(const[k,v]of Object.entries(wrong))for(const w of Array.isArray(v[0][0])?v:[v]){let c=labs[k].starter;for(const[a,b]of[...labs[k].solution,...w]){if(!c.includes(a))throw Error(k+': '+a);c=c.replace(a,()=>b)}
  writeFileSync(d+'/x.py',c+labs[k].check);const b=spawnSync('python3',[d+'/x.py'],{encoding:'utf8',env:{...process.env,PYTHONPATH:new URL('../py',import.meta.url).pathname}}),good=/AssertionError/.test(b.stderr);bad+=!good;console.log(good?'ok  ':'FAIL',k,'rejects wrong answer:',(b.stderr.match(/AssertionError: (.*)/)||[])[1]??b.stderr.slice(-200))}
process.exit(bad?1:0)
