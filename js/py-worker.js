// Runs Python off the main thread, so an infinite loop can be stopped by killing the worker.
const V='https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';importScripts(V+'pyodide.js');
const say=(k,d)=>postMessage({k,d}),got=new Set();
// Printed lines go out in batches, and only the first 2,000 are kept, so a print loop cannot freeze the page.
const MAX=2000;let buf=[],sent=0,last=0;const flush=()=>{if(buf.length)say('out',buf.join('\n'));buf=[];last=performance.now()};
const print=s=>{if(++sent<=MAX)buf.push(s);else if(sent===MAX+1)buf.push(`(only the first ${MAX} lines are shown)`);if(buf.length&&performance.now()-last>60)flush()};
const ready=(async()=>{say('status','Downloading Python (first run only)…');const py=await loadPyodide({indexURL:V});say('status','Loading NumPy…');await py.loadPackage('numpy');
  // NumPy's default integer has 32 bits here, so these refuse the 64-bit indices that rng.integers returns. On a laptop the same code runs.
  py.runPython(`
def _fix():
    import functools, numpy as np
    def cast(v): v = np.asarray(v); return v.astype(np.intp) if v.dtype.kind in "iu" else v
    def wrap(name, pos, key):
        f = getattr(np, name)
        @functools.wraps(f)
        def g(*a, **k):
            if len(a) > pos: a = a[:pos] + (cast(a[pos]),) + a[pos + 1:]
            elif key in k: k[key] = cast(k[key])
            return f(*a, **k)
        setattr(np, name, g)
    for n, p, k in [("bincount", 0, "x"), ("repeat", 1, "repeats"), ("take", 1, "indices"), ("put", 1, "ind"), ("choose", 0, "a")]: wrap(n, p, k)
_fix()
del _fix`);
  const r=await fetch('../py/lab.py');if(!r.ok)throw Error('Could not load the exercise helpers');py.FS.writeFile('/home/pyodide/lab.py',await r.text());return py})();
ready.then(()=>say('ready'),e=>say('fatal',String(e.message||e)));
onmessage=async({data:{code,check}})=>{let py;try{py=await ready}catch{return}
  buf=[];sent=0;last=0;py.setStdout({batched:print});py.setStderr({batched:print});
  try{for(const[,m]of(code+check).matchAll(/\b(lab\w+)\b/g))if(/^lab(g?\d+)$/.test(m)&&!got.has(m)){const r=await fetch(`../py/${m}.py`);if(r.ok){py.FS.writeFile(`/home/pyodide/${m}.py`,await r.text());got.add(m)}}
  if(/matplotlib/.test(code)){say('status','Loading matplotlib…');await py.loadPackage('matplotlib')}say('status','Running…');
    py.globals.set('_code',code);py.globals.set('_check',check||'');
    const r=py.runPython(`
import sys, json, traceback, os
os.environ["MPLBACKEND"] = "AGG"
def _go():
    import importlib, lab
    importlib.invalidate_caches()
    lab._draws.clear()
    ns, res = {"__name__": "__main__"}, {"ok": True, "pass": None, "err": "", "figs": []}
    def tidy(tag):
        t, e, tb = sys.exc_info(); src = _code.split(chr(10))
        rows = [f"  line {f.lineno}: {src[f.lineno-1].strip() if f.lineno <= len(src) else ''}".rstrip() for f in traceback.extract_tb(tb) if f.filename == "your code"]
        if t is SyntaxError or issubclass(t, SyntaxError): rows = [f"  line {e.lineno}: {(e.text or '').strip()}"]
        return "\\n".join(rows[-4:] + [f"{t.__name__}: {e.msg if isinstance(e, SyntaxError) else e}"])
    try:
        exec(compile(_code, "your code", "exec"), ns)
    except BaseException:
        res["ok"], res["err"] = False, tidy("code")
    if res["ok"] and _check:
        try:
            exec(compile(_check, "check", "exec"), ns); res["pass"] = True
        except AssertionError as e:
            res["pass"], res["err"] = False, str(e) or "Not quite yet."
        except BaseException:
            res["pass"], res["err"] = False, "The check could not run your function.\\n" + tidy("check")
    if "matplotlib.pyplot" in sys.modules:
        import io, base64, matplotlib.pyplot as plt
        for n in plt.get_fignums():
            b = io.BytesIO(); plt.figure(n).savefig(b, format="png", dpi=110, bbox_inches="tight"); res["figs"].append(base64.b64encode(b.getvalue()).decode())
        plt.close("all")
    res["draws"] = lab._draws
    return json.dumps(res)
_go()`);flush();say('done',JSON.parse(r))}catch(e){flush();say('done',{ok:false,pass:null,err:String(e.message||e).split('\n').slice(-3).join('\n'),figs:[],draws:[]})}};
