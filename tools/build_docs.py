"""Builds js/content/pydocs.json, the reference behind autocomplete, hover help and the Docs tab of the Python editor.
Usage: python3 tools/build_docs.py [--check]    needs: Python 3.12, numpy==1.26.4 (what the site runs), internet for the link lists

Three sources: docs/python-methods.txt (plain explanations, every example is run here), NumPy and Python themselves
(signatures and one-line summaries), and py/lab*.py (signatures and docstrings of the course helpers).
--check only says whether the file is up to date.
"""
import ast, builtins, collections, doctest, glob, inspect, itertools, json, os, re, sys, urllib.request, zlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/js/content/pydocs.json"
assert np.__version__ == "1.26.4", "The site runs NumPy 1.26.4. Install that version to build the docs."
D = {}


def pages(url):
    """Names that have a page in an online manual, with the address of the page."""
    raw = urllib.request.urlopen(urllib.request.Request(url + "objects.inv", headers={"User-Agent": "docs-builder"}), timeout=40).read()
    out = {}
    for line in zlib.decompress(raw.split(b"\n", 4)[4]).decode().splitlines():
        m = re.match(r"(.+?)\s+(py:\S+)\s+-?\d+\s+(\S*)\s", line + " ")
        if m: out[m[1]] = url + m[3].replace("$", m[1])
    return out


NP, PY = pages("https://numpy.org/doc/1.26/"), pages("https://docs.python.org/3.12/")
clean = lambda s: re.sub(r"\s+", " ", re.sub(r":\w+:`~?([^`<]*?)(?:\s*<[^>]*>)?`", r"\1", s).replace("``", "").replace("`", "")).strip()


def summary(doc, name):
    """First sentence of a docstring that is not the signature."""
    for part in re.split(r"\n\s*\n", (doc or "").strip()):
        part = clean(part)
        if not part or re.match(rf"(\w+ = )?(\w+\.)*{re.escape(name)}\(.*\)( -> .*)?$", part) or part.startswith(".. "): continue
        part = re.sub(rf"^(\w+\.)*{re.escape(name)}\([^)]*\)( -> \S+)? ", "", part)
        return re.split(r"(?<=[a-z)\]])\.\s", part)[0].rstrip(".")[:160] + "."
    return ""


def signature(f, name, drop=("self", "like", "subok")):
    """The arguments as text. Falls back to the first line of the docstring, which is where NumPy's C functions keep it."""
    if isinstance(f, np.ufunc): return f"({', '.join(['x1', 'x2'][:f.nin] if f.nin > 1 else ['x'])})"
    try:
        text = str(inspect.signature(f)).split(" -> ")[0][1:-1]
    except (ValueError, TypeError):
        doc = (f.__doc__ or "").strip(); m = re.search(rf"(?:^|[\s.]){re.escape(name)}\(", doc[:300]); depth, end = 1, m.end() if m else 0
        if not m: return "()" if callable(f) else ""
        while depth: depth += {"(": 1, ")": -1}.get(doc[end], 0); end += 1
        text = re.sub(r"\s+", " ", doc[m.end():end - 1]).replace("[", "").replace("]", "")
    text = re.sub(r"<class '([\w.]+)'>", r"\1", re.sub(r"<[\w.]+ object at \w+>", "None", text.replace("<no value>", "None")))
    try: args = ast.parse(f"def f({text}): pass").body[0].args
    except SyntaxError: return f"({text})"
    pos, out = args.posonlyargs + args.args, []
    for a, d in zip(pos, [None] * (len(pos) - len(args.defaults)) + args.defaults): out.append((a.arg, a.arg + (f"={ast.unparse(d)}" if d else "")))
    if args.vararg: out.append(("", "*" + args.vararg.arg))
    for a, d in zip(args.kwonlyargs, args.kw_defaults): out.append((a.arg, a.arg + (f"={ast.unparse(d)}" if d else "")))
    return "(" + ", ".join(t for a, t in out if a not in drop) + ")"


# NumPy and Python say nothing short about these.
LINES = {"np.euler_gamma": "Euler's constant, 0.5772...", "np.newaxis": "The same as None: adds an axis of length 1 in an index.", "ndarray.dot": "Matrix product. The same as a @ b.",
         "dict.clear": "Removes everything.", "dict.copy": "A new dictionary with the same items.", "dict.update": "Adds the items of another dictionary, replacing keys that exist.",
         "py.super": "The parent class, for calling its methods.", "py.type": "The type of a value.", "itertools.repeat": "Gives the same value again and again.", "math.pi": "3.14159...", "math.inf": "Infinity.", "itertools.chain": "Goes through several lists one after the other.",
         "set.pop": "Takes any one item out and returns it."}
ARGS = {**{f"set.{n}": "(x)" for n in ("add", "discard", "remove", "isdisjoint")}, "ndarray.dot": "(b)", "py.dir": "(object)", "py.vars": "(object)", "py.iter": "(iterable)", "py.frozenset": "(iterable)",
        **{f"set.{n}": "(*others)" for n in ("union", "update", "difference", "difference_update", "intersection", "intersection_update", "symmetric_difference", "symmetric_difference_update")},
        **{f"np.{n}": "(x)" for n in ("float32", "float64", "int32", "int64", "bool_")}}


def add(key, s, d, k="f", u="", **more):
    """u is the page in the manual, shortened: N = numpy.org, P = docs.python.org. js/pyhelp.js puts it back together."""
    u = re.sub(r"(generated/(.+)\.html)#\2$", r"\1", u.replace("https://numpy.org/doc/1.26/", "N").replace("https://docs.python.org/3.12/", "P"))
    s = s.replace("()", ARGS.get(key, "()"))
    D[key] = {"s": s, "d": d or LINES.get(key, ""), "k": k, **{a: b for a, b in {"u": u, **more}.items() if b}}


def shape(v):
    """Type and short value of a constant."""
    if isinstance(v, np.ndarray): return "ndarray", np.array2string(v, separator=", ") if v.size <= 4 else f"array with shape {v.shape}"
    if type(v).__module__.startswith("lab"): return f"{type(v).__module__}.{type(v).__name__}", ""
    return {"range": "list", "int": "", "float": ""}.get(type(v).__name__, type(v).__name__), repr(v) if len(repr(v)) < 90 else ""


# NumPy and Python. Only names that have a page in the manual.
for mod, obj in (("np", np), ("np.linalg", np.linalg), ("np.random", np.random)):
    full = mod.replace("np", "numpy", 1)
    for n in dir(obj):
        f = getattr(obj, n)
        if n.startswith("_") or f"{full}.{n}" not in NP or inspect.ismodule(f) or isinstance(f, type) and issubclass(f, Warning): continue
        if isinstance(f, type) and issubclass(f, np.generic) and n not in ("float32", "float64", "int32", "int64", "bool_"): continue
        if n in ("Inf", "Infinity", "NAN", "NINF", "NZERO", "NaN", "PINF", "PZERO", "infty", "geterrobj", "seterrobj"): continue      # old spellings
        if mod == "np.random" and n not in ("default_rng", "Generator"): continue      # the old random functions
        value = isinstance(f, (float, int, type(None)))
        add(f"{mod}.{n}", f"{mod}.{n}" + ("" if value else signature(f, n)), "" if value else summary(f.__doc__, n), "v" if value else "f", u=NP[f"{full}.{n}"])
for owner, cls, book, path in (("Generator", np.random.Generator, NP, "numpy.random.Generator"), ("ndarray", np.ndarray, NP, "numpy.ndarray"),
                               ("list", list, PY, "list"), ("dict", dict, PY, "dict"), ("str", str, PY, "str"), ("set", set, PY, "frozenset")):
    for n in dir(cls):
        if n.startswith("_") or f"{path}.{n}" not in book: continue
        f = getattr(cls, n)
        add(f"{owner}.{n}", f"{owner}.{n}" + (signature(f, n) if callable(f) else ""), summary(f.__doc__, n), "f" if callable(f) else "v", u=book[f"{path}.{n}"])
for n in dir(builtins):
    f = getattr(builtins, n)
    if n[0] != "_" and callable(f) and n in PY and not (isinstance(f, type) and issubclass(f, BaseException)) and n not in ("copyright", "credits", "license", "exit", "quit", "help", "breakpoint", "input", "open", "exec", "eval", "compile"):
        add(f"py.{n}", n + signature(f, n), summary(f.__doc__, n), u=PY[n])
for m, names in (("collections", ("defaultdict", "Counter", "deque")), ("itertools", ("product", "permutations", "combinations", "accumulate", "chain", "count", "repeat")),
                 ("math", ("sqrt", "exp", "log", "sin", "cos", "tan", "atan2", "hypot", "floor", "ceil", "pi", "inf", "isclose", "comb"))):
    M = __import__(m)
    for n in names:
        f = getattr(M, n)
        add(f"{m}.{n}", f"{m}.{n}" + (signature(f, n) if callable(f) else ""), summary(f.__doc__, n) if callable(f) else "", "f" if callable(f) else "v", u=PY[f"{m}.{n}"])

# The course helpers.
sys.path.insert(0, f"{ROOT}/py"); sys.dont_write_bytecode = True
for file in sorted(glob.glob(f"{ROOT}/py/lab*.py"), key=lambda f: int(re.sub(r"\D", "", os.path.basename(f)) or 0)):
    mod = os.path.basename(file)[:-3]; tree = ast.parse(open(file).read()); M = __import__(mod)
    add(mod, f"import {mod}", ast.get_docstring(tree).split("\n")[0], "m", m="\n".join(ast.get_docstring(tree).split("\n")[1:]).strip())
    sig = lambda n: "(" + ", ".join(a for a in ast.unparse(n.args).split(", ") if a != "self") + ")"

    def described(n, key):
        doc = ast.get_docstring(n); assert doc, f"{key} has no docstring"
        a, _, b = clean(doc).partition(". ")
        return (a.rstrip(".") + ".", b)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name[0] != "_":
            d, m = described(n, f"{mod}.{n.name}"); add(f"{mod}.{n.name}", f"{mod}.{n.name}" + sig(n), d, m=m)
        if isinstance(n, ast.ClassDef):
            key = f"{mod}.{n.name}"; init = [f for f in n.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"]
            d, m = described(n, key); add(key, key + (sig(init[0]) if init else "()"), d, "c", m=m)
            for f in n.body:
                if isinstance(f, ast.FunctionDef) and f.name[0] != "_": d, m = described(f, f"{key}.{f.name}"); add(f"{key}.{f.name}", f"{key}.{f.name}" + sig(f), d, m=m)
        if isinstance(n, ast.Assign):
            for t in ast.walk(ast.Tuple(n.targets)):
                if isinstance(t, ast.Name) and t.id[0] != "_": ty, v = shape(getattr(M, t.id)); add(f"{mod}.{t.id}", f"{mod}.{t.id}", "", "v", t=ty, v=v)

# The plain explanations go on top. Every example has to print exactly what the file says.
runner, count = doctest.DocTestRunner(verbose=False), 0
for i, block in enumerate(re.split(r"^== ", re.sub(r"^#.*\n", "", open(f"{ROOT}/docs/python-methods.txt").read(), flags=re.M), flags=re.M)[1:]):
    sig_, _, rest = block.partition("\n"); key = re.match(r"[\w.]+", sig_)[0]
    text, _, ex = rest.partition(">>>"); lines = [t for t in text.strip().split("\n") if t]
    assert 1 <= len(lines) <= 2, f"{key}: one short line, then at most one longer line"
    if ex:
        test = doctest.DocTestParser().get_doctest(">>>" + ex, {"np": np}, key, "python-methods.txt", 0); count += len(test.examples); runner.run(test)
    old = D.get(key, {})
    lab = key.startswith("lab"); assert not lab or old or key.count(".") == 2, f"{key} is not in py/"
    if not lab: assert ex, f"{key} has no example"
    url = old.get("u") or {"np.add.at": NP["numpy.ufunc.at"], "np.c_": NP["numpy.c_"], "np.abs": NP["numpy.absolute"], "np.r_": NP["numpy.r_"], "topic.broadcasting": "https://numpy.org/doc/1.26/user/basics.broadcasting.html"}.get(key, "https://docs.python.org/3.12/tutorial/datastructures.html#more-on-lists" if key.startswith("list.") else "")
    if "(" in sig_ and old and not lab:    # argument names must be real ones
        real = set(re.findall(r"\w+", old["s"])); mine = re.findall(r"[(,] ?\*?(\w+)", sig_)
        odd = [a for a in mine if a not in real and not (re.match(r"x\d?$", a) or a in SHORT.get(key, ()))] if (SHORT := {"np.c_": "ab", "np.r_": "ab", "np.concatenate": ("arrays",), "np.stack": ("arrays",)}) else []
        if odd and not key.startswith(("py.", "list.", "dict.", "str.", "collections.", "itertools.", "ndarray.")): print("argument name differs:", key, odd, "|", old["s"])
    kind = old.get("k", "f" if "(" in sig_ else "v")
    add(key, sig_.replace("py.", "", 1) if key.startswith("py.") else {"topic.axis": "axis=0, axis=1", "topic.broadcasting": "Broadcasting"}.get(key, sig_), lines[0], kind,
        m=lines[1] if len(lines) > 1 else "", x=(">>>" + ex).strip() if ex else "", u=url, t=old.get("t"), v=old.get("v"), n=i + 1)
assert not runner.summarize(verbose=False).failed, "an example does not print what the file says"
missing = [k for k, v in D.items() if not v["d"]]; assert not missing, f"no description: {missing}"

text = "{\n" + ",\n".join(f"{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(',', ':'))}" for k, v in D.items()) + "\n}\n"
if "--check" in sys.argv: sys.exit(0 if open(OUT).read() == text else "js/content/pydocs.json is out of date. Run python3 tools/build_docs.py")
open(OUT, "w").write(text); print(len(D), "names,", count, "examples run,", len(text) // 1024, "KB")
