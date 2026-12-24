"""Runs programs and notes the real type of every value that has a .name after it. Used by tests/pyhelp.mjs.
Reads [[id, program], ...] from stdin, prints {id: [[end line, end column, name, [types]], ...]}."""
import ast, contextlib, io, json, os, sys, types, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../py")); sys.dont_write_bytecode = True
import numpy as np
warnings.filterwarnings("ignore")


def kind(v):
    if isinstance(v, (np.ndarray, np.generic)): return "ndarray"
    if isinstance(v, np.random.Generator): return "Generator"
    if isinstance(v, types.ModuleType): return "=" + v.__name__.replace("numpy", "np")
    if isinstance(v, np.ufunc): return ">np.add"
    for t in (list, str, set, dict):
        if isinstance(v, t): return t.__name__
    m = type(v).__module__
    return {"builtins": "", "__main__": "!"}.get(m, m + ".") + type(v).__name__


class Watch(ast.NodeTransformer):
    def visit_Attribute(self, n):
        self.generic_visit(n)
        n.value = ast.copy_location(ast.Call(ast.Name("_note", ast.Load()), [n.value, ast.Constant(n.end_lineno), ast.Constant(n.end_col_offset), ast.Constant(n.attr)], []), n.value)
        return n


out = {}
for name, code in json.load(sys.stdin):
    seen = {}

    def _note(v, line, col, attr): seen.setdefault((line, col, attr), set()).add(kind(v)); return v
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(ast.fix_missing_locations(Watch().visit(ast.parse(code))), name, "exec"), {"__name__": "__main__", "_note": _note})
    out[name] = [[*k, sorted(v)] for k, v in seen.items()]
print(json.dumps(out))
