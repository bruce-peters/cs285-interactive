"""Builds models/panda.glb from the MuJoCo Menagerie Franka Panda (Apache-2.0).
Usage: python3 tools/build_panda.py <folder with panda.xml and obj/>   needs: numpy trimesh fast-simplification
One node per link, meshes in that link's own frame. Joint positions and limits live in js/robot.js."""
import json, struct, sys, os, xml.etree.ElementTree as ET
import numpy as np, trimesh, fast_simplification
src = sys.argv[1]; KEEP = 0.42; CREASE = np.cos(np.radians(38))
root = ET.parse(f"{src}/panda.xml").getroot()
links = {}
for b in root.iter("body"):
    if b.get("name") == "right_finger": continue
    for g in b.findall("geom"):
        if g.get("class") == "visual": links.setdefault(b.get("name"), {}).setdefault(g.get("material"), []).append(g.get("mesh"))
mats = {"white": ([.93, .93, .92], .38), "off_white": ([.83, .845, .85], .42), "black": ([.035, .036, .04], .5), "green": ([.05, .75, .2], .4), "light_blue": ([.039, .39, .6], .4)}
names = list(mats); bin_ = bytearray(); views, acc, meshes, nodes = [], [], [], []

def put(a, target=None):
    while len(bin_) % 4: bin_.append(0)
    v = {"buffer": 0, "byteOffset": len(bin_), "byteLength": a.nbytes}
    if target: v["target"] = target
    bin_.extend(a.tobytes()); views.append(v); return len(views) - 1

def shade(V, F):
    """Smooth normals except across sharp edges, like the real molded shells."""
    t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); L = np.linalg.norm(n, axis=1); ok = L > 1e-14; F, n, L = F[ok], n[ok], L[ok]
    u = n / L[:, None]; inc = [[] for _ in V]
    for i, f in enumerate(F):
        for v in f: inc[v].append(i)
    P, N, I, seen = [], [], [], {}
    for i, f in enumerate(F):
        for v in f:
            k = np.array(inc[v]); s = n[k[u[k] @ u[i] > CREASE]].sum(0); s = np.round(s / (np.linalg.norm(s) + 1e-20) * 127).astype(np.int8); key = (v, *s)
            if key not in seen: seen[key] = len(P); P.append(V[v]); N.append(s)
            I.append(seen[key])
    return np.array(P), np.array(N, np.int8), np.array(I, np.uint32)

total = 0
for link, groups in links.items():
    parts = []
    for m, files in groups.items():
        Vs, Fs, o = [], [], 0
        for f in files:
            t = trimesh.load(f"{src}/obj/{f}.obj", force="mesh", process=False); t = trimesh.Trimesh(t.vertices, t.faces, process=False); t.merge_vertices(merge_norm=True, merge_tex=True)
            V, F = np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.int32)
            if len(F) > 300: V, F = fast_simplification.simplify(V, F, 1 - KEEP)
            Vs.append(V); Fs.append(F + o); o += len(V)
        parts.append((m, *shade(np.concatenate(Vs), np.concatenate(Fs))))
    allp = np.concatenate([p[1] for p in parts]); c = (allp.min(0) + allp.max(0)) / 2; s = float(np.abs(allp - c).max()); prims = []
    for m, P, N, I in parts:
        q = np.zeros((len(P), 4), np.int16); q[:, :3] = np.round((P - c) / s * 32767); n = np.zeros((len(N), 4), np.int8); n[:, :3] = N; total += len(I) // 3
        vp = put(q, 34962); views[vp]["byteStride"] = 8; vn = put(n, 34962); views[vn]["byteStride"] = 4
        small = len(P) < 65536; vi = put(I.astype(np.uint16) if small else I, 34963); lo, hi = q[:, :3].min(0), q[:, :3].max(0)
        acc += [{"bufferView": vp, "componentType": 5122, "normalized": True, "count": len(P), "type": "VEC3", "min": lo.tolist(), "max": hi.tolist()},
                {"bufferView": vn, "componentType": 5120, "normalized": True, "count": len(P), "type": "VEC3"}, {"bufferView": vi, "componentType": 5123 if small else 5125, "count": len(I), "type": "SCALAR"}]
        prims.append({"attributes": {"POSITION": len(acc) - 3, "NORMAL": len(acc) - 2}, "indices": len(acc) - 1, "material": names.index(m)})
    meshes.append({"primitives": prims}); nodes.append({"name": link, "mesh": len(meshes) - 1, "translation": c.tolist(), "scale": [s] * 3})
while len(bin_) % 4: bin_.append(0)
g = {"asset": {"version": "2.0", "copyright": "Franka Emika Panda, MuJoCo Menagerie, Apache-2.0. Meshes merged and simplified."}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"], "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
     "nodes": nodes, "meshes": meshes, "materials": [{"name": k, "pbrMetallicRoughness": {"baseColorFactor": [*c, 1], "roughnessFactor": r, "metallicFactor": 0}} for k, (c, r) in mats.items()], "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(bin_)}]}
j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
out = os.path.join(os.path.dirname(__file__), "../models/panda.glb")
open(out, "wb").write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(bin_)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_))
print(list(links), total, "triangles", os.path.getsize(out) // 1024, "KB")
