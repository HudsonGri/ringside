"""Every outside file a scene needs. blender -b SCENE -P deps.py -- out=list.txt : one path per line (absolute), sequences expanded"""
import bpy, os, sys, re, glob
out = next(q[4:] for q in sys.argv if q.startswith("out=")); S = {bpy.data.filepath}; miss = []
def add(p, why):
    p = os.path.normpath(bpy.path.abspath(p))
    if os.path.isfile(p): S.add(p)
    else: miss.append((why, p))
def seq(p, why):
    p = os.path.normpath(bpy.path.abspath(p)); d, b = os.path.split(p); m = list(re.finditer(r"\d+", b))
    if not m: return add(p, why)
    a, z = m[-1].span(); g = [q for q in glob.glob(os.path.join(glob.escape(d), b[:a] + "[0-9]"*(z - a) + b[z:]))]
    if g: S.update(g)
    else: miss.append((why, p))
for i in bpy.data.images:
    if i.packed_file or i.source in ("GENERATED", "VIEWER") or not i.filepath or not i.users: continue
    (seq if i.source == "SEQUENCE" else add)(i.filepath, "image " + i.name)
    if i.source == "TILED": [S.add(q) for q in glob.glob(os.path.normpath(bpy.path.abspath(i.filepath)).replace("<UDIM>", "*"))]
for v in bpy.data.volumes: (seq if v.is_sequence else add)(v.filepath, "volume " + v.name)
for o in bpy.data.objects:
    for m in o.modifiers:
        if m.type == "MESH_CACHE" and m.filepath: add(m.filepath, "cache " + o.name)
for c in bpy.data.cache_files: add(c.filepath, "cachefile")
for l in bpy.data.libraries: add(l.filepath, "library")
for f in bpy.data.fonts:
    if f.filepath not in ("", "<builtin>") and not f.packed_file: add(f.filepath, "font")
open(out, "w").write("\n".join(sorted(S)) + "\n"); tot = sum(os.path.getsize(p) for p in S); print("DEPS", len(S), "files", round(tot/1e9, 2), "GB; missing", len(miss), miss[:12])
g = {}
for p in S: k = os.path.dirname(p).replace(os.path.expanduser("~/ring/"), ""); g[k] = g.get(k, 0) + os.path.getsize(p)
for k, v in sorted(g.items(), key=lambda q: -q[1])[:18]: print("  DIR", k, round(v/1e6), "MB")
