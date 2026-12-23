"""List loose parts of the merged interior meshes (car frame). blender -b scenes/ego_base.blend -P cockpit_parts.py -- [minfaces]"""
import bpy, sys
import numpy as np
mf = int(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else 60
def islands(me):
    n = len(me.vertices); par = np.arange(n); co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    # weld by position first: glTF splits vertices on uv/normal seams
    key = np.round(co * 20000).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); m = inv.max() + 1; par = np.arange(m)
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for e in me.edges:
        a, b = find(inv[e.vertices[0]]), find(inv[e.vertices[1]])
        if a != b: par[b] = a
    lab = np.array([find(i) for i in range(m)])[inv]; return lab, co
for name in ("Interior_Interior_0", "Interior_Darker Metal_0", "Window base_Glossy Black_0", "Sticker_Sticker_0", "Display_Display_0", "Seam_Logo on Seats_0"):
    o = bpy.data.objects[name]; me = o.data; lab, co = islands(me); fl = np.array([lab[p.vertices[0]] for p in me.polygons]); u, c = np.unique(fl, return_counts=True)
    print("##", name, "islands", len(u)); i = np.argsort(-c)
    for k in i:
        if c[k] < mf: continue
        q = co[lab == u[k]]; print(f"  id {u[k]:6d} faces {c[k]:5d}  min {np.round(q.min(0), 3)}  max {np.round(q.max(0), 3)}")
