"""blender -b -P driver_glove_uv.py : cut the glove along its side seams (back / palm pieces like a sewn glove), unwrap, pack. -> driver/glove_uv.npz
also stores per-vertex fields used for painting: d (height above the finger mid-plane, m), digit id, position along the digit"""
import bpy, bmesh, os, sys, math
import numpy as np
R = os.path.expanduser("~/ring")
g = np.load(R + "/driver/grip.npz")
fld = np.load(R + "/driver/glove_fields.npz")
V, F, d = g["rest"], g["F"], fld["d"]
fs = d[F].mean(1) > 0
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new("g")
me.from_pydata(V.tolist(), [], F.tolist())
o = bpy.data.objects.new("g", me)
bpy.context.scene.collection.objects.link(o)
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
n = 0
for e in bm.edges:
    if len(e.link_faces) == 2:
        a, b = (f.index for f in e.link_faces)
        e.seam = bool(fs[a] != fs[b])
        n += e.seam
bm.to_mesh(me)
me.uv_layers.new(name="UV")
bpy.context.view_layer.objects.active = o
o.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", fill_holes=False, correct_aspect=False, margin=0.0, iterations=30, no_flip=True)
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.uv.pack_islands(rotate=True, margin=0.004)
bpy.ops.object.mode_set(mode="OBJECT")
u = np.empty(len(me.loops) * 2, np.float32)
me.uv_layers["UV"].data.foreach_get("uv", u)
U = u.reshape(-1, 3, 2).astype(float)
P = V[F]
a3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
e1, e2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
a2 = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
A = math.sqrt(a3.sum() / np.abs(a2).sum())
r = np.abs(a2) * A * A / np.maximum(a3, 1e-12)
print("GUV seams", n, "metres per uv", round(A, 4), "area ratio 2/50/98", np.percentile(r, [2, 50, 98]).round(3), "flipped", int((a2 < 0).sum()), "range", U.reshape(-1, 2).min(0).round(3), U.reshape(-1, 2).max(0).round(3))
np.savez(R + "/driver/glove_uv.npz", UV=U.astype(np.float32), A=A)
