"""blender -b -P driver_glove_prep.py -- glove.glb out.npz : weld the racing glove (Objaverse 8b1646c6, 'Racing gloves' by layne, CC-BY), export verts (m), tris, per-corner uv.
Frame: right hand, fingers +Z, back of hand +Y, thumb +X, wrist crease at the origin."""
import bpy, bmesh, sys, numpy as np
a = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a[0])
o = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
me = o.data
me.transform(o.matrix_world)
bm = bmesh.new()
bm.from_mesh(me)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.004)
bmesh.ops.triangulate(bm, faces=bm.faces)
bm.verts.ensure_lookup_table()
bnd = [e for e in bm.edges if e.is_boundary]
print("GLOVE welded", len(bm.verts), len(bm.faces), "boundary", len(bnd), "nonmanifold", sum(not e.is_manifold for e in bm.edges))
uvl = bm.loops.layers.uv.active
V = np.array([v.co for v in bm.verts])
F = np.array([[l.vert.index for l in f.loops] for f in bm.faces])
UV = np.array([[tuple(l[uvl].uv) for l in f.loops] for f in bm.faces])
z = V[:, 2]
for zz in range(-23, 6, 1):
    m = abs(z - zz) < .25
    if m.any():
        print("SLICE", zz, "x", V[m, 0].min().round(2), V[m, 0].max().round(2), "y", V[m, 1].min().round(2), V[m, 1].max().round(2), "n", m.sum())
np.savez(a[1], V=V, F=F, UV=UV)
