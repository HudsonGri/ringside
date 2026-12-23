"""Surfaces around the driver as plain triangle meshes for clearance tests: car frame, metres, Z up. blender -b --factory-startup -P cockpit_collide.py -- OUT.npz [cockpit.blend]
<part>_V (n,3 float32), <part>_F (m,3 int32); parts: seat console wheel paddle_R paddle_L cage headliner door dash socket. more than 60k triangles are collapsed; the largest deviation is printed"""
import bpy, sys, os, numpy as np
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index("--") + 1:]; f = a[1] if len(a) > 1 else os.path.expanduser("~/ring/out/cockpit.blend")
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(f) as (s, d): d.collections = ["COCKPIT"]
bpy.context.scene.collection.children.link(d.collections[0]); bpy.context.view_layer.update(); R = bpy.data.objects["EGO_ROOT"].matrix_world.inverted(); T = {}
for o in d.collections[0].all_objects:
    if o.type != "MESH" or not o.data.polygons: continue
    me = o.data; me.calc_loop_triangles(); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); m = np.array(R @ o.matrix_world); v = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]; t = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", t); T[o.name] = (v.astype(np.float32), t.reshape(-1, 3), {c.name for c in o.users_collection})
def pick(test, box=None, near=None):
    """triangles of the objects that pass test(name, collections), optionally only those whose centre lies in box or within near = (points, radius)"""
    VV, FF, n, used = [], [], 0, []
    for k, (v, t, c) in T.items():
        if not test(k, c): continue
        q = v[t].mean(1); m = np.ones(len(t), bool)
        if box is not None: m &= ((q >= np.array(box[0])) & (q <= np.array(box[1]))).all(1)
        if near is not None: m &= np.min([np.linalg.norm(q - np.array(p), axis=1) for p in near[0]], 0) < near[1]
        if not m.any(): continue
        u, i = np.unique(t[m], return_inverse=True); VV.append(v[u]); FF.append(i.reshape(-1, 3) + n); n += len(u); used.append(k)
    return (np.concatenate(VV), np.concatenate(FF).astype(np.int32), used) if VV else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), [])
base = lambda k: k.startswith(("Interior_", "Inner ", "Body_", "Door_")); thin = lambda k: k.startswith(("DIRT", "DUST", "CRUMBS", "LINT", "GLASS", "BUG", "CHIP", "STK_")); drv = [(-.36, y, z) for y in (-.35, -.05, .25, .55) for z in (.35, .65, .95)]
PARTS = dict(
    seat=pick(lambda k, c: "SEAT" in " ".join(c).upper(), box=((-.85, -.75, .0), (-.03, .75, 1.25))), console=pick(lambda k, c: not thin(k) and (k.startswith("Interior_") or "CK_DASH" in c) and not k.startswith(("WHEEL", "PADDLE", "STALK", "DOOR", "PEDAL")), box=((-.14, -.40, .10), (.32, .80, .74))), wheel=pick(lambda k, c: k.startswith(("WHEEL", "HUB", "SPOKE", "BADGE")) or (bpy.data.objects[k].parent and bpy.data.objects[k].parent.name in ("WHEEL_SPACE", "STEER_PIVOT"))),
    paddle_R=pick(lambda k, c: k == "PADDLE_R"), paddle_L=pick(lambda k, c: k == "PADDLE_L"), cage=pick(lambda k, c: "CK_CAGE" in c, near=(drv, .60)), headliner=pick(lambda k, c: base(k), box=((-.80, -.60, .92), (.15, .62, 1.30))), door=pick(lambda k, c: k.startswith(("Inner door left", "DOOR_", "SPK_", "NET")) or k.startswith("Interior_"), box=((-1.05, -.60, .15), (-.60, 1.05, .98))), dash=pick(lambda k, c: not thin(k) and (k.startswith("Interior_") or "CK_DASH" in c) and not k.startswith(("WHEEL", "PADDLE", "DOOR", "PEDAL")), box=((-.80, .30, .40), (-.02, 1.05, .86))), socket=pick(lambda k, c: k.startswith("INTERCOM")))
out = {}
for k, (v, t, used) in PARTS.items():
    n0 = len(t); dev = 0.0
    if n0 > 60000:
        me = bpy.data.meshes.new(k); me.from_pydata(v.tolist(), [], t.tolist()); o = bpy.data.objects.new(k, me); bpy.context.scene.collection.objects.link(o); w = o.modifiers.new("w", "WELD"); w.merge_threshold = 1e-5; m = o.modifiers.new("d", "DECIMATE"); m.ratio = 58000 / n0; m.use_collapse_triangulate = True; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; e.calc_loop_triangles(); v2 = np.array([q.co[:] for q in e.vertices], np.float32); t2 = np.array([q.vertices[:] for q in e.loop_triangles], np.int32); bv = BVHTree.FromPolygons([V(q) for q in v2.tolist()], t2.tolist()); r = np.random.default_rng(1).choice(len(v), min(6000, len(v)), False); dev = max(bv.find_nearest(V(v[i].tolist()))[3] for i in r); v, t = v2, t2
    out[k + "_V"], out[k + "_F"] = v.astype(np.float32), t.astype(np.int32); print("CO", k, "tris", n0, "->", len(t), "max dev mm %.2f" % (1000 * dev), "box", v.min(0).round(2).tolist() if len(v) else None, v.max(0).round(2).tolist() if len(v) else None, "from", len(used), used[:5])
np.savez_compressed(a[0], **out); print("CO saved", a[0])
