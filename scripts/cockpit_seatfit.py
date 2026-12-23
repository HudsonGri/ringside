"""Clay preview of a seat candidate through the hero lens. -- out.png kind dx,dy,dz,tilt_deg,scale px,py,pz,tilt,scale [samples] [resscale]"""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_ring as L, cockpit_geo as G
from mathutils import Matrix, Vector
a = sys.argv[sys.argv.index("--") + 1:]; out, kind = a[0], a[1]; A = [tuple(map(float, q.split(","))) for q in a[2:4]]; spp = int(a[4]) if len(a) > 4 else 24; rs = float(a[5]) if len(a) > 5 else .6
sc = bpy.context.scene; R = L.R
io = bpy.data.objects["Interior_Interior_0"]; _, fl, co = G.islands(io.data); import numpy as np
def rm(o, ids): _, fl, _ = G.islands(o.data); G.split_faces(o, np.isin(fl, ids), "DEL").hide_render = True
rm(io, [2158, 14693, 16082, 8309, 1522, 18698]); rm(bpy.data.objects["Interior_Darker Metal_0"], [2876, 1514])
for n in ("Seam_Logo on Seats_0", "Interior_Logo on Seats_0"): bpy.data.objects[n].hide_render = True
for o in sc.objects:
    if o.type == "MESH" and any(m and any(k in m.name for k in ("Glass", "Lens")) for m in o.data.materials): o.hide_render = True
before = set(bpy.data.objects)
if kind.startswith("bucket"):
    with bpy.data.libraries.load(f"{R}/assets/bk/{kind}.blend") as (s, d): d.objects = s.objects
    new = [o for o in d.objects if o]; [sc.collection.objects.link(o) for o in new if o.name not in sc.collection.all_objects]
else:
    import glob; bpy.ops.import_scene.gltf(filepath=glob.glob(f"{R}/assets/props/{kind}/*.glb")[0]); new = [o for o in bpy.data.objects if o not in before]
bpy.context.view_layer.update(); ms = [o for o in new if o.type == "MESH" and not o.name.startswith("Roundcube")]
ROT = Matrix.Rotation({"recaro_kk": math.pi / 2, "bucket_frost": math.pi, "bucket_rasta": math.pi}[kind], 4, "Z")
for o in new:
    if not o.parent: o.matrix_world = ROT @ o.matrix_world
bpy.context.view_layer.update()
mn, mx = Vector((9,)*3), Vector((-9,)*3); dg = bpy.context.evaluated_depsgraph_get(); tris = 0
for o in ms:
    for c in o.bound_box: w = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    print("SEAT", o.name, len(o.data.polygons), [m.name for m in o.modifiers], [round(v, 3) for v in o.dimensions])
print("BBOX", mn, mx)
src = bpy.data.collections.new("SRC"); joined = []
for i, (x, y, z, t, w, s) in enumerate(A):
    M = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(w), 4, "Z") @ Matrix.Rotation(math.radians(t), 4, "X") @ Matrix.Scale(s, 4) @ Matrix.Translation((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z)) @ Matrix.Identity(4)
    for o in ms:
        n = bpy.data.objects.new(f"S{i}_{o.name}", bpy.data.meshes.new_from_object(o.evaluated_get(dg))); n.matrix_world = M @ o.matrix_world; sc.collection.objects.link(n)
for o in new: o.hide_render = True
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = spp; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 3; L.hero_camera(res_scale=rs)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 1
clay = bpy.data.materials.new("clay"); clay.use_nodes = True; clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.6, .6, .6, 1); bpy.context.view_layer.material_override = clay
li = bpy.data.objects.new("l", bpy.data.lights.new("l", "POINT")); li.data.energy = 10; li.data.shadow_soft_size = .15; li.location = (0.1, .1, 1.0); sc.collection.objects.link(li)
sc.render.filepath = out; bpy.ops.render.render(write_still=True)
