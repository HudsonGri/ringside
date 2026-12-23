"""Clay views of any mesh file. blender -b --factory-startup -P r2_glb.py -- in=x.glb out=~/ring/renders/r2/y.png [views=6] [axis=0..2]"""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
p = os.path.expanduser(a["in"])
if p.endswith(".glb"): bpy.ops.import_scene.gltf(filepath=p)
else:
    z = np.load(p); k = a.get("key", ""); me = bpy.data.meshes.new("m"); me.from_pydata(z[k + "v"].tolist(), [], z[k + "f"].tolist()); o = bpy.data.objects.new("m", me); sc.collection.objects.link(o); [setattr(q, "use_smooth", True) for q in me.polygons]
bpy.context.view_layer.update(); lo, hi = np.full(3, 1e9), np.full(3, -1e9); m = bpy.data.materials.new("c"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.62, .60, .57, 1); b.inputs["Roughness"].default_value = .6; n = 0
for o in sc.objects:
    if o.type != "MESH": continue
    co = np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get("co", co); M = np.array(o.matrix_world); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0)); n += len(co)
    if a.get("clay", "1") == "1": o.data.materials.clear(); o.data.materials.append(m)
    print("OBJ", o.name, len(co), co.min(0).round(3), co.max(0).round(3))
c = Vector(((lo + hi)/2).tolist()); s = float((hi - lo).max()); print("BOX", lo.round(3), hi.round(3), "size", round(s, 3), n)
L.gpu(48); w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .62, .72, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .45
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = .3; r = sc.render; r.resolution_x = r.resolution_y = 600; r.image_settings.file_format = "PNG"
for i, (d, up) in enumerate((((1, 0, 0), "Z"), ((0, 1, 0), "Z"), ((-1, 0, 0), "Z"), ((0, -1, 0), "Z"), ((0, .01, 1), "Y"), ((.6, -.6, .5), "Z"))):
    d = Vector(d).normalized(); cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = s*1.08; cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); cam.location = c + d*s*3; cd.clip_end = s*10; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); sc.camera = cam
    l = bpy.data.lights.new("s", "SUN"); l.energy = 3; l.angle = .3; lo_ = bpy.data.objects.new("s", l); sc.collection.objects.link(lo_); lo_.rotation_euler = (d + Vector((0, 0, .8)) + d.cross(Vector((0, 0, 1)))*.7).to_track_quat("Z", "Y").to_euler(); r.filepath = os.path.expanduser(a["out"]).replace(".png", f"_{i}.png"); bpy.ops.render.render(write_still=True); bpy.data.objects.remove(lo_)
