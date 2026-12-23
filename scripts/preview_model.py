"""Quick look at a model. blender -b -P preview_model.py -- file.glb|.blend outprefix [mode] ; prints object/material stats, renders 4 views."""
import bpy, sys, math, os, json
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]
src, out = a[0], a[1]
views = a[2].split(",") if len(a) > 2 else ["rear34", "front34", "side", "top"]
if src.endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=src)
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"): bpy.data.objects.remove(o)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
sc = bpy.context.scene
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "OPTIX"; p.refresh_devices()
for d in p.devices: d.use = d.type == "OPTIX"
sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = 48; sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPTIX"
ms = [o for o in sc.objects if o.type == "MESH" and not o.hide_render]
mn = Vector((1e9,)*3); mx = Vector((-1e9,)*3); tot = 0
dg = bpy.context.evaluated_depsgraph_get()
for o in ms:
    tot += len(o.data.polygons)
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
print("STATS", os.path.basename(src), "objs", len(ms), "faces", tot, "mats", len(bpy.data.materials), "imgs", [(i.name[:30], i.size[0]) for i in bpy.data.images][:14], "bbox", [round(x, 2) for x in mn], [round(x, 2) for x in mx])
c = (mn + mx) / 2; s = mx - mn; L = max(s)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.82, 0.9, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.9
sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN")); sun.data.energy = 3; sun.data.angle = 0.1; sun.rotation_euler = (0.9, 0.2, 0.6); sc.collection.objects.link(sun)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_start = L * 0.001; cam.data.clip_end = L * 50
sc.render.resolution_x, sc.render.resolution_y = 960, 540
sc.view_settings.view_transform = "AgX"
long_axis = 0 if s.x > s.y else 1
f = Vector((1, 0, 0)) if long_axis == 0 else Vector((0, 1, 0)); r = Vector((0, 1, 0)) if long_axis == 0 else Vector((1, 0, 0)); up = Vector((0, 0, 1))
def look(pos, tgt, lens):
    cam.location = pos; cam.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens
V = {"rear34": (c - f*L*1.05 + r*L*.6 + up*L*.4, c, 40), "front34": (c + f*L*1.05 - r*L*.6 + up*L*.4, c, 40), "side": (c + r*L*1.5 + up*L*.15, c, 45), "top": (c + up*L*1.6 + f*.001, c, 45),
     "in1": (c - f*L*.02 + r*s.y*0 + up*s.z*.28, c + f*L*.25 + up*s.z*.10, 14), "in2": (c + f*L*.02 + up*s.z*.28, c - f*L*.25 + up*s.z*.10, 14)}
for v in views:
    look(*V[v]); sc.render.filepath = f"{out}_{v}.jpg"; sc.render.image_settings.file_format = "JPEG"; bpy.ops.render.render(write_still=True)
print("DONE")
