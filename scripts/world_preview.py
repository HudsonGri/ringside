"""blender -b file.blend -P world_preview.py -- out.jpg [maxobj] : lists meshes with size/faces, renders them side by side under an overcast sky with a 1.8 m bar"""
import bpy, sys, os, math
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]; out = a[0]; mo = int(a[1]) if len(a) > 1 else 6
sc = bpy.context.scene
for o in list(bpy.data.objects):
    if o.type in ("LIGHT", "CAMERA"): bpy.data.objects.remove(o)
for o in bpy.data.objects: o.hide_render = True; o.hide_set(False) if o.name in bpy.context.view_layer.objects else None
ms = []
for o in bpy.data.objects:
    if o.type in ("MESH", "CURVES", "CURVE"):
        n = len(o.data.polygons) if o.type == "MESH" else 0
        ms.append((o, n, o.dimensions.copy(), len(o.modifiers), [m.type for m in o.modifiers], len(o.particle_systems) if o.type == "MESH" else 0))
ms.sort(key=lambda r: -r[1])
for o, n, d, k, mt, ps in ms[:14]: print("OBJ", o.name, "F", n, "dim %.2f %.2f %.2f" % tuple(d), "mods", mt, "ps", ps, "mats", [s.material.name for s in o.material_slots if s.material][:5], "inst", o.instance_type)
print("COLL", [c.name for c in bpy.data.collections][:20])
s2 = bpy.data.scenes.new("pv"); bpy.context.window.scene = s2
x = 0.0; H = max((m[2].z for m in ms[:mo]), default=1)
for o, n, d, *_ in ms[:mo]:
    q = o.copy(); q.hide_render = False; q.parent = None; s2.collection.objects.link(q); q.matrix_world = o.matrix_world; bpy.context.view_layer.update()
    bb = [q.matrix_world @ Vector(c) for c in q.bound_box]; mn = Vector((min(b.x for b in bb), min(b.y for b in bb), min(b.z for b in bb))); mx = Vector((max(b.x for b in bb), max(b.y for b in bb), max(b.z for b in bb)))
    q.location += Vector((x - mn.x, -(mn.y + mx.y) / 2, -mn.z)); x += (mx.x - mn.x) + H * .06
bpy.ops.mesh.primitive_cube_add(size=1); b = bpy.context.object; b.scale = (.02 * H, .02 * H, min(1.8, H)); b.location = (x + .03 * H, 0, min(1.8, H) / 2); x += .1 * H
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.refresh_devices()
for d in p.devices: d.use = d.type == "OPTIX"
s2.render.engine = "CYCLES"; s2.cycles.device = "GPU"; s2.cycles.samples = 48; s2.cycles.use_denoising = True; s2.cycles.transparent_max_bounces = 32
w = bpy.data.worlds.new("w"); s2.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.82, .88, .95, 1)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); s2.collection.objects.link(cam); s2.camera = cam; cam.data.type = "ORTHO"; W = max(x, H * 1.2); cam.data.ortho_scale = W * 1.03; cam.data.clip_end = 5000
cam.location = (x / 2, -500, H / 2); cam.rotation_euler = (math.pi / 2, 0, 0)
s2.render.resolution_x = 1400; s2.render.resolution_y = int(min(1400, max(350, 1400 * H / W * 1.05))); s2.view_settings.view_transform = "AgX"; s2.render.image_settings.file_format = "JPEG"; s2.render.filepath = out
bpy.ops.render.render(write_still=True); print("DONE", out)
