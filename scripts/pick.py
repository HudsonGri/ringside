"""blender -b scenes/X.blend -P pick.py -- out.png px,py,pz tx,ty,tz lens W H [x,y ...]  render viewport-ish clay + raycast pixels (glass hidden)"""
import bpy, sys, os, json
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]
out = a[0]; pos = Vector(map(float, a[1].split(","))); tgt = Vector(map(float, a[2].split(","))); lens = float(a[3]); W, H = int(a[4]), int(a[5]); px = [tuple(map(float, q.split(","))) for q in a[6:]]
sc = bpy.context.scene
for o in sc.objects:
    if o.type == "MESH" and any(m and any(k in m.name for k in ("Glass", "Lens")) for m in o.data.materials): o.hide_render = True; o.hide_viewport = True
cam = bpy.data.objects.new("PC", bpy.data.cameras.new("PC")); sc.collection.objects.link(cam); sc.camera = cam
cam.location = pos; cam.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens; cam.data.sensor_width = 36; cam.data.clip_start = .01
sc.render.resolution_x, sc.render.resolution_y = W, H
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
if not px:
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.refresh_devices()
    for d in p.devices: d.use = d.type == "OPTIX"
    sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = 64; sc.cycles.use_denoising = True
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 1
    clay = bpy.data.materials.new("clay"); clay.use_nodes = True; clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.6, .6, .6, 1)
    if "tex" not in out:
        bpy.context.view_layer.material_override = clay
    li = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA")); li.data.energy = 8; li.data.size = .4; sc.collection.objects.link(li); li.location = pos + Vector((0, 0, .06)); li.rotation_euler = cam.rotation_euler
    sc.render.filepath = out; bpy.ops.render.render(write_still=True)
else:
    fr = [cam.matrix_world @ v for v in cam.data.view_frame(scene=sc)]  # tr br bl tl
    tr, br, bl, tl = fr
    for (x, y) in px:
        u, v = x / W, y / H; p = tl + (tr - tl) * u + (bl - tl) * v; d = (p - pos).normalized()
        hit, loc, n, i, ob, m = sc.ray_cast(dg, pos, d)
        print("PICK", x, y, [round(c, 4) for c in loc] if hit else None, ob.name if hit else None)
