"""Interior inspection: hides glass, lights the cabin. blender -b -P preview_interior.py -- src outprefix frontsign(+1/-1 on Y; or x) [scale_to_len]"""
import bpy, sys, math, os
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]
src, out, fs = a[0], a[1], a[2]
if src.endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=src)
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"): bpy.data.objects.remove(o)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
sc = bpy.context.scene
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "OPTIX"; p.refresh_devices()
for d in p.devices: d.use = d.type == "OPTIX"
sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = 64; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPTIX"
ms = [o for o in sc.objects if o.type == "MESH" and not o.hide_render]
mn = Vector((1e9,)*3); mx = Vector((-1e9,)*3)
for o in ms:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
c = (mn + mx) / 2; s = mx - mn
ax = Vector((0, 1, 0)) if "y" in fs else Vector((1, 0, 0))
f = ax * (1 if fs[0] == "+" else -1); up = Vector((0, 0, 1)); r = f.cross(up)
L = abs(s.dot(ax)); k = L / 4.8   # car length units
glass = []
for m in bpy.data.materials:
    n = m.name.lower(); t = False
    if any(q in n for q in ("glass", "window", "windshield", "vetro", "verre", "стекл")): t = True
    if m.use_nodes:
        for nd in m.node_tree.nodes:
            if nd.type == "BSDF_PRINCIPLED":
                al = nd.inputs["Alpha"].default_value; tr = nd.inputs["Transmission Weight"].default_value
                if al < 0.75 or tr > 0.4: t = True
    if t: glass.append(m.name)
print("GLASS", glass)
def mk_transparent(m):
    m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfTransparent"); nt.links.new(b.outputs[0], o.inputs[0])
for n in glass: mk_transparent(bpy.data.materials[n])
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.87, 0.95, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 1.2
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_start = 0.01 * k; cam.data.clip_end = L * 50
li = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA")); li.data.energy = 14 * k * k; li.data.size = 0.5 * k; sc.collection.objects.link(li)
sc.render.resolution_x, sc.render.resolution_y = 1280, 640
sc.view_settings.view_transform = "AgX"
g = Vector((c.x, c.y, mn.z))
def P(fwd, right, height): return g + f * fwd * k + r * right * k + up * height * k
def look(pos, tgt, lens):
    cam.location = pos; cam.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens
    li.location = pos + up * 0.05 * k - f * 0.02 * k; li.rotation_euler = cam.rotation_euler
views = {"cab": (P(0.05, 0.28, 0.93), P(0.95, -0.10, 0.62), 15), "wheel": (P(0.12, -0.12, 0.92), P(0.9, -0.36, 0.62), 22), "console": (P(0.25, 0.1, 0.9), P(0.7, 0.0, 0.45), 24)}
clay = bpy.data.materials.new("clay"); clay.use_nodes = True; clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.7, .7, .7, 1); clay.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .6
for mode in ("mat", "clay"):
    if mode == "clay":
        for o in ms:
            for sl in o.material_slots:
                if sl.material and sl.material.name not in glass: sl.material = clay
    for v, q in views.items():
        look(*q); sc.render.filepath = f"{out}_{v}_{mode}.jpg"; sc.render.image_settings.file_format = "JPEG"; bpy.ops.render.render(write_still=True)
print("DONE")
