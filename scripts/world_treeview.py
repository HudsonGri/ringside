"""blender -b scenes/w_lib_trees.blend -P world_treeview.py -- out.jpg COLL[,COLL] [height_m] : row of variants, overcast HDRI, 1.8 m bar"""
import bpy, sys, os, math
from mathutils import Vector
R = os.path.expanduser("~/ring"); a = sys.argv[sys.argv.index("--")+1:]; out, cols = a[0], a[1].split(","); Hm = float(a[2]) if len(a) > 2 else 36; Z0 = float(dict(v.split("=") for v in a if "=" in v).get("z0", -.8))
sc = bpy.context.scene; s2 = bpy.data.scenes.new("pv"); bpy.context.window.scene = s2; x = 0
for c in cols:
    for k in sorted(bpy.data.collections[c].children, key=lambda k: k.name):
        w = max(max(abs(v) for v in (o.bound_box[0][0], o.bound_box[6][0])) for o in k.objects) * 1.0 + .4; x += w
        e = bpy.data.objects.new("i_" + k.name, None); e.instance_type = "COLLECTION"; e.instance_collection = k; e.location = (x, 0, 0); s2.collection.objects.link(e); x += w
bpy.ops.mesh.primitive_plane_add(size=400, location=(x / 2, 150, 0)); g = bpy.context.object; m = bpy.data.materials.new("g"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (.07, .05, .032, 1); g.data.materials.append(m)
bpy.ops.mesh.primitive_cube_add(size=1, location=(x + .5, 0, .9)); bpy.context.object.scale = (.3, .3, 1.8); x += 1
w = bpy.data.worlds.new("w"); s2.world = w; w.use_nodes = True; nt = w.node_tree; e = nt.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(R + "/assets/world/hdri/overcast.hdr"); nt.links.new(e.outputs[0], nt.nodes["Background"].inputs[0])
opt = dict(v.split("=") for v in a if "=" in v)
if "sun" in opt:      # KEYSUN: low, warm, from the side as in the shot
    from mathutils import Vector as V_; ld = bpy.data.lights.new("KEYSUN", "SUN"); ld.energy = float(opt["sun"]); ld.angle = .02; ld.color = (1, .80, .56); lo = bpy.data.objects.new("KEYSUN", ld); s2.collection.objects.link(lo); lo.rotation_euler = V_((.70, -.62, .29)).to_track_quat("Z", "Y").to_euler(); nt.nodes["Background"].inputs[1].default_value = .45
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.refresh_devices()
for d in p.devices: d.use = d.type == "OPTIX"
s2.render.engine = "CYCLES"; s2.cycles.device = "GPU"; s2.cycles.samples = 96; s2.cycles.use_denoising = False
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); s2.collection.objects.link(cam); s2.camera = cam; asp = Hm / x; cam.data.type = "ORTHO"; cam.data.ortho_scale = x * 1.01; cam.location = (x / 2, -200, Hm / 2 + Z0); cam.rotation_euler = (math.pi / 2, 0, 0); cam.data.clip_end = 2000
s2.render.resolution_x = 1900; s2.render.resolution_y = int(1900 * asp); s2.view_settings.view_transform = "AgX"; s2.view_settings.exposure = .3; s2.render.image_settings.file_format = "JPEG"; s2.render.filepath = out; bpy.ops.render.render(write_still=True); print("DONE", out, s2.render.resolution_y)
