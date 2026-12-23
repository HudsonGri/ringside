"""quick look at a car file: blender -b --factory-startup -P lead_r2_view.py -- car=... tag=... [clay=1] [views=rear,rq,low,top,side]"""
import bpy, sys, os, math
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q)
bpy.ops.wm.open_mainfile(filepath=a["car"]); sc = bpy.context.scene; vl = sc.view_layers[0]; vl["lead_tail"] = 1.2; vl["lead_brake3"] = float(a.get("brake", 0)); vl["lead_rain"] = float(a.get("rain", 0))
L.gpu(int(a.get("spp", 64))); w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]
env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(L.R + "/assets/hdri/kloppenheim_01_puresky_4k.exr"); nt.links.new(env.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .8
bpy.ops.mesh.primitive_plane_add(size=80); gm = bpy.data.materials.new("gm"); gm.use_nodes = True; b = gm.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.045,.045,.047,1); b.inputs["Roughness"].default_value = .32; bpy.context.object.data.materials.append(gm)
if "dress" in a:
    sys.path.insert(0, L.R + "/lead_r2/scripts"); import lead_r2_dress; lead_r2_dress.dress(a["dress"])
if a.get("clay") == "1":
    cl = bpy.data.materials.new("clay"); cl.use_nodes = True; b = cl.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.35,.35,.36,1); b.inputs["Roughness"].default_value = .45
    for o in bpy.data.collections["LEAD"].all_objects:
        for s in getattr(o, "material_slots", []):
            if s.material and not any(k in s.material.name for k in ("Glass", "Windows", "GLASS", "LAMP")): s.link = "OBJECT"; s.material = cl
if a.get("noglass") == "1":
    for o in [q for q in bpy.data.collections["LEAD"].all_objects if q]:
        if o.type == "MESH" and o.material_slots and o.material_slots[0].material and any(k in o.material_slots[0].material.name for k in ("R2_GLASS", "INT_Windows", "DAMAGE", "EXT_Glass_Windows.")): o.hide_render = True
        if o.name.startswith(("R2_WING", "R2_GURNEY", "R2_ENDPLATE")): o.hide_render = True
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92; sc.render.resolution_x, sc.render.resolution_y = 1600, 900; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = float(a.get("ev", .5))
V = {"rear": ((0, -8.5, 1.0), (0, 0, .66), 95), "rq": ((-3.2, -5.6, 1.3), (-.1, -1.1, .66), 62), "low": ((-1.2, -4.6, .55), (0, -2.0, .55), 45), "top": ((0, -4.8, 2.6), (0, -1.6, .8), 50), "side": ((-7, -.9, 1.0), (0, -.9, .62), 60), "tail": ((-.55, -4.2, .75), (-.12, -2.2, .50), 60), "wing": ((-1.9, -3.9, 1.35), (-.3, -2.2, 1.12), 50), "wheel": ((-1.9, -3.1, .55), (-.80, -1.6, .38), 50), "in": ((-.2, -3.4, 1.25), (-.05, -.5, .98), 60), "bladeR": ((1.25, -3.2, .62), (.86, -1.75, .30), 85), "bladeL": ((-1.25, -3.2, .62), (-.86, -1.75, .30), 85), "tips": ((.25, -3.3, .55), (0, -2.2, .33), 90), "cabin": ((-.05, -3.0, 1.22), (-.05, -.4, .98), 42), "right": ((1.7, -4.1, .85), (.62, -2.0, .48), 60), "corner": ((-1.5, -4.3, .75), (-.62, -2.0, .40), 75), "corner2": ((1.9, -4.0, .9), (.70, -2.0, .40), 70), "quarter": ((-4.2, -9.2, 1.2), (0, -.6, .62), 90)}
for n in a.get("views", "rear,rq").split(","):
    p, t, l = V[n]; cam.location = p; cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = l; sc.render.filepath = L.R + f"/lead_r2/prev/{a['tag']}_{n}.jpg"; bpy.ops.render.render(write_still=True)
