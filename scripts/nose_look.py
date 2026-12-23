"""front of the Porsche: which objects, materials and UVs are there, and pictures from above and from the front left. blender -b --factory-startup -P nose_look.py -- tag=n0 [file=out/lead_reel.blend] [render=1]"""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); bpy.ops.wm.open_mainfile(filepath=L.R + "/" + a.get("file", "out/lead_reel.blend")); sc = bpy.context.scene; D = bpy.data; sc.frame_set(int(a.get("frame", 200)))
if a.get("list", "1") == "1":
    for o in D.collections["LEAD"].objects:
        if o.type != "MESH": continue
        v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); f = v[:, 1] > .75
        if f.sum() < 8 or o.name.startswith(("RL_", "R2_TYRE")): continue
        print("OBJ", o.name, "par", o.parent.name if o.parent else None, "front verts", int(f.sum()), "of", len(v), "min", v[f].min(0).round(2).tolist(), "max", v[f].max(0).round(2).tolist(), [m.material.name for m in o.material_slots if m.material], "uv", [u.name for u in o.data.uv_layers])
if a.get("render", "1") == "1":
    L.gpu(int(a.get("spp", 48))); w = D.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = D.images.load(L.R + "/assets/hdri/kloppenheim_01_puresky_4k.exr"); nt.links.new(env.outputs[0], nt.nodes["Background"].inputs[0]); nt.nodes["Background"].inputs[1].default_value = .9
    bpy.ops.mesh.primitive_plane_add(size=80); gm = D.materials.new("gm"); gm.use_nodes = True; b = gm.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.07, .07, .072, 1); b.inputs["Roughness"].default_value = .35; bpy.context.object.data.materials.append(gm); vl = sc.view_layers[0]; vl["lead_rain"] = 1.0
    cam = D.objects.new("c", D.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; im = sc.render.image_settings; im.file_format = "JPEG"; im.quality = 93; sc.render.resolution_x, sc.render.resolution_y = map(int, a.get("res", "1400,800").split(",")); sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = float(a.get("ev", .6))
    V = {"top": ((0, .25, 14), (0, .2501, 0), 85, True), "fl": ((-3.4, 6.2, 1.9), (0, .9, .5), 45, False), "front": ((0, 7.2, .9), (0, 1.5, .55), 50, False), "corner": ((-2.1, 3.9, 1.1), (-.45, 1.75, .45), 40, False), "fr": ((3.4, 6.2, 1.9), (0, .9, .5), 45, False), "s2": ((-5.5, 8.5, 2.6), (0, .4, .5), 50, False)}
    for n in a.get("views", "top,fl,front").split(","):
        p, t, l, up = V[n]; cam.location = p; cam.rotation_euler = (0, 0, math.pi/2) if up else (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = l; sc.render.filepath = L.R + f"/reel_car/prev/{a['tag']}_{n}.jpg"; bpy.ops.render.render(write_still=True)
