"""Look at WORLD. blender -b scenes/w_world.blend -P world_test.py -- out.jpg MODE args
 photo            : phone camera at the CC0 photo's spot
 car FRAME [blur] : hero lens from the animated ego car at 25 fps frame (cockpit absent); blur=180 deg shutter
 free s d h yaw pitch lens W H : tripod at track coords"""
import bpy, sys, os, math, numpy as np
R = os.path.expanduser("~/ring"); sys.path.insert(0, R + "/scripts"); import lib_ring as L, world_api
from mathutils import Matrix, Vector
a = sys.argv[sys.argv.index("--")+1:]; out, mode, ar = a[0], a[1], a[2:]; sc = bpy.context.scene; opt = dict(x.split("=") for x in ar if "=" in x); ar = [x for x in ar if "=" not in x]
L.gpu(int(opt.get("spp", 96))); T = world_api.Track(); sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; e = nt.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(R + "/assets/world/hdri/" + opt.get("hdr", "overcast.hdr")); m = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Generated"], m.inputs[0]); m.inputs["Rotation"].default_value = (0, 0, math.radians(float(opt.get("hrot", 0)))); nt.links.new(m.outputs[0], e.inputs[0]); nt.links.new(e.outputs[0], nt.nodes["Background"].inputs[0]); nt.nodes["Background"].inputs[1].default_value = float(opt.get("sky", 1))
light = opt.get("light", "main")
if light == "main":      # the shot's own light (assemble.py): sky, soft gap in the cloud, low key sun from the right
    e.image = bpy.data.images.load(R + "/assets/hdri/kloppenheim_01_puresky_4k.exr"); m.inputs["Rotation"].default_value = (0, 0, math.radians(92)); nt.nodes["Background"].inputs[1].default_value = .742
    for nm_, E_, sz, col_, az_, el_ in (("SUN", 2.4, 21, (1., .955, .90), 58, 28), ("KEYSUN", float(opt.get("key", 9)), .9, (1., .80, .58), -48, 17)):
        ld = bpy.data.lights.new(nm_, "SUN"); ld.energy = E_; ld.angle = math.radians(sz); ld.color = col_; lo = bpy.data.objects.new(nm_, ld); sc.collection.objects.link(lo); az_, el_ = math.radians(az_), math.radians(el_); lo.rotation_euler = Vector((math.cos(az_) * math.cos(el_), math.sin(az_) * math.cos(el_), math.sin(el_))).to_track_quat("Z", "Y").to_euler()
ro = bpy.data.objects.get("GRASS_RUTS")
tk_ = bpy.data.objects.get("TYRE_TRACKS")
if tk_ and "track" in opt: tk_["track_t"] = float(opt["track"]); tk_.update_tag()
if ro and "rut" in opt: ro["rut_s"] = float(opt["rut"]); ro.update_tag()
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = opt.get("look", "None") if opt.get("look") else "None"; sc.view_settings.exposure = float(opt.get("ev", .6))
def tripod(s, d, h, yaw, pitch, lens, W, H, shift=0):
    loc, f, l, u = T.frame(s, d); c = bpy.data.objects.new("T", bpy.data.cameras.new("T")); sc.collection.objects.link(c); sc.camera = c; hd = math.atan2(f[1], f[0]) + math.radians(yaw); c.location = Vector(loc) + Vector((0, 0, h)); c.rotation_euler = (math.radians(90 + pitch), 0, hd - math.pi / 2); c.data.lens = lens; c.data.clip_end = 30000; c.data.clip_start = .05; sc.render.resolution_x, sc.render.resolution_y = W, H
if mode == "photo" and os.path.exists(R + "/geo/w_photocam.json") and "s" not in opt:
    import json; p = json.load(open(R + "/geo/w_photocam.json")); tripod(p["s"], p["d"], p["h"], p["yaw"], p["pitch"], p["lens"], 1600, 900); sc.camera.rotation_euler.rotate_axis("Z", -math.radians(p["roll"]))
elif mode == "photo": tripod(float(opt.get("s", 3604)), float(opt.get("d", .3)), 1.62, float(opt.get("yaw", 0)), float(opt.get("pitch", -4)), float(opt.get("lens", 28)), 1600, 900)
elif mode == "free": s, d, h, yaw, p, ln, W, H = map(float, ar[:8]); tripod(s, d, h, yaw, p, ln, int(W), int(H))
else:
    A = np.load(R + "/out/anim.npz"); fr = float(ar[0]); ego = bpy.data.objects.new("EGO", None); sc.collection.objects.link(ego); cam = L.hero_camera(ego, res_scale=float(opt.get("scale", 1))); cam.data.clip_end = 30000
    def pose(t): i = lambda k: float(np.interp(t, A["t"], A[k])); s = i("ego_s"); X = np.array([i("ego_x"), i("ego_y")]); j = np.interp(s, T["s"], T["x"]), np.interp(s, T["s"], T["y"]); h = np.interp(s, T["s"], T["heading"]); d = -(X[0] - j[0]) * math.sin(h) + (X[1] - j[1]) * math.cos(h); loc, f, l, u = T.frame(s, d, "z_smooth"); yw = i("ego_yaw") + math.pi / 2; f0 = np.array([math.cos(yw), math.sin(yw), 0]); f = f0 - u * (f0 @ u); f /= np.linalg.norm(f); r = np.cross(f, u); return Matrix(((r[0], f[0], u[0], loc[0]), (r[1], f[1], u[1], loc[1]), (r[2], f[2], u[2], loc[2]), (0, 0, 0, 1)))
    ego.rotation_mode = "QUATERNION"; sc.frame_start, sc.frame_end = 1, 3
    for k in range(4):
        mt = pose((fr - 1 + k) / 25); ego.matrix_world = mt; bpy.context.view_layer.update(); ego.keyframe_insert("location", frame=k); ego.keyframe_insert("rotation_quaternion", frame=k)
    for fc in (ego.animation_data.action.fcurves if hasattr(ego.animation_data.action, "fcurves") else [f for l_ in ego.animation_data.action.layers for st in l_.strips for cb in st.channelbags for f in cb.fcurves]):
        for kp in fc.keyframe_points: kp.interpolation = "LINEAR"
    if "lead" in ar:
        with bpy.data.libraries.load(R + "/out/lead.blend") as (a_, b_): b_.collections = ["LEAD"]
        sc.collection.children.link(b_.collections[0]); lr = bpy.data.objects["LEAD_ROOT"]; lr.rotation_mode = "YXZ"; vl = sc.view_layers[0]; vl["lead_tail"] = 1.6; vl["lead_brake3"] = 0.
        for k in range(4):
            t_ = (fr - 1 + k) / 25; i_ = lambda q_: float(np.interp(t_, A["t"], A["lead_" + q_])); lr.location = (i_("x"), i_("y"), i_("wz")); lr.rotation_euler = (i_("wgrade"), i_("wbank"), i_("yaw")); lr.keyframe_insert("location", frame=k); lr.keyframe_insert("rotation_euler", frame=k)
    if tk_ and "track" not in opt: tk_["track_t"] = fr / 25; tk_.update_tag()
    if ro and "rut" not in opt: ro["rut_s"] = float(np.interp(fr / 25, A["t"], A["lead_s"])) - 1.226; ro.update_tag()
    sc.frame_set(1); sc.render.use_motion_blur = "blur" in ar; sc.render.motion_blur_shutter = .5
import time; t0 = time.time(); sc.render.filepath = out; bpy.ops.render.render(write_still=True); print("RENDER %.1fs" % (time.time() - t0), out)
