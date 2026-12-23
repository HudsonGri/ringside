"""Quick looks from anywhere. blender -b SCENE -P reel_test.py -- out=renders/reel/NAME frame=290 views="over:ego:0,-6,14:0,6,0:28;..." [w=960] [spp=48]   view = name:frame of reference (ego, lead, world):camera x,y,z:look at x,y,z:lens mm[:fstop:focus distance]"""
import bpy, sys, os, math
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); sc = bpy.context.scene; L.gpu(int(a.get("spp", 48))); sc.cycles.adaptive_threshold = .04; w = int(a.get("w", 960)); sc.render.resolution_x, sc.render.resolution_y = w, round(w*818/1920); sc.render.use_border = False
f = float(a["frame"]); sc.frame_set(int(f), subframe=f - int(f)); d = bpy.data.cameras.new("REEL"); c = bpy.data.objects.new("REEL", d); sc.collection.objects.link(c); sc.camera = c; d.sensor_width = 36; d.clip_start = .02; d.clip_end = 40000; sc.cycles.rolling_shutter_type = "NONE"; sc.render.motion_blur_shutter = float(a.get("shutter", .5))
if a.get("blur") == "0": sc.render.use_motion_blur = False
im = sc.render.image_settings; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; os.makedirs(os.path.dirname(os.path.expanduser("~/ring/") + a["out"]), exist_ok=True)
def level(name):                                                   # position and heading of a car, without pitch and roll of its body
    m = bpy.data.objects[name].matrix_world; y = m.to_3x3() @ Vector((0, 1, 0)); h = math.atan2(-y.x, y.y); return Matrix.Translation(m.translation) @ Matrix.Rotation(h, 4, "Z")
if "wave" in a:                                                    # wave=ego:x,y,z:radius where clay reaches:radius where colour is back
    import reel_mat; w_, p_, r1, r2 = a["wave"].split(":"); reel_mat.install(); ce = level({"ego": "EGO", "lead": "LEAD_ROOT"}[w_]) @ Vector(tuple(map(float, p_.split(",")))); [setattr(reel_mat.node("C" + k), "default_value", ce[i]) for i, k in enumerate("XYZ")]; reel_mat.node("R_ON").default_value = float(r1); reel_mat.node("R_OFF").default_value = float(r2)
for v in a["views"].split(";"):
    q = v.split(":"); F = {"ego": level("EGO"), "lead": level("LEAD_ROOT"), "world": Matrix()}[q[1]] if q[1] != "egobody" else bpy.data.objects["EGO"].matrix_world.copy(); p, t = (F @ Vector(tuple(map(float, s.split(",")))) for s in q[2:4]); d.lens = float(q[4]); d.dof.use_dof = len(q) > 5
    if len(q) > 5: d.dof.aperture_fstop = float(q[5]); d.dof.focus_distance = float(q[6]) if len(q) > 6 else (t - p).length; d.dof.aperture_blades = 10
    c.matrix_world = Matrix.Translation(p) @ (p - t).to_track_quat("Z", "Y").to_matrix().to_4x4(); sc.render.filepath = os.path.expanduser("~/ring/") + a["out"] + "_" + q[0] + ".exr"; bpy.ops.render.render(write_still=True); print("VIEW", q[0], flush=True)
