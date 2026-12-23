"""The laser scan seen through the film's own camera (first layer of the breakdown).
1. blender -b scenes/R6.blend -P cloud/scan_film.py -- export 158 194        -> tmp/filmcam.json (camera matrix eight times per frame, lens, shutter)
2. blender -b scenes/reel_scan.blend -P cloud/scan_film.py -- build            -> scenes/reel_scan_film.blend (frames = film frames)"""
import bpy, sys, os, json, math
from mathutils import Matrix
a = sys.argv[sys.argv.index("--") + 1:]; R = os.path.expanduser("~/ring"); J = R + "/tmp/filmcam.json"; sc = bpy.context.scene; SUB = 8
LENS = ("type", "lens", "sensor_width", "sensor_height", "sensor_fit", "shift_x", "shift_y", "clip_start", "clip_end", "panorama_type", "fisheye_fov", "fisheye_polynomial_k0", "fisheye_polynomial_k1", "fisheye_polynomial_k2", "fisheye_polynomial_k3", "fisheye_polynomial_k4")
if a[0] == "export":
    c = sc.camera; d = c.data; f0, f1 = int(a[1]), int(a[2]); M = []
    for o in bpy.data.objects:                                       # only the camera's own rig has to move
        if o.type in ("MESH", "VOLUME", "CURVES", "POINTCLOUD", "CURVE"): o.hide_viewport = True
    for i in range((f1 - f0)*SUB + 1): t = f0 + i/SUB; sc.frame_set(int(t), subframe=t - int(t)); M.append([list(r) for r in c.matrix_world])
    q = {k: getattr(d, k) for k in LENS if hasattr(d, k)}; json.dump(dict(f0=f0, sub=SUB, M=M, lens=q, shutter=sc.render.motion_blur_shutter, pos=sc.render.motion_blur_position, rs=sc.cycles.rolling_shutter_type, rsd=sc.cycles.rolling_shutter_duration), open(J, "w")); print("FILMCAM", len(M), q, sc.render.motion_blur_shutter, sc.cycles.rolling_shutter_type, sc.cycles.rolling_shutter_duration)
else:
    j = json.load(open(J)); c = bpy.data.objects["REEL_SCAN"]; d = c.data; c.animation_data_clear(); d.animation_data_clear(); d.dof.use_dof = False; c.rotation_mode = "QUATERNION"; old = None
    for k, v in j["lens"].items():
        try: setattr(d, k, v)
        except Exception as e: print("lens", k, e)
    for i, m in enumerate(j["M"]):
        t = j["f0"] + i/j["sub"]; m = Matrix(m); q = m.to_quaternion()
        if old and q.dot(old) < 0: q.negate()
        old = q; c.location = m.translation; c.rotation_quaternion = q; c.keyframe_insert("location", frame=t); c.keyframe_insert("rotation_quaternion", frame=t)
    for l in c.animation_data.action.layers:
        for s in l.strips:
            for b in s.channelbags:
                for f in b.fcurves:
                    for k in f.keyframe_points: k.interpolation = "LINEAR"
    g = bpy.data.node_groups["REEL_FRONT"]; sc.frame_set(1); keep = {n: g.nodes[n].outputs[0].default_value for n in ("R", "SKY")}; g.animation_data_clear(); print("front at picture 1", keep)
    for n, v in keep.items(): g.nodes[n].outputs[0].default_value = v
    t = bpy.data.node_groups["SCAN_POINTS"]; px = abs(j["lens"]["fisheye_polynomial_k1"])*36/3840 if j["lens"]["type"] == "PANO" else 36/3840/j["lens"]["lens"]; ch = 0
    for q in t.nodes:
        if q.type == "MATH" and q.operation == "MULTIPLY" and q.inputs[0].is_linked and q.inputs[0].links[0].from_node.type == "VECT_MATH": print("pixel angle", q.inputs[1].default_value, "->", px); q.inputs[1].default_value = px; ch += 1
    assert ch == 1; sc.render.motion_blur_shutter = j["shutter"]; sc.render.motion_blur_position = j["pos"]; sc.cycles.rolling_shutter_type = j["rs"]; sc.cycles.rolling_shutter_duration = j["rsd"]; sc.frame_start, sc.frame_end = 158, 194
    bpy.ops.wm.save_as_mainfile(filepath=R + "/scenes/reel_scan_film.blend", compress=True); print("SAVED reel_scan_film")
