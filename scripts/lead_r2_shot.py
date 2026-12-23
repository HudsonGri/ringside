"""Renders the race car in the real shot: opens the delivered scene, exchanges the meshes under LEAD (the animated empties stay), dresses it, renders a part of the frame.
blender -b --factory-startup -P lead_r2_shot.py -- car=lead_r2/car.blend which=A,B frames=196,290 out=lead_r2/shots [spp=90] [thr=.03] [border=1060,40,1920,350] [rain=1] [scene=scenes/final3.blend]"""
import bpy, sys, os, math, time, importlib
sys.path[:0] = [os.path.expanduser("~/ring/scripts"), os.path.expanduser("~/ring/lead_r2/scripts")]; import lib_ring as L, lead_r2_dress as DR
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); R = L.R; p_ = lambda q: q if q.startswith("/") else R + "/" + q
bpy.ops.wm.open_mainfile(filepath=p_(a.get("scene", "scenes/final3.blend"))); sc = bpy.context.scene; D = bpy.data; col = D.collections["LEAD"]; keep = {n: D.objects[n] for n in ("LEAD_ROOT", "LEAD_BODY", "LEAD_WHEEL_FL", "LEAD_WHEEL_FR", "LEAD_WHEEL_RL", "LEAD_WHEEL_RR")}
def swap(car):
    for o in [o for o in col.all_objects if o.name not in keep]: D.objects.remove(o)
    for m in [m for m in D.materials if m.users == 0 and m.name.startswith(("EXT_", "INT_", "LAMP_", "DAMAGE", "MIRROR", "R2_", "Brake", "LEAD_"))]: D.materials.remove(m)
    with D.libraries.load(car, link=False) as (s, d): d.collections = [c for c in s.collections if c == "LEAD"]
    new = d.collections[0]; par = {}
    for o in list(new.all_objects):
        if o.type == "EMPTY":
            k = o.name.split(".")[0]
            if k.startswith("LEAD_WHEEL"): keep[k].rotation_euler[1] = o.rotation_euler[1]
    for o in list(new.all_objects):
        if o.type == "EMPTY": continue
        k = o.parent.name.split(".")[0]; o.parent = keep[k]; new.objects.unlink(o); col.objects.link(o)
    for o in list(new.all_objects): D.objects.remove(o)
    D.collections.remove(new)
if a.get("finished") != "1": swap(p_(a.get("car", "lead_r2/car.blend")))
vl = sc.view_layers[0]; vl["lead_rain"] = float(a.get("rain", 1)); L.gpu(int(a.get("spp", 90))); sc.cycles.adaptive_threshold = float(a.get("thr", .03)); r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 818, round(100*float(a.get("scale", 1)))
if a.get("border", "1060,40,1920,350") != "0": x0, y0, x1, y1 = map(float, a.get("border", "1060,40,1920,350").split(",")); r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
im = r.image_settings; CH = {"chase": ((-1.75, -7.4, 1.18), (-.10, -1.0, .66), 62), "tail": ((-.55, -4.9, .95), (-.05, -2.0, .60), 55), "quarter": ((-3.6, -6.2, 1.15), (-.15, -.9, .62), 52), "back": ((0, -9.5, 1.10), (0, -1, .70), 95), "right": ((1.7, -4.4, .95), (.45, -2.0, .62), 48), "wing": ((-2.6, -5.4, 1.12), (-.2, -2.1, 1.02), 70)}
if "cam" in a:                                                    # a second camera that rides with the car, for judging the paint close up in the real light
    from mathutils import Vector
    cd = D.cameras.new("CHASE"); cam = D.objects.new("CHASE", cd); sc.collection.objects.link(cam); cam.parent = keep["LEAD_ROOT"]; sc.camera = cam; r.use_border = False; r.resolution_x, r.resolution_y = map(int, a.get("res", "1400,760").split(",")); im.media_type = "IMAGE"; im.file_format = "JPEG"; im.quality = 93; sc.view_settings.exposure = float(a.get("ev", 3.0)); sc.cycles.rolling_shutter_type = "NONE"
    for q in D.objects:
        if q.name.startswith(("SPRAY",)) and a.get("spray", "0") == "0": q.hide_render = True
else: im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "DWAA"
for V in a.get("which", "A").split(","):
    if a.get("finished") == "1": swap(p_(a["carfile"]) if "carfile" in a else f"{R}/out/lead_r2_{V}.blend")          # the delivered files as they are
    else: DR.dress(V, p_(a["tex"]) if "tex" in a else None)
    od = p_(a.get("out", "lead_r2/shots")) + "/" + V; os.makedirs(od, exist_ok=True)
    if "cam" in a:
        for f in [int(q) for q in a["frames"].split(",")]:
            for cn in a["cam"].split(","): p, t_, l = CH[cn]; cam.location = p; cam.rotation_euler = (Vector(t_) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cd.lens = l; t = time.time(); sc.frame_set(f); r.use_file_extension = False; r.filepath = f"{od}/{cn}_{f:04d}.jpg"; bpy.ops.render.render(write_still=True); print(f"CHASE {V} {cn} {f} {time.time()-t:.1f}s", flush=True)
        continue
    for f in [int(q) for q in a["frames"].split(",")]:
        t = time.time(); sc.frame_set(f); r.use_file_extension = False
        if "boxes" in a: x0, y0, x1, y1 = map(float, dict(q.split(":") for q in a["boxes"].split("+"))[str(f)].split(",")); r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
        r.filepath = f"{od}/f_{f:04d}.exr"; bpy.ops.render.render(write_still=True); print(f"SHOT {V} {f} {time.time()-t:.1f}s", flush=True)
if "save" in a: bpy.ops.wm.save_as_mainfile(filepath=p_(a["save"]))
