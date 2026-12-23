"""blender -b scenes/shot.blend -P render.py -- frames=1,50-60 outdir=... [spp=] [scale=1.0] [fmt=jpg|exr] [ev=] [hdri=] [rot=] [mb=1]  (skips finished frames)"""
import bpy, sys, os, math, time
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); sc = bpy.context.scene
fr = []
for p in a["frames"].split(","):
    if "-" in p: b, e = p.split("-"); e, st = (e.split(":") + ["1"])[:2]; fr += list(range(int(b), int(e)+1, int(st)))
    else: fr.append(int(p))
L.gpu(int(a.get("spp", sc.cycles.samples))); s = float(a.get("scale", 1)); sc.render.resolution_x = round(1920*s); sc.render.resolution_y = round(818*s)
if "border" in a:                                                  # border=x0,y0,x1,y1 in 1920x818 pixels from the top left: render only that part, cropped
    x0, y0, x1, y1 = map(float, a["border"].split(",")); r_ = sc.render; r_.use_border = True; r_.use_crop_to_border = True; r_.border_min_x, r_.border_max_x, r_.border_min_y, r_.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
sc.cycles.adaptive_threshold = float(a.get("thr", .02))
if "ev" in a: sc.view_settings.exposure = float(a["ev"])
if "mb" in a: sc.render.use_motion_blur = a["mb"] == "1"
n = sc.world.node_tree.nodes
if "hdri" in a: next(q for q in n if q.type == "TEX_ENVIRONMENT").image = bpy.data.images.load(f"{L.R}/assets/hdri/{a['hdri']}_4k.exr")
if "rot" in a: next(q for q in n if q.type == "MAPPING").inputs["Rotation"].default_value[2] = math.radians(float(a["rot"]))
if "sun" in a: so = bpy.data.objects["SUN"]; so.data.energy = float(a["sun"]); so.hide_render = float(a["sun"]) <= 0
if "key" in a: so = bpy.data.objects["KEYSUN"]; so.data.energy = float(a["key"]); so.hide_render = float(a["key"]) <= 0
if "gap" in a:                                                     # gap=azimuth,elevation,size : the bright break in the cloud
    from mathutils import Vector
    z_, e_, w_ = map(float, a["gap"].split(",")); so = bpy.data.objects["SUN"]; so.data.angle = math.radians(w_); z_, e_ = math.radians(z_), math.radians(e_); so.rotation_euler = Vector((math.cos(z_)*math.cos(e_), math.sin(z_)*math.cos(e_), math.sin(e_))).to_track_quat("Z", "Y").to_euler(); so.data.color = (1.0, .955, .90)
od = a["outdir"]; os.makedirs(od, exist_ok=True); im = sc.render.image_settings
if a.get("fmt", "jpg") == "jpg": im.file_format = "JPEG"; im.quality = 94; ext = ".jpg"
else:
    im.media_type = "MULTI_LAYER_IMAGE" if hasattr(im, "media_type") else None
    im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "DWAA"; ext = ".exr"
for f in fr:
    p = os.path.join(od, f"{a.get('tag', 'f')}_{f:04d}{ext}")
    if os.path.exists(p) and os.path.getsize(p) > 10000: continue
    t = time.time(); sc.frame_set(f); sc.render.filepath = p + ".part"; sc.render.use_file_extension = False; bpy.ops.render.render(write_still=True)
    os.replace(p + ".part", p); print(f"FRAME {f} {time.time()-t:.1f}s", flush=True)
