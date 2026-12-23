"""What the GoPro in the picture is filming: same drive, from its own lens. blender -b SCENE -P gopro_feed.py -- [frames=1-425] [spp=28]  -> out/screens/gopro_feed_raw/f_####.exr"""
import bpy, sys, os, math, time
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q); sc = bpy.context.scene; b, e = map(int, a.get("frames", "1-425").split("-"))
L.gpu(int(a.get("spp", 28))); sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 3; sc.cycles.transmission_bounces = 5
d = bpy.data.cameras.new("GP_FEED"); o = bpy.data.objects.new("GP_FEED", d); sc.collection.objects.link(o); o.parent = bpy.data.objects["GOPRO_LENS"]; d.type = "PANO"; d.panorama_type = "FISHEYE_EQUISOLID"; d.sensor_fit = "HORIZONTAL"; d.sensor_width = 36; d.fisheye_lens = 21.0; d.fisheye_fov = math.radians(170); d.clip_start = .02; d.clip_end = 30000
sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = 640, 360; sc.render.motion_blur_shutter = .10; sc.cycles.rolling_shutter_type = "NONE"        # small sensor, bright day: short shutter
for q in bpy.data.objects:
    if q.name.startswith(("GP_", "GP", "SCREEN_GOPRO", "SEAT", "CAGE", "NET")) and q.type in ("MESH", "CURVE"): q.hide_render = True
from mathutils import Vector
bpy.context.view_layer.update(); lc = bpy.data.objects["GOPRO_LENS"].matrix_world.translation                                    # dust film, prints and glass on the front of the camera itself: right on the lens they turn into a pale disc as soon as the sun hits them
for q in bpy.data.objects:
    if q.type not in ("MESH", "CURVE") or q.hide_render or not q.data: continue
    bb = [q.matrix_world @ Vector(c) for c in q.bound_box]; ce = sum(bb, Vector())/8; sz = max((p_ - ce).length for p_ in bb)
    if (ce - lc).length < .075 and sz < .08: q.hide_render = True; print("FEED hides", q.name)
for vl in sc.view_layers:
    for g in list(vl.lightgroups): vl.lightgroups.remove(g) if hasattr(vl.lightgroups, "remove") else None
im = sc.render.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"; im.exr_codec = "DWAA"; od = L.R + "/out/screens/" + a.get("dir", "gopro_feed_raw"); os.makedirs(od, exist_ok=True)
for f in range(b, e + 1):
    p = f"{od}/f_{f:04d}.exr"
    if os.path.exists(p) and os.path.getsize(p) > 5000: continue
    t = time.time(); sc.frame_set(f); sc.render.filepath = p + ".part"; sc.render.use_file_extension = False; bpy.ops.render.render(write_still=True); os.replace(p + ".part", p); print(f"FEED {f} {time.time()-t:.1f}s", flush=True)
