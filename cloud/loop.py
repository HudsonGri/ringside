"""Runs inside Blender on a render node: reads "FRAME OUTFILE" lines from stdin, renders, answers "DONE FRAME SECONDS". Scene stays loaded. blender -b SCENE -P loop.py -- w=3840 spp=256 thr=.01"""
import bpy, sys, os, time
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); sc = bpy.context.scene; L.gpu(int(a.get("spp", 256))); c = sc.cycles; r = sc.render; w = int(a.get("w", 3840))
r.resolution_x, r.resolution_y, r.resolution_percentage = w, round(818*w/1920), 100; c.adaptive_threshold = float(a.get("thr", .01)); c.adaptive_min_samples = int(a.get("min", 0))
if a.get("cam") == "gopro": sys.path.insert(0, "/app"); import gopro_cam; gopro_cam.setup(sc, w, float(a.get("shutter", .10)))
RL = None
if a.get("cam") == "reel": sys.path[:0] = ["/app", os.path.expanduser("~/ring/scripts")]; import reel as RL; RL.setup(sc, a["shot"], w)
if "border" in a: x0, y0, x1, y1 = map(float, a["border"].split(",")); r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
if a.get("tile"): c.use_auto_tile = True; c.tile_size = int(a["tile"])
if "seed" in a: c.seed = int(a["seed"]); c.use_animated_seed = False
if a.get("dn") == "0": c.use_denoising = False
T0, DT = (float(q) for q in a["time"].split(",")) if "time" in a else (None, None)          # time=280,0.125 : picture n shows film frame 280 + (n - 1)*0.125
print("ANIMSEED", c.use_animated_seed, c.seed)
im = r.image_settings
if hasattr(im, "media_type"): im.media_type = "MULTI_LAYER_IMAGE"
im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "DWAA"; r.use_file_extension = False; print("READY", bpy.data.filepath, r.resolution_x, r.resolution_y, c.samples, c.adaptive_threshold, flush=True)
for line in sys.stdin:
    q = line.split()
    if not q or q[0] == "END": break
    f, p = int(q[0]), q[1]; t = time.time()
    if len(q) > 2: x0, y0, x1, y1 = map(float, q[2].split(",")); r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818          # a window of the picture, pixels of the 1920 x 818 frame
    try:
        if RL: RL.frame(sc, f)
        elif T0 is not None: tf = T0 + (f - 1)*DT; sc.frame_set(int(tf + 1e-6), subframe=max(0.0, tf - int(tf + 1e-6)))
        else: sc.frame_set(f)
        r.filepath = p; bpy.ops.render.render(write_still=True); print("DONE", f, round(time.time() - t, 1), flush=True)
    except Exception as e: print("FAIL", f, str(e).replace("\n", " ")[:300], flush=True)
