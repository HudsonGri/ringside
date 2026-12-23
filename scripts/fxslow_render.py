"""Pictures of the finished shot with its own camera. blender -b scenes/reel_dirt.blend -P fxslow_render.py -- out=renders/reel/NAME n=1,12,48-52 [w=3840] [spp=96] [thr=.02] [border=x0,y0,x1,y1 in 1920x818]"""
import os
import sys
import time

import bpy

R = os.path.expanduser("~/ring")
sys.path.insert(0, R + "/scripts")
import lib_ring as L

a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q)
sc = bpy.context.scene
L.gpu(int(a.get("spp", 96)))
sc.cycles.adaptive_threshold = float(a.get("thr", .02))
w = int(a.get("w", 3840))
sc.render.resolution_x, sc.render.resolution_y = w, round(w * 818 / 1920)
im = sc.render.image_settings
im.media_type, im.file_format, im.color_depth = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER", "16"
if "border" in a:
    x0, y0, x1, y1 = map(float, a["border"].split(","))
    sc.render.use_border = sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = x0 / 1920, x1 / 1920, 1 - y1 / 818, 1 - y0 / 818
os.makedirs(os.path.dirname(f"{R}/{a['out']}"), exist_ok=True)
N = []
for q in a["n"].split(","):
    N += range(int(q.split("-")[0]), int(q.split("-")[-1]) + 1)
for n in N:
    f = 280 + (n - 1) / 8
    sc.frame_set(int(f), subframe=f - int(f))
    sc.render.filepath = f"{R}/{a['out']}_{n:03d}.exr"
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print("PICTURE", n, "film", f, "s", round(time.time() - t, 1), flush=True)
