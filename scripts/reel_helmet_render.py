"""Test renders of the reel helmet. blender -b scenes/X.blend -P reel_helmet_render.py -- frames=1,13,25 out=renders/reel_helmet/a [w=960] [spp=48] [blur=1] [border=x0,y0,x1,y1] [t=.03]"""
import bpy, sys, os, time
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); sc = bpy.context.scene; mb = sc.cycles.transparent_max_bounces; bg = sc.cycles.blur_glossy; L.gpu(int(a.get("spp", 48))); sc.cycles.transparent_max_bounces = mb; sc.cycles.blur_glossy = bg; sc.cycles.adaptive_threshold = float(a.get("t", .03)); w = int(a.get("w", 960)); sc.render.resolution_x, sc.render.resolution_y = w, round(w*1636/3840); sc.render.resolution_percentage = 100
if a.get("blur") == "0": sc.render.use_motion_blur = False
if "border" in a: x0, y0, x1, y1 = (float(v) for v in a["border"].split(",")); r = sc.render; r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0, x1, 1 - y1, 1 - y0
o = os.path.join(L.R, a["out"]); os.makedirs(o, exist_ok=True); F = []
for q in a["frames"].split(","):
    if "-" in q: b = q.split(":"); s, e = b[0].split("-"); F += list(range(int(s), int(e) + 1, int(b[1]) if len(b) > 1 else 1))
    else: F.append(int(q))
for f in F: t = time.time(); sc.frame_set(f); sc.render.filepath = f"{o}/f_{f:04d}.exr"; bpy.ops.render.render(write_still=True); print("DONE", f, sc.camera.name, f"{time.time()-t:.1f}s", flush=True)
