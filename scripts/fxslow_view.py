"""Test pictures of the slow-motion shot with a camera that travels with the Porsche (child of LEAD_ROOT).
blender -b SCENE -P fxslow_apply.py -P fxslow_view.py -- out=renders/reel/NAME r=42 "views=a:x,y,z:lx,ly,lz:lens[:fstop];..." [shutter=.0125] [w=1280] [spp=64] [scale=1] [border=x0,y0,x1,y1 in 1920x818]"""
import os
import sys

import bpy
from mathutils import Matrix, Vector

R = os.path.expanduser("~/ring")
sys.path.insert(0, R + "/scripts")
import lib_ring as L

a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q)
sc = bpy.context.scene
L.gpu(int(a.get("spp", 64)))
sc.cycles.adaptive_threshold = float(a.get("thr", .03))
w = int(a.get("w", 1280))
sc.render.resolution_x, sc.render.resolution_y, sc.render.use_border = w, round(w * 818 / 1920), False
sc.cycles.rolling_shutter_type = "NONE"
sc.render.use_motion_blur, sc.render.motion_blur_shutter = a.get("blur") != "0", float(a.get("shutter", .0125))
d = bpy.data.cameras.new("S8CAM")
c = bpy.data.objects.new("S8CAM", d)
sc.collection.objects.link(c)
sc.camera = c
c.parent = bpy.data.objects["LEAD_ROOT"]
d.sensor_width, d.clip_start, d.clip_end = 36, .02, 40000
im = sc.render.image_settings
im.media_type, im.file_format, im.color_depth = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER", "16"
os.makedirs(os.path.dirname(f"{R}/{a['out']}"), exist_ok=True)
if "border" in a:
    x0, y0, x1, y1 = map(float, a["border"].split(","))
    sc.render.use_border = sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = x0 / 1920, x1 / 1920, 1 - y1 / 818, 1 - y0 / 818
for o in bpy.data.objects:
    if a.get("only") == "fx" and o.type == "MESH" and not o.name.startswith("FXS"):
        o.hide_render = True
for r in [float(q) for q in a["r"].split(",")]:
    f = 280 + (r - 1) / 8                                       # picture r of the shot, 1 to 96
    sc.frame_set(int(f), subframe=f - int(f))
    for v in a["views"].split(";"):
        q = v.split(":")
        p, t = (Vector(tuple(map(float, s.split(",")))) for s in q[1:3])
        c.matrix_parent_inverse = Matrix()
        c.matrix_basis = Matrix.Translation(p) @ (p - t).to_track_quat("Z", "Y").to_matrix().to_4x4()
        d.lens, d.dof.use_dof = float(q[3]), len(q) > 4
        if len(q) > 4:
            d.dof.aperture_fstop, d.dof.focus_distance, d.dof.aperture_blades = float(q[4]), float(q[5]) if len(q) > 5 else (t - p).length, 9
        sc.render.filepath = f"{R}/{a['out']}_{q[0]}_{int(r):03d}.exr"
        bpy.ops.render.render(write_still=True)
        print("VIEW", q[0], r, "film", f, flush=True)
