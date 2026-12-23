"""Driver for the reel: new finger maps on the gloves, whole adjusters on the shoulder belts, clean edge at the left shoulder. Arms, cloth and motion stay those of the film.
blender -b out/driver_r4.blend -P driver_r5.py -- out=out/driver_r5.blend"""
import os
import sys

import bpy
import numpy as np

R = os.path.expanduser("~/ring")
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q) if "--" in sys.argv else {}
U = np.load(R + "/tmp/glove_r5.npz")["uv"]
for s in "RL":
    o = bpy.data.objects["DRV_Glove_" + s]
    me = o.data
    assert len(me.polygons) == len(U), (len(me.polygons), len(U))
    me.uv_layers["UV"].data.foreach_set("uv", (U if s == "R" else U[:, ::-1]).astype(np.float32).ravel())
    m = me.materials[0]
    for n in m.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("glove"):
            k = next(q for q in ("color", "height", "mask") if q in n.image.name)
            cs = n.image.colorspace_settings.name
            i = bpy.data.images.load(f"{R}/driver/tex_r5/glove{s}_r5_{k}.png", check_existing=True)
            i.colorspace_settings.name = cs
            i.pack()
            n.image = i
    print("GLOVE", s, "new maps", [n.image.name for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image])
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "driver_r5_belts.py")).read(), dict(R=R))
if os.path.exists(R + "/driver/tex_r5/suit_r5_color.png"):
    for m in bpy.data.objects["DRV_Suit"].data.materials:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("suit_color"):
                i = bpy.data.images.load(R + "/driver/tex_r5/suit_r5_color.png", check_existing=True)
                i.colorspace_settings.name = n.image.colorspace_settings.name
                i.pack()
                n.image = i
                print("SUIT new colour map", tuple(i.size))
n = 0                                                           # helmet, visor and restraint go in straight lines between the frames, like the caches: otherwise they swim against the cloth in slow motion
for o in bpy.data.objects:
    if o.name.startswith("DRV_RIG") and o.animation_data and o.animation_data.action:
        for l in o.animation_data.action.layers:
            for st in l.strips:
                for b in st.channelbags:
                    for c in b.fcurves:
                        for k in c.keyframe_points:
                            k.interpolation = "LINEAR"
                            n += 1
print("RIG keys linear", n)
bpy.ops.wm.save_as_mainfile(filepath=f"{R}/{a.get('out', 'out/driver_r5.blend')}", compress=False)
print("R5 SAVED")
