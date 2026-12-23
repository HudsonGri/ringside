"""How low the tail of the Porsche hangs behind the right rear wheel: height map of the body from below, for the collisions of the dirt. blender -b scenes/R5.blend -P fxslow_under.py -> tmp/fxs_under.npz"""
import os

import bpy
import numpy as np
from mathutils import Vector

sc = bpy.context.scene
for c in sc.view_layers[0].layer_collection.children:
    if c.name in ("COCKPIT", "DRIVER", "WORLD", "FX"):
        c.exclude = True
sc.frame_set(285)
dg = bpy.context.evaluated_depsgraph_get()
M = bpy.data.objects["LEAD_ROOT"].matrix_world
xs, ys = np.arange(-.2, 1.201, .05), np.arange(-2.7, -.899, .05)
H = np.full((len(xs), len(ys)), 9.0)
for o in bpy.data.collections["LEAD"].all_objects:
    if o.type != "MESH" or o.hide_render or "SHADOW" in o.name.upper():
        continue
    e = o.evaluated_get(dg)
    if not len(e.data.polygons):
        continue
    I = e.matrix_world.inverted()
    D = (I.to_3x3() @ (M.to_3x3() @ Vector((0, 0, 1))))
    k = D.length
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if (x - .766) ** 2 < .2 ** 2 and abs(y + 1.225) < .40:      # the wheel itself is handled apart
                continue
            ok, p, n, f = e.ray_cast(I @ (M @ Vector((x, y, .05))), D.normalized(), distance=2.0 * k)
            if ok:
                H[i, j] = min(H[i, j], (M.inverted() @ (e.matrix_world @ p)).z)
np.savez(os.path.expanduser("~/ring/tmp/fxs_under.npz"), xs=xs, ys=ys, H=H)
for y in (-2.45, -2.3, -2.15, -2.0, -1.8, -1.65):
    j = int(np.argmin(abs(ys - y)))
    print("UNDER y %.2f" % ys[j], "x .4..1.1 every .1:", H[12:27:2, j].round(2).tolist())
