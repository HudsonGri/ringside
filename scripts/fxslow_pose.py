"""Pose of the Porsche in eighths of a film frame, for the slow-motion dirt. blender -b scenes/R5.blend -P fxslow_pose.py -> tmp/fxs_pose.npz (f, root, wheel)"""
import os

import bpy
import numpy as np

sc = bpy.context.scene
for c in sc.view_layers[0].layer_collection.children:
    if c.name in ("COCKPIT", "DRIVER", "WORLD", "FX"):
        c.exclude = True
f = np.arange(269 * 8, 293 * 8 + 1) / 8
A = {"root": [], "wheel": []}
for q in f:
    sc.frame_set(int(q), subframe=float(q - int(q)))
    for k, n in (("root", "LEAD_ROOT"), ("wheel", "LEAD_WHEEL_RR")):
        A[k].append(np.array(bpy.data.objects[n].matrix_world))
np.savez(os.path.expanduser("~/ring/tmp/fxs_pose.npz"), f=f, **{k: np.array(v) for k, v in A.items()})
print("POSE", len(f), np.array(A["root"])[80, :3, 3])
