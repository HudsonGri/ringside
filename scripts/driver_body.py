"""male base body of the Blender Studio "Human Base Meshes" bundle (CC0) -> driver_src/male.npz, turned to face +Y with the left hand at -X.
blender -b <human-base-meshes-bundle>.blend -P driver_body.py -- driver_src/male.npz"""
import bpy, sys
import numpy as np
o = bpy.data.objects["GEO-body_male_realistic"]
for m in list(o.modifiers):
    o.modifiers.remove(m)
me = o.data
V = np.array([v.co for v in me.vertices]) * np.array([-1, -1, 1.0])
Q = [list(p.vertices) for p in me.polygons]
F = [(q[0], q[i], q[i + 1]) for q in Q for i in range(1, len(q) - 1)]
np.savez(sys.argv[-1], V=V, F=np.array(F), quads=np.array([q + [-1] * (4 - len(q)) for q in Q if len(q) <= 4]))
print("BODY", V.min(0), V.max(0), len(F))
