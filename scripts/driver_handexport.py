"""Gloves (out/hands.blend, STEER_PIVOT frame) -> driver/hands.npz for simulation and bake. blender -b --factory-startup -P driver_handexport.py"""
import bpy, os
import numpy as np
R = os.path.expanduser("~/ring/")
with bpy.data.libraries.load(R + "out/hands.blend") as (s, d):
    d.objects = [o for o in s.objects if o.startswith("DRV_Glove_")]
out = {}
for o in d.objects:
    k = o.name[-1]
    me = o.data
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    M = np.array(o.matrix_world)
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    W = {g.name: np.zeros(len(v), np.float32) for g in o.vertex_groups}
    ix = {g.index: g.name for g in o.vertex_groups}
    for i, q in enumerate(me.vertices):
        for g in q.groups:
            W[ix[g.group]][i] = g.weight
    out[k + "_v"], out[k + "_f"] = v @ M[:3, :3].T + M[:3, 3], t.reshape(-1, 3)
    out[k + "_fore"] = W["FOREARM"]
    out[k + "_finger"] = W.get("FINGER_" + k, np.zeros(len(v), np.float32))
    print("HAND", o.name, len(v), len(me.polygons), "groups", list(W), "mats", [m.name for m in me.materials], "uv", [u.name for u in me.uv_layers], "attr", [a.name for a in me.attributes][:12], "mods", [m.type for m in o.modifiers], "matrix", M.round(4).tolist(), "box", v.min(0).round(3), v.max(0).round(3), "fore>.99", int((W["FOREARM"] > .99).sum()), "finger", int((out[k + "_finger"] > .5).sum()))
np.savez(R + "driver/hands.npz", **out)
