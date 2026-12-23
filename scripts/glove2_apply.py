"""New gloves into a driver file: blender -b IN.blend -P glove2_apply.py -- out=out/driver_v13.blend cache=v13 [hands=out/hands2.blend]
Mesh, UV and cache path of DRV_Glove_R / DRV_Glove_L are replaced, materials and everything else stay."""
import bpy, os, sys, numpy as np
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); R = os.path.expanduser("~/ring/"); D = np.load(R + "tmp/g2_rest.npz"); U = np.load(R + "tmp/g2_uv.npz")["uv"]; P = np.load(R + "tmp/g2_first.npz"); F = D["f"]; assert len(U) == len(F), (len(U), len(F))
for s in "RL":
    o = bpy.data.objects["DRV_Glove_" + s]; old = o.data; f = F if s == "R" else F[:, ::-1]; uv = U if s == "R" else U[:, ::-1]; me = bpy.data.meshes.new("DRV_Glove_" + s + "_2"); me.from_pydata(P[s].astype(float).tolist(), [], f.tolist()); me.polygons.foreach_set("use_smooth", np.ones(len(f), bool)); me.uv_layers.new(name="UV").data.foreach_set("uv", uv.reshape(-1).astype(np.float32)); [me.materials.append(m) for m in old.materials]; me.update(); o.data = me; o.vertex_groups.clear()
    for m in o.modifiers:
        if m.type == "MESH_CACHE": m.filepath = f"//driver_cache/{a['cache']}/DRV_Glove_{s}.pc2"; print("CACHE", o.name, m.filepath, len(me.vertices))
bpy.ops.wm.save_as_mainfile(filepath=R + a["out"], compress=False); print("SAVED", a["out"])
if "hands" in a: bpy.data.libraries.write(R + a["hands"], {bpy.data.objects["DRV_Glove_R"], bpy.data.objects["DRV_Glove_L"]}, fake_user=True); print("HANDS", a["hands"])
