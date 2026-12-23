"""out/glove_R_uv.npz -> out/hands.blend : DRV_Glove_R / DRV_Glove_L in the STEER_PIVOT frame, UV, vertex groups FOREARM, FINGER_R / FINGER_L, the original glove materials. blender -b --factory-startup -P glove_export.py -- [mats=out/driver_a1.blend]"""
import bpy, os, sys, numpy as np
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q); R = os.path.expanduser("~/ring"); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
with bpy.data.libraries.load(os.path.join(R, a.get("mats", "out/driver_a1.blend"))) as (s, d): d.materials = [m for m in s.materials if m in ("DRV_Glove_R", "DRV_Glove_L")]
D = np.load(R + "/out/glove_R_uv.npz"); col = bpy.data.collections.new("HANDS"); sc.collection.children.link(col)
for sgn, n in ((1, "R"), (-1, "L")):
    v = D["v"]*np.array([sgn, 1, 1]); f = D["f"] if sgn > 0 else D["f"][:, ::-1]; uv = D["uv"] if sgn > 0 else D["uv"][:, ::-1]; me = bpy.data.meshes.new("DRV_Glove_" + n); me.from_pydata(v.tolist(), [], f.tolist()); me.polygons.foreach_set("use_smooth", np.ones(len(f), bool)); me.uv_layers.new(name="UV").data.foreach_set("uv", uv.reshape(-1)); me.materials.append(bpy.data.materials["DRV_Glove_" + n]); at = me.attributes.new("rest", "FLOAT_VECTOR", "POINT"); at.data.foreach_set("vector", v.astype(np.float32).ravel()); me.update(); o = bpy.data.objects.new("DRV_Glove_" + n, me); col.objects.link(o)
    for g, w in (("FOREARM", D["fore"]), ("FINGER_" + n, D["finger"])):
        vg = o.vertex_groups.new(name=g)
        for q in np.unique(np.round(w, 2)):
            if q > 0: vg.add(np.where(np.round(w, 2) == q)[0].tolist(), float(q), "REPLACE")
    print("HAND", o.name, len(v), len(f), [g.name for g in o.vertex_groups], [m.name for m in me.materials])
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=R + "/out/hands.blend"); print("HANDS SAVED")
