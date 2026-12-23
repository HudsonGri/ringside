"""blender -b -P driver_kit.py : read the Bell HP77 kit (OBJ), scale to real size, convert to +Y forward / Z up, write driver/kit.npz (triangles, uv, per part) """
import bpy, numpy as np, os
R = os.path.expanduser("~/ring")
S = 0.0079                                                    # kit unit -> metres: shell 252 mm wide, 337 mm long
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=R + "/driver_src/helmet/Bell_HP77_ABP-OBJ_SubdivL2.obj", forward_axis="Y", up_axis="Z")
out = {}
names = []
for o in bpy.context.scene.objects:
    if o.type != "MESH" or o.name.startswith(("ped_rear_legacy", "ped_ear_C", "ped_top_C", "ped_top_A", "ped_ear_A", "front_spoiler")):
        continue
    me = o.data
    V = np.array([o.matrix_world @ v.co for v in me.vertices])
    V = np.c_[-V[:, 0], V[:, 2], V[:, 1]] * S                  # raw: x = wearer left, y up, z front
    me.calc_loop_triangles()
    F = np.array([t.vertices[:] for t in me.loop_triangles])
    L = np.array([t.loops[:] for t in me.loop_triangles])
    uv = np.zeros((len(me.loops), 2))
    me.uv_layers.active.data.foreach_get("uv", uv.ravel()) if False else None
    u = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", u)
    n = o.name
    names.append(n)
    out[n + "|V"], out[n + "|F"], out[n + "|UV"] = V, F, u.reshape(-1, 2)[L]
    out[n + "|M"] = np.array([t.material_index for t in me.loop_triangles])
    out[n + "|N"] = np.array([m.name for m in me.materials])
np.savez(R + "/driver/kit.npz", names=np.array(names), **out)
print("KIT", len(names))
