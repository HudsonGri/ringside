
import bpy, math, numpy as np
from mathutils import Vector
sc = bpy.context.scene; sc.frame_set(150); dg = bpy.context.evaluated_depsgraph_get(); ego = bpy.data.objects["EGO"]; h = bpy.data.objects["DRV_helmet_shell"]; H = h.matrix_world; R = ego.matrix_world.to_3x3(); cam = sc.camera.matrix_world.translation
me = h.data; rng = np.random.default_rng(1); pts = []
for i in rng.permutation(len(me.polygons)):
    p = me.polygons[i]; c, n = H @ p.center, (H.to_3x3() @ p.normal).normalized()
    if n.dot((cam - c).normalized()) > .25 and p.center.z > .10:
        ok, loc, *_ = sc.ray_cast(dg, c + n*.004, (cam - c).normalized(), distance=(cam - c).length - .03)
        if not ok: pts.append((c, n))
    if len(pts) >= 90: break
print("MAP points visible to the film camera", len(pts)); glass = set()
def clear(o, d):
    o = o.copy()
    for i in range(16):
        ok, loc, n, idx, ob, _ = sc.ray_cast(dg, o, d)
        if not ok: return True
        m = "?"
        if ob.type == "MESH" and ob.material_slots:
            e = ob.evaluated_get(dg).data; m = ob.material_slots[min(e.polygons[idx].material_index if idx < len(e.polygons) else 0, len(ob.material_slots)-1)].material.name
        s = (ob.name + m).lower()
        if any(k in s for k in ("glass", "windscreen", "window", "wsglass", "visor_tearoff")) or ob.hide_render: glass.add(ob.name + "/" + m); o = loc + d*.002; continue
        return False
els = (3, 5, 7, 9, 11, 13, 15, 17, 20, 24); print("MAP az(deg right of ahead) -> % of the visible helmet in direct sun at elevation", els)
for al in range(-20, 181, 10):
    row = []
    for el in els:
        a, e = math.radians(al), math.radians(el); d = (R @ Vector((math.sin(a)*math.cos(e), math.cos(a)*math.cos(e), math.sin(e)))).normalized(); lit = [n.dot(d) > .05 and clear(c + n*.004, d) for c, n in pts]; row.append(f"{100*np.mean(lit):4.0f}")
    print("MAP", f"{al:4d}", " ".join(row))
print("MAP glass passed", sorted(glass)[:12])
