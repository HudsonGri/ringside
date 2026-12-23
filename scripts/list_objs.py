import bpy, sys
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]
src = a[0]
if src.endswith(".blend"): bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
rows = []
for o in bpy.context.scene.objects:
    if o.type != "MESH": continue
    mn = Vector((1e9,)*3); mx = Vector((-1e9,)*3)
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    rows.append((o.name, len(o.data.polygons), [round(v, 2) for v in mn], [round(v, 2) for v in mx], [s.material.name if s.material else None for s in o.material_slots][:6], bool(o.data.uv_layers)))
rows.sort(key=lambda r: -r[1])
for r in rows: print("OBJ", *r)
