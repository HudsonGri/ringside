"""car.blend + livery -> out/lead_r2_<V>.blend: one self-contained file per proposal, collection LEAD, textures packed, no modifiers left.
blender -b --factory-startup -P lead_r2_finish.py -- which=A,B,C,D [main=A]"""
import bpy, sys, os, shutil
sys.path[:0] = [os.path.expanduser("~/ring/scripts"), os.path.expanduser("~/ring/lead_r2/scripts")]; import lib_ring as L, lead_r2_dress as DR
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q)
for V in a.get("which", "A").split(","):
    bpy.ops.wm.open_mainfile(filepath=L.R + "/lead_r2/car.blend"); D = bpy.data; sc = bpy.context.scene; col = D.collections["LEAD"]; DR.dress(V); dg = bpy.context.evaluated_depsgraph_get()
    for o in [o for o in list(col.objects) if o.type == "CURVE" or o.modifiers]:
        me = D.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); n = D.objects.new(o.name, me); n.parent = o.parent; n.matrix_parent_inverse = o.matrix_parent_inverse; n.matrix_basis = o.matrix_basis; name = o.name; col.objects.link(n); D.objects.remove(o); n.name = name
    for o in [o for o in list(D.objects) if o.name not in col.objects]: D.objects.remove(o)
    vl = sc.view_layers[0]; vl["lead_tail"] = 1.6; vl["lead_brake3"] = 0.0; vl["lead_rain"] = 1.0
    for _ in range(4): D.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.file.pack_all(); f = f"{L.R}/out/lead_r2_{V}.blend"; bpy.ops.wm.save_as_mainfile(filepath=f, compress=True, copy=False); print("FINISHED", f, round(os.path.getsize(f)/1e6, 1), "MB, objects", len(col.objects), "faces", sum(len(o.data.polygons) for o in col.objects if o.type == "MESH"), "images", [(i.name, tuple(i.size), bool(i.packed_file)) for i in D.images if i.users])
    if V == a.get("main", "A"): shutil.copy(f, L.R + "/out/lead_r2.blend"); print("COPIED to out/lead_r2.blend")
