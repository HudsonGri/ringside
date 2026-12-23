# executed at the end of cockpit_build.py with --deliver: one clean, packed file holding only COCKPIT
for c in list(ROOT.users_collection): c.objects.unlink(ROOT)
COL.objects.link(ROOT)
left = [o.name for o in sc.objects if o.name not in COL.all_objects]
if left: raise RuntimeError(f"not in COCKPIT, would be lost: {left}")
need = {"EGO_ROOT", "STEER_COLUMN", "STEER_PIVOT", "WHEEL_BASE", "MIRROR_PIVOT", "MIRROR_GLASS", "CABLE", "GP_PIVOT", "BOX_PIVOT", "SCREEN_CLUSTER", "SCREEN_CENTER", "SCREEN_TIMER", "SEAT_DRIVER", "SEAT_PASSENGER", "GLASS_WINDSCREEN", "Interior_Interior_0", "Body_Body_0"} - {o.name for o in COL.all_objects}
if need: raise RuntimeError(f"missing from COCKPIT: {need}")
for o in list(bpy.data.objects):
    if o.name not in COL.all_objects: bpy.data.objects.remove(o)      # unlinked leftovers only
for o in COL.all_objects:
    if o.type == "MESH":
        if "isl" in o.data.attributes: o.data.attributes.remove(o.data.attributes["isl"])
        for a in [a.name for a in o.data.color_attributes]: o.data.color_attributes.remove(o.data.color_attributes[a])
for _ in range(4): bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
for f in list(bpy.data.fonts): bpy.data.fonts.remove(f)
sc.world = None
for pool in (bpy.data.worlds, bpy.data.lights, bpy.data.cameras):
    for d_ in list(pool): pool.remove(d_)
for o in COL.all_objects:      # displays, backlit legends and lamps go to the "screens" light group that assemble.py creates
    if o.type == "MESH" and any(m and any(n.type == "GROUP" and n.node_tree and n.node_tree.name == "CK_GAIN" for n in m.node_tree.nodes) for m in o.data.materials): o.lightgroup = "screens"
np_, seq = 0, []
for i in bpy.data.images:
    if i.source == "SEQUENCE": seq.append(i.filepath)
    elif i.source == "FILE" and not i.packed_file: i.pack(); np_ += 1
bad = [o.name for o in COL.all_objects if o.type in ("LIGHT", "CAMERA")]; miss = sorted({m.name for o in COL.all_objects if o.type == "MESH" for m in o.data.materials if m is None or not m.name.startswith("ck_")} if True else [])
mem = sum(i.size[0] * i.size[1] * 4 for i in bpy.data.images) / 1e6
print("NOTE deliver: packed", np_, "images,", round(mem), "MB decoded; sequences", seq, "| lights/cams", bad, "worlds/lights/cameras in file", len(bpy.data.worlds), len(bpy.data.lights), len(bpy.data.cameras), "| foreign materials", miss, "| objects", len(COL.all_objects), "| faces", sum(len(o.data.polygons) for o in COL.all_objects if o.type == "MESH"))
