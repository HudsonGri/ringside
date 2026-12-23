"""scenes/w_world.blend -> out/world_r3.blend (or out/$WORLD_OUT): collection WORLD only, every image packed, no lights/cameras/world.  blender -b scenes/w_world.blend -P world_export.py"""
import bpy, os
R = os.path.expanduser("~/ring")
for c in (bpy.data.lights, bpy.data.cameras):
    for x in list(c): c.remove(x)
for w in list(bpy.data.worlds): bpy.data.worlds.remove(w)
for sc in bpy.data.scenes:
    for ch in list(sc.collection.children):
        if ch.name != "WORLD": sc.collection.children.unlink(ch)
    for o in list(sc.collection.objects): bpy.data.objects.remove(o)
bpy.ops.outliner.orphans_purge(do_recursive=True)
bad = []
for im in bpy.data.images:
    if im.source not in ("FILE", "TILED"): continue
    try: im.pack()
    except Exception as e: bad.append((im.name, str(e)[:80]))
    n = len(im.packed_files); need = len(im.tiles) if im.source == "TILED" else 1
    if n < need: bad.append((im.name, "packed %d of %d" % (n, need)))
print("PACK images", len(bpy.data.images), "bytes %.0f MB" % (sum(p.packed_file.size for im in bpy.data.images for p in im.packed_files) / 1e6), "bad", bad)
assert not bad; assert list(bpy.context.scene.collection.children.keys()) == ["WORLD"]
f = R + "/out/" + os.environ.get("WORLD_OUT", "world_r3.blend")      # world.blend = film as first delivered, world_r2.blend = road that dries: both kept
t = R + "/out/world.tmp.blend"; bpy.ops.wm.save_as_mainfile(filepath=t, compress=True, copy=True); os.replace(t, f); print("EXPORTED %s %.0f MB" % (f, os.path.getsize(f) / 1e6))
