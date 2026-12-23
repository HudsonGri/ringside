"""Append out/world_r3.blend (or out/$WORLD_OUT) into an empty file the way the assembly does, break every external path, render one frame.  blender -b --factory-startup -P world_verify.py -- OUT.jpg"""
import bpy, os, sys
R = os.path.expanduser("~/ring"); OUT = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True); n0 = [len(x) for x in (bpy.data.lights, bpy.data.cameras, bpy.data.worlds)]
with bpy.data.libraries.load(R + "/out/" + os.environ.get("WORLD_OUT", "world_r3.blend")) as (a, b): print("COLLECTIONS top-level has WORLD:", "WORLD" in a.collections); b.collections = ["WORLD"]
bpy.context.scene.collection.children.link(b.collections[0]); W = b.collections[0]
print("VERIFY objects", len(W.all_objects), "types", sorted({o.type for o in W.all_objects}), "lights/cams/worlds added", [len(x) - n for x, n in zip((bpy.data.lights, bpy.data.cameras, bpy.data.worlds), n0)])
un = [im.name for im in bpy.data.images if im.source in ("FILE", "TILED") and not im.packed_files]; print("VERIFY unpacked images", un)
for im in bpy.data.images:
    if im.source in ("FILE", "TILED"): im.filepath_raw = "/nonexistent/" + os.path.basename(im.filepath_raw)
lc = bpy.context.view_layer.layer_collection.children["WORLD"].children.get("W_LIB"); print("VERIFY library hidden", lc.collection.hide_render, "| missing data libs", len(bpy.data.libraries))
sys.argv = ["x", "--", OUT, "car", "290", "lead", "blur", "spp=128", "ev=1.3", "look=AgX - Medium High Contrast"]; exec(open(R + "/scripts/world_test.py").read())
