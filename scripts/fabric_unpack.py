"""blender -b DRIVER.blend -P fabric_unpack.py  -> out/fabric/src/*.png (the driver's own maps, untouched)"""
import bpy, os
o = os.path.expanduser("~/ring/out/fabric/src/"); os.makedirs(o, exist_ok=True)
for i in bpy.data.images:
    if i.name.startswith(("suit_", "glove", "epaulette")) and i.packed_file: open(o + i.name, "wb").write(i.packed_file.data); print("UNPACK", i.name, tuple(i.size))
