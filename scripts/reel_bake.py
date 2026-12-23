"""out/world_reel.blend = the film's world (scenes/w_world.blend, same as out/world_r3.blend) with the surfaces for outside cameras. Names, properties and switches unchanged.
WORLD_OUT=world_reel.blend blender -b scenes/w_world.blend -P scripts/reel_bake.py -P scripts/world_export.py"""
import bpy, os, sys
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import reel_world as RW
R = os.path.expanduser("~/ring"); assert os.environ.get("WORLD_OUT") == "world_reel.blend"; RW.detail(); im = bpy.data.images.load(R + "/assets/world/baked_reel/road_data.1001.png"); im.name = "reel_road_data"; im.source = "TILED"; [im.tiles.new(t) for t in range(1002, 1011) if not any(q.number == t for q in im.tiles)]; im.colorspace_settings.name = "Non-Color"; n = 0
for m in bpy.data.materials:
    for q in (m.node_tree.nodes if m.node_tree else ()):
        if q.type == "TEX_IMAGE" and q.image and q.image.name.startswith("baked_road_data"): q.image = im; n += 1
print("REEL BAKE: wetness maps", n)
