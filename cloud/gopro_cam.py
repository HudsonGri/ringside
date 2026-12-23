"""The GoPro's own lens as render camera (same as scripts/gopro_feed.py). setup(scene, width)"""
import bpy, math
from mathutils import Vector
def setup(sc, w=640, shutter=.10):
    c = sc.cycles; c.max_bounces = 6; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transmission_bounces = 5
    d = bpy.data.cameras.new("GP_FEED"); o = bpy.data.objects.new("GP_FEED", d); sc.collection.objects.link(o); o.parent = bpy.data.objects["GOPRO_LENS"]; d.type = "PANO"; d.panorama_type = "FISHEYE_EQUISOLID"; d.sensor_fit = "HORIZONTAL"; d.sensor_width = 36; d.fisheye_lens = 21.0; d.fisheye_fov = math.radians(170); d.clip_start = .02; d.clip_end = 30000
    sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = w, round(w*9/16); sc.render.motion_blur_shutter = shutter; c.rolling_shutter_type = "NONE"
    for q in bpy.data.objects:
        if q.name.startswith(("GP_", "GP", "SCREEN_GOPRO", "SEAT", "CAGE", "NET")) and q.type in ("MESH", "CURVE"): q.hide_render = True
    bpy.context.view_layer.update(); lc = bpy.data.objects["GOPRO_LENS"].matrix_world.translation
    for q in bpy.data.objects:
        if q.type not in ("MESH", "CURVE") or q.hide_render or not q.data: continue
        bb = [q.matrix_world @ Vector(c_) for c_ in q.bound_box]; ce = sum(bb, Vector())/8; sz = max((p_ - ce).length for p_ in bb)
        if (ce - lc).length < .075 and sz < .08: q.hide_render = True
    for vl in sc.view_layers:
        for g in list(vl.lightgroups): vl.lightgroups.remove(g) if hasattr(vl.lightgroups, "remove") else None
