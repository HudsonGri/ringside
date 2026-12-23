"""S8: the tyres read cream, because the shot's own low sun and kick lamp mirror in the wet rubber. They get both lights only weakly and without the mirror.
blender -b scenes/reel_dirt.blend -P scripts/reel_dirt_tyre.py -- [k=.35] [save=scenes/reel_dirt2.blend] [test=13,48 out=renders/reel/tyre]"""
import bpy, sys, os
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q); R = os.path.expanduser("~/ring"); sc = bpy.context.scene; k = float(a.get("k", .35))
T = [o for o in bpy.data.objects if o.name.startswith("R2_TYRE_")]; only = bpy.data.collections.new("LL_TYRES"); [only.objects.link(o) for o in T]
for nm in ("S8_SUN", "S8_KICK"):
    l = bpy.data.objects[nm]; rc = l.light_linking.receiver_collection
    if rc is None: rc = bpy.data.collections.new("LL_" + nm); l.light_linking.receiver_collection = rc
    n2 = bpy.data.collections.new("LL_%s_NOTYRE" % nm); [n2.children.link(c) for c in rc.children]; [n2.objects.link(o) for o in rc.objects]; [n2.objects.link(o) for o in T if o.name not in n2.objects]
    for c, q in zip(n2.objects, n2.collection_objects):
        if c in T: q.light_linking.link_state = "EXCLUDE"
    l.light_linking.receiver_collection = n2; o2 = l.copy(); o2.data = l.data.copy(); o2.name = nm + "_TYRE"; o2.data.energy = l.data.energy*k; o2.visible_glossy = False; [c.objects.link(o2) for c in l.users_collection]; o2.light_linking.receiver_collection = only
print("TYRES", [o.name for o in T], "lights", k)
if "save" in a: bpy.ops.wm.save_as_mainfile(filepath=f"{R}/{a['save']}", compress=True); print("SAVED", a["save"])
if "test" in a:
    sys.path.insert(0, R + "/scripts"); import lib_ring as L; L.gpu(48); sc.cycles.adaptive_threshold = .04; r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 818, 100; im = r.image_settings; im.media_type, im.file_format, im.color_depth = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER", "16"; os.makedirs(os.path.dirname(f"{R}/{a['out']}"), exist_ok=True)
    for n in map(int, a["test"].split(",")): f = 280 + (n - 1)/8; sc.frame_set(int(f), subframe=f - int(f)); r.filepath = f"{R}/{a['out']}_{n:04d}.exr"; bpy.ops.render.render(write_still=True); print("DONE", n)
