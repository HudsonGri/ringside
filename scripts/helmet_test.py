"""Look tests. blender -b [scenes/shot_lite.blend] -P helmet_test.py -- mode=studio|cockpit maps=DIR out=PREFIX [visor=22] [tear=1] [kind=blue|fire] [px=] [spp=]
studio: [views=hero,rq,...] [size=900] [dist=1.12] [tx,ty,tz] [save=file.blend]   cockpit: [frame=150] [scale=2.5] [crop=x0,y0,x1,y1|none] [sunaz= sunel= sun= sunsize=] [kick=0]"""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L, helmet_paint as HP
from mathutils import Matrix, Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:]); mode = a.get("mode", "studio"); S = .0079; W = L.R + "/helmet_wip"; OP = W + "/src/helmet-opacity.tga"; f_ = lambda k, d: float(a.get(k, d))
VIS = ("visor_glass", "visor_sticker", "visor_tearoff", "visor_tearoff_C_L", "visor_tearoff_C_R"); PIV = Vector((0, 2.46*S, 29.52*S))                                                    # pivot = centre of the two big hex screws
def open_visor(objs, deg):
    M = Matrix.Translation(PIV) @ Matrix.Rotation(math.radians(deg), 4, "X") @ Matrix.Translation(-PIV)
    for o in objs:
        if HP.kit(o) in VIS: o.matrix_basis = M @ o.matrix_basis
def common(spp): L.gpu(int(spp)); bpy.context.scene.render.use_motion_blur = False
if mode == "studio":
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; bpy.ops.wm.obj_import(filepath=W + "/src/kit.obj", forward_axis="Y", up_axis="Z"); M = Matrix(((-S, 0, 0, 0), (0, 0, S, 0), (0, S, 0, 0), (0, 0, 0, 1))); parts = []; rig = bpy.data.objects.new("RIG_HELMET", None); sc.collection.objects.link(rig)
    for o in list(bpy.data.objects):
        if o.type != "MESH": continue
        if o.name.startswith(("ped_rear_legacy", "ped_ear", "ped_top", "front_spoiler", "hans_shell", "hans_pad", "hans_connect", "hans_screw", "hans_strip", "hans_fast")): bpy.data.objects.remove(o); continue
        o.data.transform(M @ o.matrix_world); o.matrix_world = Matrix.Identity(4); o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool)); o.parent = rig; parts.append(o)
        if o.name in ("helmet_shell", "visor_glass", "ped_rear_2020"): q = o.modifiers.new("s", "SUBSURF"); q.levels, q.render_levels, q.uv_smooth = 0, 1, "PRESERVE_BOUNDARIES"
    open_visor(parts, f_("visor", 0)); HP.apply(parts, a["maps"], opacity=OP, px=f_("px", .22), visor_kind=a.get("kind", "blue"), extra=a.get("extra", "1") == "1", pack=False, fill=0)
    DEF = dict(rubberMat=HP.plain("HP77_RUBBER", (.018, .018, .019), .55), airIntakeMat=HP.plain("HP77_DUCT", (.02, .02, .021), .38), hardPlasticMat=bpy.data.materials.get("HP77_POLY") or HP.plain("HP77_POLY", (.024, .024, .026), .36), insideMat=HP.plain("HP77_LINING", (.02, .02, .022), .9))
    for o in parts:
        for s in o.material_slots:
            k = s.material.name.split(".")[0] if s.material else ""
            if k in DEF: s.material = DEF[k]
        if o.name.startswith("visor_tearoff") and a.get("tear", "1") == "0": o.hide_render = True
    common(a.get("spp", 256)); im = sc.render.image_settings; im.file_format = "JPEG"; im.quality = 95; w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.045, .048, .055, 1)
    def soft(n, loc, size, e, tgt=(0, 0, .21), sy=None, kind="AREA"):
        d = bpy.data.lights.new(n, kind); d.energy = e; o = bpy.data.objects.new(n, d); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        if kind == "AREA": d.size = size
        if sy: d.shape = "RECTANGLE"; d.size_y = sy
    soft("top", (0, .1, 1.5), 1.1, 26); soft("kR", (1.25, .55, .75), .30, 17, sy=1.3); soft("kL", (-1.25, .4, .7), .30, 13, sy=1.3); soft("rim", (.5, -1.4, .9), .7, 13); soft("rim2", (-.9, -1.1, .5), .5, 7); soft("fr", (.2, 1.6, .35), .9, 9)
    if "spot" in a: soft("spot", (1.6, .9, 1.5), .03, f_("spot", 40))                                                  # a small hard source shows chips, swirls and dust
    bpy.ops.mesh.primitive_plane_add(size=9, location=(0, 0, .06)); fl = HP.T("floor"); fl.i(fl.p, Base_Color=(.03, .031, .034), Roughness=.35); bpy.context.object.data.materials.append(fl.m)
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 85; cam.data.clip_start = .01; sc.render.resolution_x = sc.render.resolution_y = int(a.get("size", 900)); sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = f_("ev", .4)
    V = dict(hero=(.529, -.192, .048), right=(1, .02, .06), rq=(.80, -.75, .35), back=(.12, -1, .22), q34=(.75, .8, .35), front=(.12, 1, .15), top=(.02, -.35, 1), l34=(-.75, .8, .3), rl=(-.8, -.7, .3), under=(.75, .7, -.05))
    for v in a.get("views", "hero,rq,q34,back").split(","):
        d = Vector(V[v]).normalized(); t = Vector([float(q) for q in a["tgt"].split(",")]) if "tgt" in a else Vector((0, .012, .205)); cam.location = t + d*f_("dist", 1.12); cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); sc.render.filepath = f"{a['out']}_{v}.jpg"; bpy.ops.render.render(write_still=True); print("DONE", v)
    if a.get("save"): bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a["save"]), compress=True)
else:
    sc = bpy.context.scene; dr = [o for o in bpy.data.objects if o.name.startswith("DRV_") and o.type == "MESH"]; [HP.guard(o) for o in bpy.data.objects if o.type == "MESH"]
    if f_("visor", 0) and a.get("force", "1") == "1": open_visor(dr, f_("visor", 0))
    HP.apply(dr, a["maps"], opacity=OP, px=f_("px", .75), visor_kind=a.get("kind", "blue"), extra=a.get("extra", "1") == "1", pack=False, fill=f_("fill", .30))
    if a.get("tear", "1") == "0": [setattr(o, "hide_render", True) for o in dr if HP.kit(o).startswith("visor_tearoff")]
    if "sunaz" in a:
        so = bpy.data.objects["SUN"]; az, el = math.radians(f_("sunaz", -48)), math.radians(f_("sunel", 17)); so.rotation_mode = "XYZ"; so.rotation_euler = Vector((math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
        if "sun" in a: so.data.energy = f_("sun", 2); so.hide_render = f_("sun", 2) <= 0
        if "sunsize" in a: so.data.angle = math.radians(f_("sunsize", 1))
    common(a.get("spp", 256)); s = f_("scale", 2.5); r = sc.render; r.resolution_x, r.resolution_y = round(1920*s), round(818*s); im = r.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"
    if a.get("crop") != "none": x0, y0, x1, y1 = [float(q) for q in a.get("crop", "240,0,680,440").split(",")]; r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
    keys = [float(q) for q in a["key"].split(",")] if "key" in a else [None]                                          # low sun through the passenger window: degrees right of ahead, in the car frame
    if keys[0] is not None:
        for q in ("KEYSUN", "SUN"):
            if q in bpy.data.objects: bpy.data.objects[q].hide_render = True
        d = bpy.data.lights.new("TESTSUN", "SUN"); d.energy = f_("keyw", 9); d.angle = math.radians(.9); d.color = (1.0, .80, .56); ks = bpy.data.objects.new("TESTSUN", d); sc.collection.objects.link(ks); ks.parent = bpy.data.objects["EGO"]
    for f in a.get("frame", "150").split(","):
        sc.frame_set(int(f))
        for k in keys:
            if k is not None: al, el = math.radians(k), math.radians(f_("keyel", 17)); ks.rotation_euler = Vector((math.sin(al)*math.cos(el), math.cos(al)*math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
            r.filepath = f"{a['out']}_{int(f):04d}{'' if k is None else f'k{int(k):03d}'}.exr"; bpy.ops.render.render(write_still=True); print("DONE", f, k)
