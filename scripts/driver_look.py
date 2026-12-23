"""Look-dev render of the driver through the hero lens. blender -b [scenes/ego_base.blend] -P driver_look.py -- out.png mode=clay crop=x0,y0,x1,y1 scale=1 samples=64 mesh=a.npz[:key] ..."""
import bpy, sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_ring as L
a = sys.argv[sys.argv.index("--") + 1:]
out = a[0]
K = dict(q.split("=", 1) for q in a[1:])
sc = L.gpu(int(K.get("samples", 64)))
sc.render.use_persistent_data = False
cam = L.hero_camera(res_scale=float(K.get("scale", 1)))
if "crop" in K:
    x0, y0, x1, y1 = map(float, K["crop"].split(","))
    sc.render.use_border = True
    sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x = x0 / 1920, x1 / 1920
    sc.render.border_min_y, sc.render.border_max_y = 1 - y1 / 818, 1 - y0 / 818


def mat(name, col, rough=.6, sheen=0.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Sheen Weight"].default_value = sheen
    return m


def mesh(name, V, F, m, sub=1, smooth=2):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V, float).tolist(), [], np.asarray(F, int).tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    me.materials.append(m)
    if smooth:
        s = o.modifiers.new("sm", "SMOOTH")
        s.factor = .5
        s.iterations = smooth
    if sub:
        s = o.modifiers.new("ss", "SUBSURF")
        s.levels = s.render_levels = sub
    return o


for n in ("Cube", "Light"):                                    # factory scene leftovers
    if n in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[n])
for o in list(sc.objects):
    if o.type == "MESH" and any(m and any(k in m.name for k in ("Glass", "Lens")) for m in o.data.materials):
        o.hide_render = True
clay = K.get("mode", "clay") == "clay"
c_int = mat("cl_int", (.30, .30, .30), .7)
if clay:
    for o in sc.objects:
        if o.type == "MESH":
            for s in o.material_slots:
                s.material = c_int
if K.get("hide_seat", "1") == "1" and "Interior_Interior_0" in bpy.data.objects:
    # the stock road seat is part of the interior mesh: drop its faces in the driver's volume
    import bmesh
    o = bpy.data.objects["Interior_Interior_0"]
    bm = bmesh.new()
    bm.from_mesh(o.data)
    kill = [f for f in bm.faces if (lambda c: c.x < -0.03 and c.y < 0.36 and c.z > 0.16 and c.x > -0.66 and c.z < 1.0)(f.calc_center_median())]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.to_mesh(o.data)
cols = dict(suit=(.42, .42, .42), glove=(.42, .42, .42), body=(.35, .30, .27), belt=(.4, .4, .4))
g = np.load(os.path.expanduser("~/ring/driver/grip.npz"))
c, M = g["c"], g["M"]
if "side" in K:                                               # plain studio view for judging folds: side=ex,ey,ez,tx,ty,tz,lens
    from mathutils import Vector
    q = list(map(float, K["side"].split(",")))
    cam.data.type = "PERSP"
    cam.data.lens = q[6]
    cam.location = q[:3]
    cam.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    sc.render.use_border = False
    sc.render.resolution_x, sc.render.resolution_y = 900, 760
    for o in sc.objects:
        if o.type == "MESH":
            o.hide_render = True
    li = bpy.data.objects.new("key", bpy.data.lights.new("key", "AREA"))
    li.data.energy = 22
    li.data.size = .5
    li.location = (q[0] + .2, q[1] + 1.1, q[2] + 1.0)
    li.rotation_euler = (Vector(q[3:6]) - li.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(li)
if K.get("gloves", "1") == "1":
    gm = mat("glove", (.42, .42, .42), .7)
    d0 = np.load(os.path.expanduser("~/ring/" + K["drape"]))
    mesh("gR", d0["gR"], g["F"], gm, 1, 0)
    mesh("gL", d0["gL"], g["FL"], gm, 1, 0)
d = np.load(os.path.expanduser("~/ring/" + K["drape"]))
X = d["frames"][int(K.get("frame", -1))]
so = mesh("suit", X, d["F"], mat("suit", (.42, .42, .42), .75, .3), int(K.get("sub", 1)), int(K.get("smooth", 2)))
if K.get("strain") and "su" in d.files:                        # red = stretched, blue = compressed
    q = np.maximum(d["su"], d["sv"]) - 1
    ca = so.data.color_attributes.new("st", "FLOAT_COLOR", "CORNER")
    v = np.clip(q / 0.15, -1, 1)
    col = np.c_[.45 + .5 * np.clip(v, 0, 1), .45 - .4 * np.abs(v), .45 + .5 * np.clip(-v, 0, 1), np.ones(len(v))]
    ca.data.foreach_set("color", np.repeat(col, 3, 0).ravel())
    nt_ = so.data.materials[0].node_tree
    vc = nt_.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "st"
    nt_.links.new(vc.outputs[0], nt_.nodes["Principled BSDF"].inputs["Base Color"])
b, Fb = d["body"], d["bodyF"]
T = d["T"]
keep = (b[Fb].mean(1)[:, 2] > (.80 if K.get("kit") else .74)) & (np.abs(b[Fb].mean(1)[:, 0] + .362) < .14) & (b[Fb].mean(1)[:, 1] < .24)
mesh("body", b, Fb[keep], mat("body", (.33, .30, .28), .6), 1, 0)
if K.get("kit"):                                                # KITDRAW: helmet, HANS, straps, seat as clay
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.chdir(os.path.expanduser("~/ring"))
    import driver_fit as FT
    import driver_belts_mesh as BM
    KT = FT.kit()
    Hx, Hm = FT.helmet_xf(d["T"]), FT.hans_xf()
    for n, k in KT.items():
        if n.startswith(("hans_strip", "visor_tearoff")):
            continue
        yoke = n in ("hans_shell", "hans_padding_L", "hans_padding_R", "hans_connect_L", "hans_connect_R") or n.startswith("hans_screw")
        mesh(n, FT.ap(Hm if yoke else Hx, k["V"]), k["F"], mat(n, (.10, .10, .11) if "glass" in n or "hans" in n else (.5, .5, .5), .5), 0, 0)
    for n, (v, f) in BM.straps("driver/belts.npz").items():
        mesh(n, v, f, mat(n, (.42, .10, .08), .7), 0, 0)
    if os.path.exists("driver/seat.npz") and K.get("seat", "1") == "1":
        s_ = np.load("driver/seat.npz")
        mesh("seat", s_["V"], s_["F"], mat("seat", (.12, .12, .13), .5), 0, 0)
if "sun" in K:                                                # sun=azimuth from +Y towards +X, elevation, strength
    from mathutils import Vector
    az, el, s_ = map(float, K["sun"].split(","))
    li = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    li.data.energy, li.data.angle = s_, math.radians(1.5)
    az, el = math.radians(az), math.radians(el)
    li.rotation_euler = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
    sc.collection.objects.link(li)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = nt.nodes["Background"]
hd = K.get("hdri")
if hd:
    e = nt.nodes.new("ShaderNodeTexEnvironment")
    e.image = bpy.data.images.load(os.path.expanduser("~/ring/" + hd))
    mp = nt.nodes.new("ShaderNodeMapping")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp.inputs["Rotation"].default_value[2] = math.radians(float(K.get("hrot", 0)))
    nt.links.new(tc.outputs["Generated"], mp.inputs[0])
    nt.links.new(mp.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], bg.inputs[0])
else:
    bg.inputs[0].default_value = (.80, .88, 1, 1)
bg.inputs[1].default_value = float(K.get("sky", 1.0))
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - High Contrast" if K.get("hc", "1") == "1" else "AgX - Medium High Contrast"
sc.view_settings.exposure = float(K.get("ev", 2.2 if clay else 2.0))
sc.render.filepath = os.path.expanduser("~/ring/" + out)
sc.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
