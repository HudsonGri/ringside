"""Look-dev render of out/driver.blend through the hero lens inside the stock interior.
blender -b [scenes/ego_base.blend] -P driver_view.py -- out.png blend=out/driver.blend crop=x0,y0,x1,y1 scale=1 samples=96 hdri=... hrot=.. ev=.. [side=ex,ey,ez,tx,ty,tz,lens] [frame=n]"""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_ring as L
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]
K = dict(q.split("=", 1) for q in a[1:])
R = os.path.expanduser("~/ring/")
sc = L.gpu(int(K.get("samples", 96)))
sc.render.use_persistent_data = False
for n in ("Cube", "Light"):
    if n in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[n])
for o in sc.objects:                                          # stock car: drop glass and road seat, dark interior
    if o.type == "MESH" and any(m and any(k in m.name for k in ("Glass", "Lens")) for m in o.data.materials):
        o.hide_render = True
if "Interior_Interior_0" in bpy.data.objects:
    import bmesh
    o = bpy.data.objects["Interior_Interior_0"]
    bm = bmesh.new()
    bm.from_mesh(o.data)
    kill = [f for f in bm.faces if (lambda c: c.x < -0.03 and c.y < 0.36 and c.z > 0.16 and c.x > -0.66 and c.z < 1.0)(f.calc_center_median())]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.to_mesh(o.data)
WHEEL = None
if "Interior_Interior_0" in bpy.data.objects and os.path.exists(R + "driver/wheel.npz"):
    import numpy as np, bmesh
    from mathutils import Matrix, kdtree
    w_, f_ = np.load(R + "driver/wheel.npz"), np.load(R + "driver/wheel_fit.npz")
    o = bpy.data.objects["Interior_Interior_0"]
    ce = w_["V"][w_["F"]].mean(1)
    kd = kdtree.KDTree(len(ce))
    for i, p in enumerate(ce):
        kd.insert(p, i)
    kd.balance()
    bm = bmesh.new()
    bm.from_mesh(o.data)
    kill = [f for f in bm.faces if abs(f.calc_center_median().x + .36) < .25 and abs(f.calc_center_median().y - .47) < .16 and kd.find(o.matrix_world @ f.calc_center_median())[2] < .012]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.to_mesh(o.data)
    me = bpy.data.meshes.new("wheel_dev")
    C_ = f_["c"]
    me.from_pydata((w_["V"] - C_).tolist(), [], w_["F"].tolist())
    WHEEL = bpy.data.objects.new("wheel_dev", me)
    me.materials.append(o.data.materials[0])
    sc.collection.objects.link(WHEEL)
    WHEEL.location = C_
m = bpy.data.materials.new("int")
m.use_nodes = True
p = m.node_tree.nodes["Principled BSDF"]
p.inputs["Base Color"].default_value = (.045, .045, .048, 1)
p.inputs["Roughness"].default_value = .62
for o in sc.objects:
    if o.type == "MESH":
        for s in o.material_slots:
            s.material = m
if K.get("seat", "1") == "1" and os.path.exists(R + "driver/seat.npz"):
    import numpy as np
    d = np.load(R + "driver/seat.npz")
    me = bpy.data.meshes.new("seat")
    me.from_pydata(d["V"].tolist(), [], d["F"].tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(m)
    sc.collection.objects.link(bpy.data.objects.new("seat", me))
if K.get("cabin", "0") == "1":                                # the cockpit's surfaces (driver/collide.npz) instead of the stock car
    import numpy as np
    for o in list(sc.objects):
        if o.type == "MESH":
            bpy.data.objects.remove(o)
    d = np.load(R + "driver/collide.npz")
    f_ = np.load(R + "driver/wheel_fit.npz")
    tone = dict(wheel=(.030, .030, .032, .72), paddle_R=(.05, .05, .052, .35), paddle_L=(.05, .05, .052, .35), seat=(.018, .018, .02, .4), cage=(.10, .10, .105, .5), headliner=(.05, .05, .052, .9), console=(.07, .07, .074, .6), dash=(.06, .06, .063, .7), door=(.05, .05, .053, .7), socket=(.05, .05, .05, .5))
    for k in tone:
        me = bpy.data.meshes.new("cab_" + k)
        off = f_["c"] if k == "wheel" else np.zeros(3)
        me.from_pydata((d[k + "_V"] - off).tolist(), [], d[k + "_F"].tolist())
        mm = bpy.data.materials.new("cab_" + k)
        mm.use_nodes = True
        q = mm.node_tree.nodes["Principled BSDF"]
        q.inputs["Base Color"].default_value = (*tone[k][:3], 1)
        q.inputs["Roughness"].default_value = tone[k][3]
        me.materials.append(mm)
        o = bpy.data.objects.new("cab_" + k, me)
        sc.collection.objects.link(o)
        if k == "wheel":
            WHEEL = o
            o.location = off
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        try:
            me.set_sharp_from_angle(angle=.6)
        except Exception:
            pass
L.append(R + K.get("blend", "out/driver.blend"), collections=["DRIVER"])
cam = L.hero_camera(res_scale=float(K.get("scale", 1)))
if "crop" in K:
    x0, y0, x1, y1 = map(float, K["crop"].split(","))
    sc.render.use_border = sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x = x0 / 1920, x1 / 1920
    sc.render.border_min_y, sc.render.border_max_y = 1 - y1 / 818, 1 - y0 / 818
if "side" in K:
    q = list(map(float, K["side"].split(",")))
    cam.data.type = "PERSP"
    cam.data.lens = q[6]
    cam.location = q[:3]
    cam.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = int(K.get("w", 1000)), int(K.get("h", 800))
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = nt.nodes["Background"]
im = nt.nodes.new("ShaderNodeTexEnvironment")
im.image = bpy.data.images.load(R + K.get("hdri", "assets/hdri/kloofendal_overcast_puresky.hdr"))
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Rotation"].default_value = (0, 0, math.radians(float(K.get("hrot", 0))))
tc = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(tc.outputs["Generated"], mp.inputs[0])
nt.links.new(mp.outputs[0], im.inputs[0])
nt.links.new(im.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = float(K.get("sky", 1))
if "sun" in K:                                                # sun=azimuth(deg from +Y towards +X),elevation,strength
    az, el, s_ = map(float, K["sun"].split(","))
    li = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    li.data.energy, li.data.angle = s_, math.radians(.6)
    li.data.color = (1, .93, .82)
    az, el = math.radians(az), math.radians(el)
    li.rotation_euler = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
    sc.collection.objects.link(li)
sc.view_settings.view_transform = "AgX"
sc.view_settings.exposure = float(K.get("ev", 0))
if "frame" in K:
    sc.frame_set(int(K["frame"]))
sc.render.image_settings.file_format = "PNG"
W_ = bpy.data.objects.get("STEER") or None
import numpy as np
tel = np.genfromtxt(R + "data/telemetry.csv", delimiter=",", names=True) if os.path.exists(R + "data/telemetry.csv") else None
wheel = [o for o in sc.objects if "teering" in o.name and o.type == "MESH"]
if "frames" in K:                                             # frames=1,60,177 or 200-300 : out.png becomes out_0001.png ...
    fr = [f for q in K["frames"].split(",") for f in (range(int(q.split("-")[0]), int(q.split("-")[1]) + 1) if "-" in q else [int(q)])]
    sc.render.use_persistent_data = True
    if K.get("blur", "0") == "1":
        sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, .62
    for f in fr:
        sc.frame_set(f)
        if WHEEL is not None and tel is not None:
            from mathutils import Matrix, Vector
            WHEEL.rotation_mode = "QUATERNION"
            WHEEL.rotation_quaternion = Matrix.Rotation(math.radians(float(tel["steer_deg"][min(f - 1, len(tel) - 1)])), 3, Vector(np.load(R + "driver/wheel_fit.npz")["n"])).to_quaternion()
        sc.render.filepath = os.path.join(R, a[0].replace(".png", f"_{f:04d}.png"))
        bpy.ops.render.render(write_still=True)
else:
    sc.render.filepath = os.path.join(R, a[0])
    bpy.ops.render.render(write_still=True)
