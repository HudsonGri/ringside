"""The finished slow-motion shot S8 on top of a complete film scene: dirt, travelling camera CAM_S8, its own low sun, a light on the tread, drops and crumbs on the lens.
blender -b scenes/R5.blend -P scripts/fxslow_shot.py -- out=scenes/reel_dirt.blend [strip=1]
Picture n (1 to 96) = film frame 280 + (n - 1)/8: scene.frame_set(int(f), subframe=f - int(f)). Shutter .0125 film frames."""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

R = os.path.expanduser("~/ring")
for p in (os.path.dirname(os.path.abspath(__file__)), R + "/scripts", R + "/fxs"):
    sys.path.insert(0, p)
import fxslow_apply

fxslow_apply.install(leaves=False)                              # the film's leaves are flat cards, made for 17 m
import fxslow_cam as SC

a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q) if "--" in sys.argv else {}
sc, C, O = bpy.context.scene, bpy.data.collections, bpy.data.objects
root = O["LEAD_ROOT"]
if a.get("strip", "1") == "1":                                  # our own car is behind the camera
    for n in ("COCKPIT", "DRIVER"):
        for o in list(C[n].all_objects) if n in C else []:
            if o.type != "EMPTY" and o.name != "EGO":
                O.remove(o)
    for o in list(O):                                           # lights of our cabin
        if o.type == "LIGHT" and o.name in ("DAY_C", "DAY_C_G", "DAY_L", "DAY_R", "FILL", "HUB", "REAR_L", "REAR_R", "HP77_KICK"):
            O.remove(o)
for o in list(O):                                               # the film's dirt, dust and road spray: made for whole film frames, they would jump every eighth picture (their hide switches are animated, so they are taken out)
    if o.name in ("FX_0", "FX_1", "FX_2", "FX_3", "FX_4") or (o.type == "VOLUME" and not o.name.startswith("FXS_DUST")):
        print("S8 without", o.name)
        O.remove(o)
S8 = C.new("S8")
sc.collection.children.link(S8)
# ------- camera
d = bpy.data.cameras.new("CAM_S8")
cam = O.new("CAM_S8", d)
S8.objects.link(cam)
cam.parent, cam.rotation_mode = root, "QUATERNION"
d.sensor_width, d.lens, d.clip_start, d.clip_end = 36, SC.LENS, .02, 40000
d.dof.use_dof, d.dof.aperture_fstop, d.dof.focus_distance, d.dof.aperture_blades = True, float(a.get("fstop", 16)), float(a.get("focus", 1.05)), 9
last = None
for n in range(-6, 104):
    p, t = Vector(SC.pos(n)), Vector(SC.aim(n))
    q = (p - t).to_track_quat("Z", "Y") @ Matrix.Rotation(float(SC.roll(n)), 3, "Z").to_quaternion()
    if last and q.dot(last) < 0:
        q.negate()
    last = q
    cam.location, cam.rotation_quaternion = p, q
    f = 280 + (n - 1) / 8
    cam.keyframe_insert("location", frame=f), cam.keyframe_insert("rotation_quaternion", frame=f)
for l in cam.animation_data.action.layers:
    for st in l.strips:
        for b in st.channelbags:
            for c in b.fcurves:
                for k in c.keyframe_points:
                    k.interpolation = "LINEAR"
sc.camera = cam


# ------- light
def coll(name, *parts):
    c = C.new(name)
    for q in parts:
        if q in C:
            c.children.link(C[q])
    return c


sun = bpy.data.lights.new("S8_SUN", "SUN")
sun.energy, sun.angle, sun.color = float(a.get("sun", 9)), math.radians(2.2), (1.0, .83, .62)
o = O.new("S8_SUN", sun)
S8.objects.link(o)
o.parent = root
az, el = math.radians(float(a.get("az", 52))), math.radians(float(a.get("el", 18)))      # from ahead on the right, low: through grass, drops and earth towards the lens
o.matrix_basis = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_matrix().to_4x4()
o.light_linking.receiver_collection, o.light_linking.blocker_collection = coll("LL_S8_SUN", "FXSLOW", "LEAD", "WORLD"), coll("LL_S8_SHADOW", "FXSLOW", "LEAD")
k = bpy.data.lights.new("S8_KICK", "AREA")
k.shape, k.size, k.size_y, k.energy, k.color = "RECTANGLE", 1.0, .5, float(a.get("kick", 55)), (1, .93, .84)
o = O.new("S8_KICK", k)
S8.objects.link(o)
o.parent = root
p, t = Vector((2.1, -3.6, 1.0)), Vector((.80, -1.55, .25))
o.matrix_basis = Matrix.Translation(p) @ (p - t).to_track_quat("Z", "Y").to_matrix().to_4x4()
o.light_linking.receiver_collection, o.visible_camera = coll("LL_S8_KICK", "FXSLOW", "LEAD"), False
# ------- what sticks to the front lens from picture 60 on
r = np.random.default_rng(31)
lib = {m.name.split("_", 2)[2]: m for m in bpy.data.meshes if m.name.startswith("FXSM_")}
beads, crumbs = [m for n, m in lib.items() if n.startswith("bead")], [m for n, m in lib.items() if n.startswith("crumb")]
Z = -.046
for i, n in enumerate(np.round(np.r_[np.linspace(60, 80, 5), np.linspace(83, 93, 6)] + r.uniform(-1, 1, 11))):
    wet = i % 5 != 2
    s = float(np.clip(r.lognormal(np.log(.00048 if wet else .0010), .40), .0003, .0014))
    m = beads[i % len(beads)] if wet else crumbs[i % len(crumbs)]
    o = O.new(f"S8_LENS_{i:02d}", m)
    S8.objects.link(o)
    o.parent = cam
    size = max(abs(v.co.x) for v in m.vertices)
    x, y = r.uniform(-.0215, .0215), r.uniform(-.0088, .0088)
    if abs(x) < .007 and abs(y) < .004:                         # the middle stays clear
        x += .010 * np.sign(x + 1e-6)
    o.location, o.rotation_euler = (x, y, Z), (r.uniform(0, .5), r.uniform(0, .5), r.uniform(0, 6.28))
    o.scale = Vector((1, r.uniform(1, 1.6) if wet else 1, .38 if wet else .8)) * (s / size)
    for dd in ("hide_render", "hide_viewport"):
        for f, h in ((200, True), (280 + (n - 1.5) / 8, False)):
            setattr(o, dd, h)
            o.keyframe_insert(dd, frame=f)
    for l in o.animation_data.action.layers:
        for st in l.strips:
            for b in st.channelbags:
                for c in b.fcurves:
                    for kp in c.keyframe_points:
                        kp.interpolation = "CONSTANT"
# ------- the sun of our cabin does not light the drops on the lens
S8L = C.new("S8_LENS")
S8.children.link(S8L)
for o in list(S8.objects):
    if o.name.startswith("S8_LENS_"):
        S8.objects.unlink(o)
        S8L.objects.link(o)
for o in O:
    if o.type == "LIGHT" and o.name in ("KEYSUN", "SUN") and o.light_linking.receiver_collection:
        rcv = o.light_linking.receiver_collection
        rcv.children.link(S8L)
        rcv.collection_children[list(rcv.children.keys()).index("S8_LENS")].light_linking.link_state = "EXCLUDE"
# ------- stalks and leaves of the verge that would stand right in front of the lens on its way are taken out, brambles 2.4 m to both sides, dry grass and leaves 1.25 m
z = np.load(R + "/tmp/fxs_pose.npz")
way = np.array([(z["root"][int(80 + n + 7)] @ np.r_[SC.pos(n), 1])[:3] for n in range(-20, 100)])


def nearest(P, Q):
    d = np.full(len(P), 9e9)
    k = ((P > Q.min(0) - 2) & (P < Q.max(0) + 2)).all(1)
    if k.any():
        d[k] = np.sqrt(((P[k][:, None] - Q[None]) ** 2).sum(-1)).min(1)
    return d


hid = []
for o in list(O):
    reach = next((v for k, v in dict(S_BRAMBLE=2.4, S_BRACKEN=2.0, S_USHRUB=2.0, S_DRYGRASS=1.25, S_BANKGRASS=1.25, S_LEAF=1.25).items() if o.name.startswith(k)), None)
    if o.type != "MESH" or reach is None or not o.modifiers or len(o.data.polygons):
        continue
    me = o.data.copy() if o.data.users > 1 else o.data
    o.data = me
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    P = co.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
    k = np.where(nearest(P[:, :2], way[:, :2]) < reach)[0]
    if len(k):
        import bmesh
        b = bmesh.new()
        b.from_mesh(me)
        b.verts.ensure_lookup_table()
        bmesh.ops.delete(b, geom=[b.verts[int(i)] for i in k], context="VERTS")
        b.to_mesh(me)
        b.free()
        hid.append((o.name, len(k)))
sc.render.use_motion_blur, sc.render.motion_blur_shutter, sc.cycles.rolling_shutter_type = True, .0125, "NONE"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage, sc.render.use_border = 3840, 1636, 100, False
sc.cycles.volume_bounces = 1
sc["reel_shot"], sc["reel_map"] = "S8", "n = 1..96 -> film frame 280 + (n - 1)/8"
sc.frame_start, sc.frame_end = 280, 292
sc.frame_set(280)
print("S8 ready, hidden", hid)
print("S8 objects of the verge", [(o.name, len(o.data.vertices)) for o in O if o.type == "MESH" and o.name.startswith("S_")][:40])
if "out" in a:
    for _ in range(3):
        bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=f"{R}/{a['out']}", compress=False)
    print("S8 SAVED", a["out"], round(os.path.getsize(f"{R}/{a['out']}") / 1e6), "MB")
