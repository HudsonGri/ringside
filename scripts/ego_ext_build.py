"""Our own car seen from outside: the driver's Aventador SVJ as a race car. Saves out/ego_ext.blend, collection EGO_EXT (the film itself never loads it).
Body: copies of the cockpit's own body meshes (EX_*), so that nothing seen from inside changes; wheels, lamps, exhaust and rear fins from the source model, which the cockpit leaves out.
usage: blender -b --factory-startup -P ego_ext_build.py -- [num=59] [out=...]"""
import bpy, bmesh, sys, os, math, json, numpy as np
sys.path[:0] = [os.path.expanduser("~/ring/scripts"), os.path.expanduser("~/ring/reel_car/scripts")]; import lib_ring as L
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import reel_parts as RP
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q); R = L.R; W = R + "/reel_car"; OUT = a.get("out", R + "/out/ego_ext.blend")
bpy.ops.wm.open_mainfile(filepath=W + "/src.blend"); sc = bpy.context.scene; D = bpy.data; col = D.collections.new("EGO_EXT"); sc.collection.children.link(col); SRC = {o.name: o for o in D.collections["CK_BODY"].objects}
WH = ["Wheels_Hubcap_0", "Wheels_Wheel Screw_0", "Wheels_Wheel Screw_0.001", "Wheels_Carbon_0"]; BR = ["Brake disk new_Brake disk_0"]; CA = ["Brake_Body_0", "Brake_Brake 2_0", "Brake_Brake wire_0", "Brake_Carbon_0"]
EXTRA = ["Taillights_Red Lights_0", "Taillights_Chrome_0", "Taillights_Aluminum_0", "Taillights_Carbon_0", "Taillights_Orange Lights_0", "Taillights_Dark Metal_0", "Taillights Glass_Glass Lights_0", "Exhaust_Exhaust_0", "Back Fins_Carbon_0", "Undercarriage_Undercarriage_0", "Motor_Engine_0"]
with D.libraries.load(R + "/scenes/ego_base.blend") as (s, d): d.objects = WH + BR + CA + EXTRA
BASE = {n: o for n, o in zip(WH + BR + CA + EXTRA, d.objects)}
def mat(n): m = D.materials.get(n) or D.materials.new(n); m.use_nodes = True; return m
def put(me, name, parent=None, mats=None):
    o = D.objects.new(name, me); col.objects.link(o); o.parent = parent
    if mats:
        if len(me.materials): me.materials.clear()                # (clearing resets the faces' material numbers: only for the model's own meshes)
        [me.materials.append(mat(m)) for m in (mats if isinstance(mats, (list, tuple)) else [mats])]
    return o
KEEP = {"Mirror_Mirror_0", "Emblem_Emblem_0"}
MM = {"ck_body_paint": "EX_PAINT", "ck_carbon": "EX_CARBON", "ck_alu_dark": "EX_DARKMETAL", "ck_alu_brushed": "EX_ALU", "ck_plastic_soft": "EX_PLASTIC", "ck_chrome": "EX_CHROME", "ck_piano": "EX_PIANO"}
OV = {"Caps_Carbon_0": "EX_PAINT", "Trunk_Carbon_0": "EX_PAINT", "Headlights_Front Light_0": "EX_DRL", "Headlights_Front Light Lens_0": "EX_PROJECTOR", "Headlights_Glass Lights_0": "EX_DRL", "Headlights Glass_Glass Lights_0": "EX_LAMPGLASS", "Body_Glass Lights_0": "EX_MARKER"}
for n in ("ck_carbon", "ck_alu_dark", "ck_alu_brushed", "ck_plastic_soft", "ck_chrome", "ck_piano"): c = D.materials[n].copy(); c.name = MM[n]
for n, o in SRC.items():
    if n in KEEP: continue
    me = o.data.copy(); me.transform(o.matrix_world); put(me, "EX_" + n, None, OV.get(n) or MM[o.data.materials[0].name])
XM = {"Taillights_Red Lights_0": "EX_TAIL", "Taillights_Chrome_0": "EX_CHROME", "Taillights_Aluminum_0": "EX_DARKMETAL", "Taillights_Carbon_0": "EX_CARBON", "Taillights_Orange Lights_0": "EX_TAILDARK", "Taillights_Dark Metal_0": "EX_DARKMETAL", "Taillights Glass_Glass Lights_0": "EX_LAMPGLASS", "Exhaust_Exhaust_0": "EX_TITAN", "Back Fins_Carbon_0": "EX_CARBON", "Undercarriage_Undercarriage_0": "EX_PLASTIC", "Motor_Engine_0": "EX_ENGINE"}
for n in EXTRA: o = BASE[n]; me = o.data; me.transform(o.matrix_world); put(me, "EX_" + n, None, XM[n])
# ---------- helpers
def add(name, bm, mats, parent=None, sharp=32):
    me = D.meshes.new(name); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(sharp)); return put(me, name, parent, mats)
def box(bm, lo, hi, bevel=0, seg=2, M=None):
    r = bmesh.ops.create_cube(bm, size=1.0); T = Matrix.Translation([(l + h)/2 for l, h in zip(lo, hi)]) @ Matrix.Diagonal((*[h - l for l, h in zip(lo, hi)], 1)); bmesh.ops.transform(bm, matrix=(M @ T) if M else T, verts=r["verts"])
    if bevel: bmesh.ops.bevel(bm, geom=list({e for v in r["verts"] for e in v.link_edges}), offset=bevel, segments=seg, profile=.5, affect="EDGES", clamp_overlap=True)
def bend(P, r=.10, n=8):
    P = [Vector(p) for p in P]; out = [P[0]]
    for i in range(1, len(P) - 1): p, u, v = P[i], P[i-1] - P[i], P[i+1] - P[i]; t = min(r, .45*u.length, .45*v.length); a_, b_ = p + u.normalized()*t, p + v.normalized()*t; out += [(1-k)**2*a_ + 2*k*(1-k)*p + k*k*b_ for k in [j/n for j in range(n+1)]]
    return out + [P[-1]]
def ribbon(name, P, w, t, m, ax=(1, 0, 0)):
    bm = bmesh.new(); ax = Vector(ax); R0 = []
    for i, p in enumerate(P): d = (P[min(i+1, len(P)-1)] - P[max(i-1, 0)]).normalized(); nn = d.cross(ax).normalized(); R0.append([bm.verts.new(p + ax*sx*w/2 + nn*sz*t/2) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for i in range(len(P) - 1): [bm.faces.new((R0[i][k], R0[i][(k+1) % 4], R0[i+1][(k+1) % 4], R0[i+1][k])) for k in range(4)]
    bm.faces.new(R0[0]); bm.faces.new(R0[-1][::-1]); return add(name, bm, m, None, 50)
bpy.context.view_layer.update()
def tree(objs):
    P, F, k = [], [], 0
    for o in objs: v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get("co", v); P += v.reshape(-1, 3).tolist(); F += [[i + k for i in p.vertices] for p in o.data.polygons]; k += len(o.data.vertices)
    return BVHTree.FromPolygons(P, F)
T_ = tree([o for o in col.objects if o.name.startswith("EX_") and not any(k in o.name for k in ("Engine_0", "Undercarriage", "Light"))])
def hit(p, d): h = T_.ray_cast(Vector(p), Vector(d).normalized()); return h[0], h[1]
# ---------- wheels: the model's own rims and brakes at race size, wet tyres, centre locks
def part(o, sx, sy, c, k):
    me = o.data.copy(); me.transform(o.matrix_world); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.delete(bm, geom=[f for f in bm.faces if not ((f.calc_center_median().x*sx > 0) and (f.calc_center_median().y*sy > 0))], context="FACES"); bm.to_mesh(me); bm.free(); me.transform(Matrix.Diagonal((k, k, k, 1)) @ Matrix.Translation(-c)); return me
WHEEL = {}
for k in ("FL", "FR", "RL", "RR"):
    sx, sy = (-1 if k[1] == "L" else 1), (1 if k[0] == "F" else -1); front = sy > 0; c0 = Vector((sx*(.8922 if front else .9112), sy*1.35, .3133 if front else .3733)); Rt, hw, kr, cam = (.322, .148, .93, 2.4) if front else (.355, .165, .90, 3.0); X = .884 if front else .905; g_ = math.radians(cam); zc = Rt*math.cos(g_) + (hw - .016)*math.sin(g_) - .013                                             # the inner edge carries the load: 13 mm of tyre are pressed flat
    hub = D.objects.new("EGO_HUB_" + k, None); col.objects.link(hub); hub.location = (sx*X, sy*1.35, zc); hub.rotation_euler = (0, -sx*g_, 0); e = D.objects.new("EGO_WHEEL_" + k, None); col.objects.link(e); e.parent = hub; WHEEL[k] = dict(x=sx*X, y=sy*1.35, z=zc, camber=-sx*g_, R=Rt)
    ri = (.2642 if front else .284)*kr
    for n, m in zip(WH + BR, ("EX_RIM", "EX_SCREW", "EX_SCREW", "EX_RIMLIP", "EX_DISC")): put(part(BASE[n], sx, sy, c0, kr), f"EGO_{n.split('_')[0].replace(' ', '')}_{n.split('_')[1].replace(' ', '')}_{k}" + (".b" if n.endswith(".001") else ""), e, m)
    for n, m in zip(CA, ("EX_CALIPER", "EX_DARKMETAL", "EX_PLASTIC", "EX_CARBON2")): put(part(BASE[n], sx, sy, c0, kr), f"EGO_{n.replace(' ', '_')}_{k}", hub, m)
    put(RP.race_tyre("EGO_TYRE_" + k, Rt, ri - .002, hw), "EGO_TYRE_" + k, e, "EX_TYRE"); hx = sx*(1.0449 - .8922)*kr if front else sx*(1.0759 - .9112)*kr; bm = bmesh.new(); RP.nut(bm, sx, hx - sx*.040); add("EGO_NUT_" + k, bm, ["EX_NUT", "EX_STEEL"], e, 28)
    ty = D.objects["EGO_TYRE_" + k]; tl = -sx*g_; nr = Vector((-math.sin(tl), 0, math.cos(tl))); RP.squash(ty, hub, (0, 0, 0), nr, -zc, (sx, 0, 0), Rt, ri); print("WHEEL", k, "R", Rt, "rim", round(ri, 4), "x", round(sx*X, 3), "outer", round(X + hw, 3), "hub z", round(zc, 4))
# ---------- race parts: tow straps, pins, aerial, number board, rain light
h, n_ = hit((-.52, 4, .20), (0, -1, 0)); print("front strap at", h); h2, _ = hit((.50, -4, float(a.get("strapz", .375))), (0, 1, 0)); print("rear strap at", h2)
def strap(name, c, s): ribbon(name, bend([c + Vector((0, s*q[0], q[1])) for q in ((-.06, .012), (.012, .010), (.060, -.006), (.066, -.070), (.044, -.098), (.022, -.070), (.012, -.006), (-.06, -.004))], .035, 6), .050, .0032, "EX_TOW")
if h: strap("EX_TOW_F", Vector((-.52, h.y - .01, h.z)), 1)
if h2: strap("EX_TOW_R", Vector((.50, h2.y + .01, h2.z)), -1)
bm = bmesh.new(); np_ = 0
for x, y in ((.46, 2.12), (.60, 1.62), (.60, -1.72), (.52, -.66)):
    for s in (-1, 1):
        h, nn = hit((s*x, y, 2), (0, 0, -1))
        if not h: continue
        nn = nn if nn.z > 0 else -nn; M = Matrix.Translation(h) @ nn.to_track_quat("Z", "Y").to_matrix().to_4x4(); bmesh.ops.create_cone(bm, cap_ends=True, segments=36, radius1=.0175, radius2=.0160, depth=.004, matrix=M @ Matrix.Translation((0, 0, .001))); bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=.0062, radius2=.0056, depth=.013, matrix=M @ Matrix.Translation((0, 0, .005))); box(bm, (-.016, -.0016, .0075), (.016, .0016, .0098), .0006, 1, M); np_ += 1
add("EX_PINS", bm, "EX_STEEL"); h, nn = hit((0, -.60, 2), (0, 0, -1)); print("PINS", np_, "roof", h); bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=.021, radius2=.012, depth=.018, matrix=Matrix.Translation((0, -.60, h.z + .008))); bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=.0032, radius2=.0022, depth=.170, matrix=Matrix.Translation((0, -.627, h.z + .096)) @ Matrix.Rotation(math.radians(18), 4, "X")); add("EX_AERIAL", bm, "EX_PLASTIC")
ys = [hit((x, -4, z), (0, 1, 0))[0] for x in (-.19, -.09, 0, .09, .19) for z in (.30, .34, .38, .42)]; yb = min(q.y for q in ys if q); print("board plane", round(yb, 3), [round(q.y, 2) if q else None for q in ys]); BZ = float(a.get("boardz", .345))
bm = bmesh.new(); box(bm, (-.2125, yb - .020, BZ - .0805), (.2125, yb + .06, BZ + .0805), .006, 3); add("EX_BOARD", bm, "EX_BLACK"); bm = bmesh.new(); q = [bm.verts.new(p) for p in ((-.205, yb - .0215, BZ - .073), (.205, yb - .0215, BZ - .073), (.205, yb - .0215, BZ + .073), (-.205, yb - .0215, BZ + .073))]; f = bm.faces.new(q); uv = bm.loops.layers.uv.new("UVMap"); [setattr(l_[uv], "uv", c) for l_, c in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1)))]; add("EX_PANEL", bm, "EX_PANEL")
RZ = BZ - .112; bm = bmesh.new(); box(bm, (-.140, yb - .018, RZ - .023), (.140, yb + .06, RZ + .023), .005, 3); add("EX_RAIN_BODY", bm, "EX_BLACK"); bm = bmesh.new(); box(bm, (-.132, yb - .0205, RZ - .016), (.132, yb - .012, RZ + .016), .002, 2); add("EX_RAIN", bm, "EX_RAINLED")
# ---------- wipers for the outside view: aero blade, connector, arm with cap nut; on the lines where the cockpit's own two lie
gl = D.objects.get("GLASS_WINDSCREEN") or next(o for o in D.objects if "WINDSCREEN" in o.name.upper()); v = np.empty(len(gl.data.vertices)*3, np.float32); gl.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ np.array(gl.matrix_world.to_3x3()).T + np.array(gl.matrix_world.translation); GT = BVHTree.FromPolygons(v.tolist(), [list(p.vertices) for p in gl.data.polygons])
def down(T, x, y): h = T.ray_cast(Vector((x, y, 2)), Vector((0, 0, -1))); return (h[0], h[1] if h[1].z > 0 else -h[1]) if h[0] else (None, None)
def sweep(bm, P, N, sec):                                          # sec(i, t) -> outline in (side, up) metres
    V = []
    for i, (p, n) in enumerate(zip(P, N)): d = (P[min(i+1, len(P)-1)] - P[max(i-1, 0)]).normalized(); s_ = d.cross(n).normalized(); n_ = s_.cross(d); V.append([bm.verts.new(p + s_*u + n_*w) for u, w in sec(i, i/(len(P) - 1))])
    m = len(V[0]); [bm.faces.new((V[i][k], V[i][(k+1) % m], V[i+1][(k+1) % m], V[i+1][k])) for i in range(len(V) - 1) for k in range(m)]; bm.faces.new(V[0]); bm.faces.new(V[-1][::-1])
for nm, p0, p1, pv in (("A", (-.499, 1.437), (.220, 1.431), (.135, 1.572)), ("B", (-.028, 1.536), (.507, 1.360), (.545, 1.520))):
    P, N = [], []
    for t in np.linspace(0, 1, 48):
        q, n = down(GT, p0[0] + (p1[0] - p0[0])*t, p0[1] + (p1[1] - p0[1])*t)
        if q: P.append(q); N.append(n)
    if len(P) < 20: print("WIPER", nm, "no glass"); continue
    bm = bmesh.new(); sweep(bm, P, N, lambda i, t: ((-.0007, .0002), (.0007, .0002), (.0009, .0065), (.0030, .0072), (.0030, .0115), (-.0030, .0115), (-.0030, .0072), (-.0009, .0065))); add("EX_WIPER_RUBBER_" + nm, bm, "EX_BLACK", None, 40); bm = bmesh.new(); k_ = lambda t: .55 + .45*min(1, min(t, 1 - t)/.16)
    sweep(bm, P, N, lambda i, t: ((-.0068, .0105), (.0068, .0105), (.0064, .0125), (.0036, .0140), (.0016, .0140 + .0065*k_(t)), (.0002, .0145 + .0065*k_(t)), (-.0012, .0140 + .0055*k_(t)), (-.0050, .0135))); i = len(P)//2; c, n = P[i], N[i]; d = (P[i+1] - P[i-1]).normalized(); s_ = d.cross(n).normalized(); M = Matrix.Translation(c) @ Matrix((d, s_, n)).transposed().to_4x4(); box(bm, (-.026, -.0088, .0118), (.026, .0088, .0265), .0026, 3, M); add("EX_WIPER_BLADE_" + nm, bm, "EX_WIPER", None, 34)
    h = T_.ray_cast(Vector((pv[0], pv[1], 2)), Vector((0, 0, -1))); g0 = down(GT, *pv); z0 = max([q.z for q in (h[0], g0[0]) if q]); up = N[i]; b0 = Vector((pv[0], pv[1], z0 + .012)); e_ = c + n*.0225; A_, U_ = [], []
    for t in np.linspace(0, 1, 40): q = b0.lerp(e_, t); g1 = down(GT, q.x, q.y); lo = (g1[0].z + .019) if g1[0] else q.z; q.z = max(q.z + .010*math.sin(math.pi*t), lo); A_.append(q); U_.append(up)
    bm = bmesh.new(); w_ = lambda t: .0118 - .0052*t if t > .20 else .0140 - .0022*(t/.20)**4; t_ = lambda t: .0052 - .0018*t if t > .20 else .0076; sweep(bm, A_, U_, lambda i, t: ((-w_(t), -t_(t)), (w_(t), -t_(t)), (w_(t), t_(t)*.35), (w_(t)*.80, t_(t)), (-w_(t)*.80, t_(t)), (-w_(t), t_(t)*.35))); M = Matrix.Translation(b0) @ up.to_track_quat("Z", "Y").to_matrix().to_4x4(); bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=.0165, radius2=.0158, depth=.022, matrix=M); bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=.0112, radius2=.0085, depth=.007, matrix=M @ Matrix.Translation((0, 0, .0142))); d0 = (A_[9] - A_[7]).normalized(); bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=.0032, radius2=.0032, depth=.0275, matrix=Matrix.Translation(A_[8]) @ d0.cross(up).to_track_quat("Z", "Y").to_matrix().to_4x4()); add("EX_WIPER_ARM_" + nm, bm, "EX_WIPER", None, 30); print("WIPER", nm, "pivot", [round(q, 3) for q in b0], "middle", [round(q, 3) for q in c])
col["hides"] = json.dumps([n for n in SRC if n not in KEEP] + ["GLASS_wiper_blade", "GLASS_wiper_blade.001"]); col["wheels"] = json.dumps(WHEEL); col["rain_z"] = RZ - .016
import ego_ext_dress; ego_ext_dress.dress(num=a.get("num", "59"), rain_z=RZ - .016)
for o in list(D.objects):
    if o.name not in col.objects: D.objects.remove(o)
for c in list(D.collections):
    if c.name != "EGO_EXT": D.collections.remove(c)
vl = sc.view_layers[0]; vl["ego_tail"] = 1.0; vl["ego_brake"] = 0.0; vl["ego_rain"] = 1.0; vl["ego_head"] = 1.0
for _ in range(4): D.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True); print("SAVED", OUT, round(os.path.getsize(OUT)/1e6, 1), "MB", len(col.objects), "objects", sum(len(o.data.polygons) for o in col.objects if o.type == "MESH"), "faces")
