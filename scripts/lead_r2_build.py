"""Race conversion of the 991: opens out/lead.blend (road car, already in the car frame) and turns it into a race car. Saves lead_r2/car.blend (collection LEAD, same names and hierarchy).
Whole chain, on the box in ~/ring (scripts beside each other; brand artwork in lead_r2/art/marks.json, copy in data/marks.json):
  1. blender -b --factory-startup -P lead_r2_build.py -- side=.25            geometry, livery coordinates, position maps
  2. venv/bin/python lead_r2_livery.py ppm=8000 which=A,B,C,D                paint (8 px/mm on the rear); small=1 repaints only wing, plates, number board and glass
  3. blender -b --factory-startup -P lead_r2_finish.py -- which=A,B,C,D main=A    materials from lead_r2_dress.py, packed files out/lead_r2_<V>.blend, main also as out/lead_r2.blend"""
import bpy, bmesh, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q)
W = L.R + "/lead_r2"; OUT = a.get("out", W + "/car.blend"); DROP = .015; CAMBER = math.radians(3.5)
bpy.ops.wm.open_mainfile(filepath=L.R + "/out/lead.blend"); sc = bpy.context.scene; D = bpy.data; col = D.collections["LEAD"]; root, body = D.objects["LEAD_ROOT"], D.objects["LEAD_BODY"]
ob = lambda n: D.objects[n]
def mname(o): return o.material_slots[0].material.name if o.material_slots and o.material_slots[0].material else ""
def verts(o): v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get("co", v); return v.reshape(-1, 3)
def kill(*n):
    for q in n:
        if q in D.objects: D.objects.remove(D.objects[q])
# ---------- off with the road parts: plate, wing, badges, reflectors, strip above the third brake lamp
kill("Object_456", "LEAD_PLATE", "Object_410", "Object_412", "Object_386", "Object_388", "Object_398", "Object_352", "Object_364")
o = D.objects["Object_376"]; bm = bmesh.new(); bm.from_mesh(o.data); r_ = bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=(0, 0, .858), plane_no=(0, 0, 1), clear_outer=True); bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if len(e.link_faces) == 1 and all(abs(v.co.z - .858) < 1e-4 for v in e.verts)], sides=0); bm.to_mesh(o.data); bm.free()       # the feet of the road wing stay as side strakes of the tail spoiler, they close the gap to the wings
for n in ("Object_226", "Object_228", "Object_230", "Object_232", "Object_272"):                 # a race car has one seat
    if n in D.objects: bm = bmesh.new(); bm.from_mesh(ob(n).data); bmesh.ops.delete(bm, geom=[f_ for f_ in bm.faces if f_.calc_center_median().x > .04], context="FACES"); bm.to_mesh(ob(n).data); bm.free()
MAT = {}
def mat(n):
    if n not in MAT: MAT[n] = D.materials.get(n) or D.materials.new(n); MAT[n].use_nodes = True
    return MAT[n]
def add(name, bm, material, parent=body, smooth=True, sharp=32):
    me = D.meshes.new(name); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); o = D.objects.new(name, me); col.objects.link(o); o.parent = parent
    for m in (material if isinstance(material, (list, tuple)) else [material]): me.materials.append(mat(m))
    for p in me.polygons: p.use_smooth = smooth
    if smooth and sharp:
        try: me.set_sharp_from_angle(angle=math.radians(sharp))
        except Exception: pass
    return o
# ---------- a clean cut with a convex outline in the X-Z plane, all the way through in Y (Sutherland-Hodgman on the mesh itself, no booleans on open shells)
def rounded(pts, r, n=7):
    out = []; N = len(pts)
    for i, p in enumerate(pts):
        p, q, s = Vector(p), Vector(pts[i-1]), Vector(pts[(i+1) % N]); u, v = (q - p).normalized(), (s - p).normalized(); ri = r[i] if isinstance(r, (list, tuple)) else r
        if ri <= 0: out.append(tuple(p)); continue
        h = math.acos(max(-1, min(1, u.dot(v))))/2; t = min(ri/math.tan(h), .45*(q-p).length, .45*(s-p).length); ri = t*math.tan(h); c = p + (u+v).normalized()*(ri/math.sin(h)); a0 = p + u*t - c; a1 = p + v*t - c; w = math.atan2(a0.x*a1.y - a0.y*a1.x, a0.dot(a1))
        for k in range(n+1): g = w*k/n; out.append((c.x + a0.x*math.cos(g) - a0.y*math.sin(g), c.y + a0.x*math.sin(g) + a0.y*math.cos(g)))
    return out
def cut(o, poly, y1, flange=None, y0=-9, grow=.0):
    ar = sum(poly[i-1][0]*poly[i][1] - poly[i][0]*poly[i-1][1] for i in range(len(poly))); poly = poly if ar > 0 else poly[::-1]
    bm = bmesh.new(); bm.from_mesh(o.data); ins = [f for f in bm.faces if y0 < f.calc_center_median().y < y1]
    if not ins: bm.free(); return
    pl = []
    for i in range(len(poly)):
        p, q = Vector(poly[i-1]), Vector(poly[i]); d = q - p
        if d.length < 1e-6: continue
        pl.append((p, Vector((d.y, -d.x)).normalized()))
    for p, n in pl:
        g = set(ins); [g.update(f.edges) for f in ins]; [g.update(f.verts) for f in ins]
        r = bmesh.ops.bisect_plane(bm, geom=list(g), dist=1e-6, plane_co=(p.x, 0, p.y), plane_no=(n.x, 0, n.y)); fs = [f for f in r["geom"] if isinstance(f, bmesh.types.BMFace)]
        ins = [f for f in fs if (f.calc_center_median().x - p.x)*n.x + (f.calc_center_median().z - p.y)*n.y < 0]
    if ins: bmesh.ops.delete(bm, geom=ins, context="FACES")
    if flange:
        def on(v): return any(abs((v.co.x - p.x)*n.x + (v.co.z - p.y)*n.y) < 2e-5 for p, n in pl) and all((v.co.x - p.x)*n.x + (v.co.z - p.y)*n.y < 2e-5 for p, n in pl)
        ed = [e for e in bm.edges if len(e.link_faces) == 1 and y0 < e.verts[0].co.y < y1 + .3 and on(e.verts[0]) and on(e.verts[1])]
        cx, cz = np.mean([q[0] for q in poly]), np.mean([q[1] for q in poly])
        for inw, dep in flange:
            r = bmesh.ops.extrude_edge_only(bm, edges=ed); nv = [v for v in r["geom"] if isinstance(v, bmesh.types.BMVert)]; ed = [e for e in r["geom"] if isinstance(e, bmesh.types.BMEdge)]
            for v in nv: k = Vector((cx - v.co.x, 0, cz - v.co.z)); k = k.normalized()*inw if k.length > 1e-6 else k; v.co += k + Vector((0, dep, 0))
    bm.to_mesh(o.data); bm.free(); o.data.update()
def renormal(o, src):                                            # cut meshes take their shading back from the untouched original
    m = o.modifiers.new("n", "DATA_TRANSFER"); m.object = src; m.use_loop_data = True; m.data_types_loops = {"CUSTOM_NORMAL"}; m.loop_mapping = "POLYINTERP_NEAREST"; m.max_distance = .004; m.use_max_distance = True
    dg = bpy.context.evaluated_depsgraph_get(); me = D.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); o.modifiers.clear(); old = o.data; o.data = me; D.meshes.remove(old)
def drop_faces(o, test):
    bm = bmesh.new(); bm.from_mesh(o.data); g = [f for f in bm.faces if test(f.calc_center_median())]; bmesh.ops.delete(bm, geom=g, context="FACES"); bm.to_mesh(o.data); bm.free(); o.data.update(); return len(g)
def tree(objs):
    V, F, n = [], [], 0
    for o in objs: v = verts(o); V += v.tolist(); F += [[i + n for i in p.vertices] for p in o.data.polygons]; n += len(v)
    return BVHTree.FromPolygons(V, F)
bump, val, shell = ob("Object_396"), ob("Object_394"), ob("Object_372")
srcs = {}
for o in (bump, val, shell): c = o.copy(); c.data = o.data.copy(); c.parent = None; sc.collection.objects.link(c); srcs[o.name] = c
bpy.context.view_layer.update()
# the road car's side vents leave a dent and a slot where the opening ends now: that corner gets a fresh panel first, swept along the bumper's own profile
Tb = tree([srcs["Object_396"]]); yb_ = lambda x, z: Tb.ray_cast(Vector((float(x), -5, float(z))), Vector((0, 1, 0)))[0].y
XL, XR, ZB, ZT = .500, .672, .366, .530
for s in (-1, 1):
    cut(bump, [(s*XL, ZB), (s*XR, ZB), (s*XR, ZT), (s*XL, ZT)], -1.62); gx, gz = np.linspace(XL, XR, 30), np.linspace(ZB, ZT, 34); bm = bmesh.new(); pl = np.array([yb_(XL - 2e-4, z) for z in gz]); yt, yu = np.array([yb_(x, ZT + 2e-4) for x in gx]), np.array([yb_(x, ZB - 2e-4) for x in gx]); w_ = (ZT - gz)/(ZT - ZB)
    V_ = [[bm.verts.new((s*x, pl[j] + (yt[i] - yt[0])*(1 - w_[j]) + (yu[i] - yu[0])*w_[j], z)) for j, z in enumerate(gz)] for i, x in enumerate(gx)]
    for i in range(len(gx) - 1): [bm.faces.new((V_[i][j], V_[i+1][j], V_[i+1][j+1], V_[i][j+1])[::s]) for j in range(len(gz) - 1)]
    me = D.meshes.new("p"); bm.normal_update(); bm.to_mesh(me); bm.free(); po_ = D.objects.new("R2_CORNER_" + ("L" if s < 0 else "R"), me); col.objects.link(po_); po_.parent = body; me.materials.append(mat("R2_PAINT")); me.shade_smooth()
corners = [ob("R2_CORNER_L"), ob("R2_CORNER_R")]
R_ = rounded([(.528, .06), (.8985, .06), (.890, .560), (.720, .553), (.586, .512)], [0, 0, .045, .10, .070]); L_ = [(-x, z) for x, z in R_][::-1]
for o in [bump] + corners:
    for P_ in (R_, L_): cut(o, P_, -1.62, flange=[(.0025, .0025), (.0015, .006), (0, .11)])
EX = rounded([(-.478, .20), (.478, .20), (.436, .408), (-.436, .408)], [0, 0, .040, .040]); [cut(o, EX, -1.9, flange=[(.002, .002), (0, .02)]) for o in [bump] + corners]
for o in [bump] + corners:                                       # straight lower edge between the opening and the silencer
    for s in (-1, 1): cut(o, [(s*.40, .20), (s*.72, .20), (s*.72, .3535), (s*.40, .3535)], -1.80, flange=[(0, .010)])
for n in ("Object_390", "Object_392", "Object_384"):
    for P_ in (R_, L_): cut(ob(n), P_, -1.60)
    cut(ob(n), [(-.64, .0), (.64, .0), (.64, .335), (-.64, .335)], -1.58); cut(ob(n), EX, -1.9); print("liner bits", n, drop_faces(ob(n), lambda c: (.45 if n == "Object_392" else 0) <= abs(c.x) < .935 and c.z < .62 and -2.4 < c.y < -1.57))
kill("Object_390")
cut(val, [(-.606, .05), (.606, .05), (.606, .60), (-.606, .60)], -1.62)                                # the lower lip stays as a slim blade under the openings
for s in (-1, 1): cut(val, [(s*.60, .05), (s*.8985, .05), (s*.8985, .60), (s*.60, .60)], -1.62)
bm = bmesh.new(); kx, ky, kz = [.560, .600, .640, .680, .720, .760, .800, .840, .870, .890, .9000], [-2.186, -2.172, -2.155, -2.130, -2.086, -2.016, -1.921, -1.818, -1.735, -1.680, -1.654], [.2500, .2500, .2500, .2500, .2495, .2490, .2490, .2515, .2580, .2670, .2740]      # and a slim carbon blade closes the opening below, from the diffuser to the arch
sg = np.r_[0, np.cumsum(np.hypot(np.diff(kx), np.diff(ky)))]; tt = np.linspace(0, sg[-1], 90); w9 = np.hanning(17)[1:-1]; w9 /= w9.sum(); sm = lambda q: np.convolve(np.r_[2*q[0] - q[7:0:-1], q, 2*q[-1] - q[-2:-9:-1]], w9, "valid"); px, py_, pz = (sm(np.interp(tt, sg, k)) for k in (kx, ky, kz))
pf = rounded([(-.048, -.0050), (0, -.0085), (0, .0085), (-.048, .0050)], [.004, .007, .007, .004], 5)
for s in (-1, 1):
    rg = []
    for i in range(len(tt)):
        a0, a1 = max(i-1, 0), min(i+1, len(tt)-1); t_ = Vector((px[a1] - px[a0], py_[a1] - py_[a0], 0)).normalized(); n_ = Vector((t_.y, -t_.x, 0)); rg.append([bm.verts.new((s*(px[i] + n_.x*u), py_[i] + n_.y*u, pz[i] + v)) for u, v in pf])
    m_ = len(pf)
    for i in range(len(rg) - 1): [bm.faces.new((rg[i][k], rg[i][(k+1) % m_], rg[i+1][(k+1) % m_], rg[i+1][k])) for k in range(m_)]
    bm.faces.new(rg[0]); bm.faces.new(rg[-1][::-1])
add("R2_BLADE", bm, "R2_CARBON", sharp=60)
# the muffler box goes, the two tips stay: 62 mm higher, above the diffuser
kill("Object_378")
for n in ("Object_384",):                                        # the dark bores of the tips live in the mechanics mesh
    drop_faces(ob(n), lambda c: abs(c.x) < .16 and .19 < c.z < .40 and c.y < -1.95)
bm = bmesh.new(); tp = [(-2.085, .0445), (-2.250, .0445), (-2.2625, .0450), (-2.2670, .0444), (-2.2690, .0430), (-2.2675, .0416), (-2.2630, .0410), (-2.250, .0408), (-2.070, .0405), (-2.068, .0002)]; NS = 72
for s in (-1, 1):
    rg = [[bm.verts.new((s*.0595 + r*math.cos(t), y, .344 + r*math.sin(t))) for t in np.linspace(0, 2*math.pi, NS, endpoint=False)] for y, r in tp]
    for i in range(len(rg) - 1):
        for k in range(NS): bm.faces.new((rg[i][k], rg[i][(k+1) % NS], rg[i+1][(k+1) % NS], rg[i+1][k])).material_index = int(i >= 6)
    for x_, r1, r2 in ((-2.118, .0470, .0470), (-2.180, .0452, .0452)): bmesh.ops.create_cone(bm, cap_ends=False, segments=NS, radius1=r1, radius2=r2, depth=.006, matrix=Matrix.Translation((s*.0595, x_, .344)) @ Matrix.Rotation(math.pi/2, 4, "X"))       # weld beads
add("R2_TIPS", bm, ["R2_TITAN", "R2_SOOT"])
for n in ("Object_384", "Object_370", "Object_392"): print("loose bits", n, drop_faces(ob(n), lambda c: c.z > 1.0 and c.y < -1.85))
for o in (bump, val): renormal(o, srcs[o.name])
# ---------- helpers for new parts
def prism(bm, outline, x0, x1, bevel=0, seg=2, m=0):             # outline in (y, z), extruded along x
    v0 = [bm.verts.new((x0, y, z)) for y, z in outline]; v1 = [bm.verts.new((x1, y, z)) for y, z in outline]; n = len(outline); f = [bm.faces.new(v0), bm.faces.new(v1[::-1])] + [bm.faces.new((v0[i], v0[(i+1) % n], v1[(i+1) % n], v1[i])) for i in range(n)]
    for q in f: q.material_index = m
    bmesh.ops.recalc_face_normals(bm, faces=f)
    if bevel: bmesh.ops.bevel(bm, geom=list({e for q in f[:2] for e in q.edges}), offset=bevel, segments=seg, profile=.5, affect="EDGES", clamp_overlap=True)
    return f
def box(bm, lo, hi, bevel=0, seg=2, m=0, M=None):
    r = bmesh.ops.create_cube(bm, size=1.0); c = [(l + h)/2 for l, h in zip(lo, hi)]; s = [h - l for l, h in zip(lo, hi)]; T = Matrix.Translation(c) @ Matrix.Diagonal((*s, 1)); bmesh.ops.transform(bm, matrix=(M @ T) if M else T, verts=r["verts"]); fs = list({f for v in r["verts"] for f in v.link_faces})
    for f in fs: f.material_index = m
    if bevel:
        b = bmesh.ops.bevel(bm, geom=list({e for f in fs for e in f.edges}), offset=bevel, segments=seg, profile=.5, affect="EDGES", clamp_overlap=True)
        for f in b["faces"]: f.material_index = m
def tube(name, pts, r, material, parent=body, cyclic=False, res=5):
    c = D.curves.new(name, "CURVE"); c.dimensions = "3D"; c.bevel_depth = r; c.bevel_resolution = res; c.use_fill_caps = True
    for P in pts:
        s = c.splines.new("POLY"); s.points.add(len(P) - 1); s.use_cyclic_u = cyclic
        for q, p in zip(s.points, P): q.co = (*p, 1)
        s.use_smooth = True
    c.materials.append(mat(material)); o = D.objects.new(name, c); col.objects.link(o); o.parent = parent; return o
def bend(P, r=.10, n=8):                                         # polyline with rounded corners, like a mandrel-bent tube
    P = [Vector(p) for p in P]; out = [P[0]]
    for i in range(1, len(P) - 1):
        p, u, v = P[i], (P[i-1] - P[i]), (P[i+1] - P[i]); t = min(r, .45*u.length, .45*v.length); a_, b_ = p + u.normalized()*t, p + v.normalized()*t; out += [(1-k)**2*a_ + 2*k*(1-k)*p + k*k*b_ for k in [j/n for j in range(n+1)]]
    return out + [P[-1]]
dg = bpy.context.evaluated_depsgraph_get()
T_ = tree([shell, bump, srcs["Object_396"], ob("Object_370"), ob("Object_400")])
def hit(p, d): h = T_.ray_cast(Vector(p), Vector(d).normalized()); return h[0], h[1]
# ---------- diffuser: ramp, seven channels, end plates in the accent colour, carbon lip
ry = np.array([-1.60, -1.72, -1.86, -2.02, -2.17, -2.300, -2.318]); rz = np.array([.092, .100, .126, .172, .226, .280, .2875]); XW = .604
bm = bmesh.new(); xs = np.linspace(-XW, XW, 41); lo_ = [[bm.verts.new((x, y, z)) for y, z in zip(ry, rz)] for x in xs]; up_ = [[bm.verts.new((x, y, z + .005)) for y, z in zip(ry, rz)] for x in xs]
for i in range(len(xs) - 1):
    for j in range(len(ry) - 1): bm.faces.new((lo_[i][j], lo_[i+1][j], lo_[i+1][j+1], lo_[i][j+1])); bm.faces.new((up_[i][j], up_[i][j+1], up_[i+1][j+1], up_[i+1][j]))
    bm.faces.new((lo_[i][-1], lo_[i+1][-1], up_[i+1][-1], up_[i][-1]))
for x in (-.485, -.335, -.185, .185, .335, .485, -.045, .045):                                                   # fins: curved leading edge, straight cut at the back
    o_ = [(-1.76, .108), (-1.90, .139), (-2.02, .173), (-2.17, .227), (-2.300, .281), (-2.330, .262), (-2.338, .138), (-2.300, .124), (-1.95, .100), (-1.80, .096)]; prism(bm, o_, x - .0032, x + .0032, .0012, 2)
add("R2_DIFFUSER", bm, "R2_CARBON")
bm = bmesh.new()
for s in (-1, 1): prism(bm, rounded([(-1.70, .085), (-2.10, .095), (-2.342, .125), (-2.352, .300), (-2.20, .318), (-1.95, .235), (-1.70, .150)][::-1], [.02, .03, .03, .012, .03, .05, .02], 4), s*.606 - .005, s*.606 + .005, .002, 2)
add("R2_DIFF_ENDS", bm, "R2_CARBON")
bm = bmesh.new()                                                 # the lip between ramp and bumper: a folded carbon sheet with a round nose
lp = [(-2.10, .352), (-2.200, .350), (-2.236, .340), (-2.262, .322), (-2.300, .305), (-2.330, .299), (-2.337, .2935), (-2.332, .288), (-2.300, .286), (-2.10, .29)]
prism(bm, [(-2.05, .296), (-2.300, .302), (-2.332, .300), (-2.338, .2935), (-2.332, .287), (-2.300, .286), (-2.05, .290)], -.604, .604)
add("R2_LIP", bm, "R2_ACCENT")
bm = bmesh.new()                                                 # what one sees behind the cut-outs: a dark duct wall beside the tyre, closed towards the engine
for s in (-1, 1):
    prism(bm, [(-2.06, .30), (-2.06, .545), (-1.62, .56), (-1.62, .10), (-1.80, .10)], s*.527 - .004, s*.527 + .004)
    q_ = [bm.verts.new(p) for p in ((s*.55, -1.97, .553), (s*.79, -1.90, .560), (s*.895, -1.60, .565), (s*.55, -1.60, .565))]; bm.faces.new(q_)
box(bm, (-.525, -1.99, .28), (.525, -1.985, .56)); box(bm, (-.525, -2.16, .425), (.525, -1.985, .430))
add("R2_DUCTS", bm, "R2_BLACK")
# the silencer lies open across the tail, as on the GT3 R: a titanium drum with two straps, the tips grow out of it
bm = bmesh.new(); pr = [(-.448, .0), (-.448, .030), (-.438, .046), (-.422, .053), (.422, .053), (.438, .046), (.448, .030), (.448, .0)]; rg = [[bm.verts.new((x, -2.105 + r*1.08*math.cos(t), .348 + r*math.sin(t))) for t in np.linspace(0, 2*math.pi, 56, endpoint=False)] for x, r in pr[1:-1]]
for i in range(len(rg) - 1): [bm.faces.new((rg[i][k], rg[i][(k+1) % 56], rg[i+1][(k+1) % 56], rg[i+1][k])) for k in range(56)]
bm.faces.new(rg[0]); bm.faces.new(rg[-1][::-1])
for sx in (-.300, .300, -.150, .150): r_ = bmesh.ops.create_cone(bm, cap_ends=True, segments=56, radius1=.0556, radius2=.0556, depth=.016 if abs(sx) > .2 else .004, matrix=Matrix.Translation((sx, -2.105, .348)) @ Matrix.Rotation(math.pi/2, 4, "Y") @ Matrix.Diagonal((1, 1.08, 1, 1)))
add("R2_SILENCER", bm, "R2_TITAN")
# ---------- rear wing: cambered section, 1.84 m wide, 300 mm chord, Gurney, end plates with a rolled rear edge, swan-neck struts that pick the plane up from above
def section(c=.300, t=.034, camber=.034, n=26):
    x = .5*(1 - np.cos(np.linspace(0, np.pi, n))); yt = 5*t/c*(.2969*np.sqrt(x) - .1260*x - .3516*x**2 + .2843*x**3 - .1036*x**4); yc = 4*camber/c*x*(1 - x); up = np.c_[x, yc*-1 + yt]; dn = np.c_[x, yc*-1 - yt]; return np.r_[up[::-1], dn[1:]]*c, (x*c, (-yc + yt)*c)
sec, _ = section(); al = math.radians(9.5); YL, ZL, HW = -2.105, 1.168, .885                                                    # leading edge
def place(q): return (YL - (q[0]*math.cos(al) + q[1]*math.sin(al)), ZL + q[0]*math.sin(al) - 0 + q[1]*math.cos(al))
S_ = [place(q) for q in sec]; te = place((.300, 0)); print("WING trailing edge", [round(v, 3) for v in te], "top", round(max(z for _, z in S_), 3))
bm = bmesh.new(); xs = np.linspace(-HW, HW, 61); rg = [[bm.verts.new((x, y, z)) for y, z in S_] for x in xs]; n = len(S_)
for i in range(len(xs) - 1):
    for j in range(n - 1): bm.faces.new((rg[i][j], rg[i][j+1], rg[i+1][j+1], rg[i+1][j]))
    bm.faces.new((rg[i][n-1], rg[i][0], rg[i+1][0], rg[i+1][n-1]))
uw = bm.loops.layers.uv.new("UVMap"); bm.verts.index_update(); ix = {v: (i, j) for i, r in enumerate(rg) for j, v in enumerate(r)}; nu_ = len(sec)//2 + 1
for f_ in bm.faces:
    js = [ix[l.vert][1] for l in f_.loops]; low = sum(js)/len(js) >= nu_ - 1
    for l in f_.loops: i, j = ix[l.vert]; ch = (sec[j][0])/.300; l[uw].uv = ((xs[i] + HW)/(2*HW), (ch*.5 if low else .5 + ch*.5))
add("R2_WING", bm, "R2_WING", sharp=40)
bm = bmesh.new(); ca, sa = math.cos(al), math.sin(al); g0 = te
gp = [(0.004, -.004), (0.004, .026), (.001, .026), (.0008, .0015), (-.020, .0015), (-.020, -.0002)]                                       # L-shaped Gurney: 26 mm high, foot on the upper side
prism(bm, [(g0[0] - (p*ca - q*sa), g0[1] + p*sa + q*ca) for p, q in gp], -HW, HW, .0006, 1); add("R2_GURNEY", bm, "R2_ACCENT")
bm = bmesh.new(); ep = rounded([(-2.075, 1.058), (-2.445, 1.040), (-2.462, 1.262), (-2.395, 1.292), (-2.135, 1.250), (-2.075, 1.180)][::-1], [.05, .05, .03, .03, .03, .04], 5)
for s in (-1, 1):
    prism(bm, ep, s*(HW + .001) - (.007 if s < 0 else 0), s*(HW + .001) + (.007 if s > 0 else 0), .0022, 2)
    box(bm, (min(s*(HW - .002), s*(HW + .018)), -2.4625, 1.066), (max(s*(HW - .002), s*(HW + .018)), -2.4545, 1.258), .0018, 2, 0, None)            # rolled rear edge: what the car behind sees of the end plate
uw = bm.loops.layers.uv.new("UVMap"); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.normal_update()
for f_ in bm.faces:
    for l in f_.loops: c_ = l.vert.co; q_ = (c_.y + 2.47)/.42; l[uw].uv = ((1 - q_) if f_.calc_center_median().x < 0 else q_, (c_.z - 1.03)/.28) if f_.normal.x*f_.calc_center_median().x > 0 else (.03, .93)          # lettering on the outer faces only
add("R2_ENDPLATE", bm, "R2_ENDPLATE")
# swan necks: 24 mm milled aluminium plates, foot bolted to the deck, hooked over the leading edge, shoe bolted onto the upper side of the wing
bm = bmesh.new(); us_ = np.array(S_[:26]); us_ = us_[np.argsort(us_[:, 0])]; ztop = lambda y: float(np.interp(y, us_[:, 0], us_[:, 1]))
for s in (-1, 1):
    X = s*.385; zf = lambda y: (hit((X, y, 1.6), (0, 0, -1))[0] or Vector((0, 0, .88))).z; zb, zb2 = zf(-1.890), zf(-2.000)
    out = [(-2.002, zb2 - .004), (-1.886, zb - .004), (-1.908, 1.02), (-1.950, 1.155), (-2.012, 1.250), (-2.098, 1.302), (-2.190, 1.307), (-2.264, 1.277), (-2.298, 1.232), (-2.300, ztop(-2.300) - .004), (-2.176, ztop(-2.176) - .004), (-2.170, 1.208), (-2.150, 1.236), (-2.108, 1.245), (-2.064, 1.215), (-2.030, 1.144), (-2.014, 1.03)]
    prism(bm, rounded(out, [0, 0, .06, .08, .07, .06, .06, .04, .02, 0, 0, .012, .02, .03, .045, .06, .04], 5), X - .012, X + .012, .003, 3)
    ys = np.linspace(-2.316, -2.160, 9); prism(bm, [(y, ztop(y) - .003) for y in ys] + [(y, ztop(y) + .009) for y in ys[::-1]], X - .036, X + .036, .002, 2)
    zt = max(zb, zb2) + .008; box(bm, (X - .042, -2.024, min(zb, zb2) - .012), (X + .042, -1.866, zt), .003, 2)
    for dx in (-.028, .028):
        for y in (-2.006, -1.884): bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=.0085, radius2=.0078, depth=.008, matrix=Matrix.Translation((X + dx, y, zt + .003)))
    print("STRUT foot", s, round(zb, 3), round(zb2, 3), "shoe", round(ztop(-2.176), 4), round(ztop(-2.300), 4))
add("R2_STRUTS", bm, "R2_STRUT")
# ---------- rain light (red LED bar), race panel, tow strap
h, nn = hit((0, -5, .462), (0, 1, 0)); y0 = h.y; print("tail recess y at .462", round(y0, 4), "normal", [round(v, 2) for v in nn]); h3, n3 = hit((0, -5, .555), (0, 1, 0)); print("panel y at .555", round(h3.y, 4), [round(v, 2) for v in n3])
bm = bmesh.new(); box(bm, (-.140, y0 - .020, .424), (.140, y0 + .02, .470), .005, 3); add("R2_RAIN_BODY", bm, "R2_BLACK")
bm = bmesh.new(); box(bm, (-.132, y0 - .0225, .431), (.132, y0 - .015, .463), .002, 2); add("R2_RAIN", bm, "LAMP_RAIN")
bm = bmesh.new(); w, hh = .205, .073; q = [bm.verts.new(p) for p in ((-w, 0, -hh), (w, 0, -hh), (w, 0, hh), (-w, 0, hh))]; f = bm.faces.new(q); uv = bm.loops.layers.uv.new("UVMap"); [setattr(l_[uv], "uv", c) for l_, c in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1)))]
po = add("R2_PANEL", bm, "R2_PANEL"); yb = min(hit((x_, -5, z_), (0, 1, 0))[0].y for x_ in (-.2, -.1, 0, .1, .2) for z_ in (.49, .52, .55, .58, .61, .635)); print("board stands at", round(yb, 4)); po.location = (0, yb - .0165, .560)
bm = bmesh.new(); box(bm, (-.2125, yb - .0155, .4795), (.2125, yb + .035, .6405), .006, 3); add("R2_BOARD", bm, "R2_BLACK")
def ribbon(name, P, w, t, material, ax=(1, 0, 0)):               # webbing: a flat band swept along a path
    bm = bmesh.new(); P = [Vector(p) for p in P]; ax = Vector(ax); R0 = []
    for i, p in enumerate(P): d = (P[min(i+1, len(P)-1)] - P[max(i-1, 0)]).normalized(); nn = d.cross(ax).normalized(); R0.append([bm.verts.new(p + ax*sx*w/2 + nn*sz*t/2) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for i in range(len(P) - 1): [bm.faces.new((R0[i][k], R0[i][(k+1) % 4], R0[i+1][(k+1) % 4], R0[i+1][k])) for k in range(4)]
    bm.faces.new(R0[0]); bm.faces.new(R0[-1][::-1]); return add(name, bm, material, sharp=50)
c_ = Vector((-.455, -2.325, .300)); ribbon("R2_TOW", bend([c_ + Vector(p) for p in ((0, .10, .036), (0, .0, .030), (0, -.060, .0), (0, -.066, -.090), (0, -.040, -.118), (0, -.018, -.085), (0, -.010, -.012), (0, .10, .020))], .035, 6), .050, .0032, "R2_TOW")
# ---------- quick-release pins: engine lid, bumper corners, bonnet; aerial on the roof
bm = bmesh.new(); npin = 0
for p, d in [((s*.50, -1.70, 1.8), (0, 0, -1)) for s in (-1, 1)] + [((s*.42, 1.86, 1.6), (0, 0, -1)) for s in (-1, 1)] + [((s*.56, 1.10, 1.6), (0, 0, -1)) for s in (-1, 1)] + [((s*.700, -5, .672), (0, 1, 0)) for s in (-1, 1)] + [((s*2, -1.62, .625), (-s, 0, 0)) for s in (-1, 1)]:
    h, nn = hit(p, d)
    if not h: continue
    if nn.dot(Vector(d)) > 0: nn = -nn
    M = Matrix.Translation(h) @ nn.to_track_quat("Z", "Y").to_matrix().to_4x4(); bmesh.ops.create_cone(bm, cap_ends=True, segments=28, radius1=.0165, radius2=.0150, depth=.005, matrix=M @ Matrix.Translation((0, 0, .001))); bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=.0065, radius2=.0060, depth=.012, matrix=M @ Matrix.Translation((0, 0, .004))); npin += 1
add("R2_PINS", bm, "R2_ALU"); print("PINS", npin)
h, nn = hit((.0, -.62, 2.0), (0, 0, -1)); rz_ = h.z; print("ROOF z at -.62", round(rz_, 3)); bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=.021, radius2=.012, depth=.018, matrix=Matrix.Translation((0, -.62, rz_ + .008))); bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=.0032, radius2=.0022, depth=.170, matrix=Matrix.Translation((0, -.647, rz_ + .096)) @ Matrix.Rotation(math.radians(18), 4, "X")); add("R2_AERIAL", bm, "R2_BLACK")
# ---------- roll cage, seat shell, driver, window net: seen through a clear rear window
cg = [bend([(-.468, -.62, 1.160), (-.50, .20, 1.150), (-.60, .66, .84), (-.60, .74, .55)], .10), bend([(.468, -.62, 1.160), (.50, .20, 1.150), (.60, .66, .84), (.60, .74, .55)], .10), [(-.60, -.60, .82), (-.62, .60, .60)], [(.60, -.60, .82), (.62, .60, .60)]]
tube("R2_CAGE", cg, .0215, "R2_CAGE")
bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=1.0, matrix=Matrix.Translation((-.352, -.135, 1.045)) @ Matrix.Diagonal((.128, .168, .138, 1))); add("R2_HELMET", bm, "R2_HELMET")
bm = bmesh.new()
for k in range(9): z = .885 + k*.030; box(bm, (-.640 + (z - .885)*.33 - .001, -.34, z - .008), (-.640 + (z - .885)*.33 + .001, .22, z + .008))
for k in range(12): y = -.33 + k*.05; prism(bm, [(y - .008, .88), (y + .008, .88), (y + .008, 1.13), (y - .008, 1.13)], -.600, -.598)
add("R2_NET", bm, "R2_NET")
# ---------- wheels: 18 inch race size, wet tyres, coloured centre nuts, camber
SPLIT = ("EXT_Rim", "EXT_Disc")
def tread(u, v, R, half):                                        # depth of the wet pattern at angle u (rad) and lateral position v (m)
    s = u*R; d = np.zeros_like(u); g = lambda c, w: np.clip((w/2 - np.abs(v - c))/.0016, 0, 1)
    for c, w in ((-half*.62, .013), (-half*.21, .016), (half*.21, .016), (half*.62, .013)): d = np.maximum(d, g(c, w))
    P = 2*np.pi*R/54; q = np.abs(v)*.62; ph = ((s + q) % P)/P; lat = np.clip((.105 - np.abs(ph - .5))/.03, 0, 1)*(np.abs(v) > half*.10); d = np.maximum(d, lat*.95); ph2 = ((s + q + P*.5) % P)/P; sip = np.clip((.030 - np.abs(ph2 - .5))/.012, 0, 1)*((np.abs(v) > half*.28) & (np.abs(v) < half*.56)); return np.maximum(d, sip*.6)
def tyre(name, R, ri, hw, parent, cx=0.0, nu=560):
    half = hw - .016; tv = np.linspace(-half, half, 105); crown = lambda v: R - .0045*(v/half)**2; prof = [(-hw*.80, ri), (-hw*.90, ri + .010), (-hw*.985, ri + .028), (-hw*1.02, ri + .055), (-hw*1.012, R - .046), (-hw*.985, R - .026), (-half - .006, R - .0125)]; pv = np.array([p[0] for p in prof] + tv.tolist() + [-p[0] for p in prof[::-1]]); pr = np.array([p[1] for p in prof] + crown(tv).tolist() + [p[1] for p in prof[::-1]]); nt = len(prof); m = len(pv); U = np.linspace(0, 2*np.pi, nu, endpoint=False); UU, VV = np.meshgrid(U, pv, indexing="ij"); RR = np.tile(pr, (nu, 1)); dep = np.zeros_like(RR); dep[:, nt:nt+len(tv)] = tread(UU[:, nt:nt+len(tv)], VV[:, nt:nt+len(tv)], R, half); RR = RR - .0075*dep
    co = np.stack([VV + cx, RR*np.cos(UU), RR*np.sin(UU)], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(nu), np.arange(m - 1), indexing="ij"); A = (i*m + j).ravel(); B = (((i+1) % nu)*m + j).ravel(); F = np.stack([A, A + 1, B + 1, B], 1); me = D.meshes.new(name); me.from_pydata(co.tolist(), [], F.tolist()); uv = me.uv_layers.new(name="UVMap"); lu = np.zeros((len(F)*4, 2), np.float32); iu, jv = i.ravel(), j.ravel()
    for k, (di, dj) in enumerate(((0, 0), (0, 1), (1, 1), (1, 0))): lu[k::4, 0] = (iu + di)/nu; lu[k::4, 1] = (jv + dj)/(m - 1)
    uv.data.foreach_set("uv", lu.ravel()); at = me.attributes.new("groove", "FLOAT", "POINT"); at.data.foreach_set("value", dep.astype(np.float32).ravel()); me.materials.append(mat("R2_TYRE")); me.shade_smooth(); me.validate(); o = D.objects.new(name, me); col.objects.link(o); o.parent = parent; return o
for k in ("FL", "FR", "RL", "RR"):
    e = D.objects["LEAD_WHEEL_" + k]; s = -1 if k[1] == "L" else 1; rear = k[0] == "R"; ch = [o for o in col.objects if o.parent == e]; R = e.location.z; ri = .2425 if rear else .2320; hw = .1650 if rear else .1420; rr = max(np.hypot(*verts(o)[:, 1:].T).max() for o in ch if mname(o).startswith("EXT_Rim")); kx = (ri + .003)/rr
    tx = [verts(o)[:, 0] for o in ch if mname(o).startswith("EXT_Tyre")]; cx = float(np.mean([(t.min() + t.max())/2 for t in tx])); xo = max(abs(verts(o)[:, 0]).max() for o in ch if mname(o).startswith("EXT_Rim"))
    old_ = [o for o in ch if mname(o).startswith("EXT_Tyre")]; ch = [o for o in ch if o not in old_]
    for o in old_: D.objects.remove(o)
    for o in ch: o.data.transform(Matrix.Diagonal((1, kx, kx, 1)))
    tyre("R2_TYRE_" + k, R, ri, hw, e, cx); hub = tree([o for o in ch if mname(o).startswith("EXT_Rim")]).ray_cast(Vector((s*.6, .012, .012)), Vector((-s, 0, 0)))[0]; hx = hub.x if hub else s*.05
    bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=.040, radius2=.037, depth=.046, matrix=Matrix.Translation((hx + s*.018, 0, 0)) @ Matrix.Rotation(math.pi/2*s, 4, "Y")); bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=.052, radius2=.050, depth=.012, matrix=Matrix.Translation((hx + s*.002, 0, 0)) @ Matrix.Rotation(math.pi/2*s, 4, "Y")); add("R2_NUT_" + k, bm, "R2_NUT_L" if s < 0 else "R2_NUT_R", e)
    if rear: e.rotation_euler[1] = -s*CAMBER
    else: e.rotation_euler[1] = -s*math.radians(2.6)
    print("WHEEL", k, "R", round(R, 4), "rim scale", round(kx, 3), "centre x", round(cx, 3), "hub x", round(hx, 3), "outer", round(e.location.x + cx + s*hw, 3))
    for o in [o for o in col.objects if o.parent == body and mname(o).startswith(("Brake_Caliper", "EXT_caliper"))]:
        v = verts(o); c = v.mean(0)
        if (c[0] > 0) == (s > 0) and (c[1] > 0) == (not rear): o.data.transform(Matrix.Translation(e.location) @ Matrix.Diagonal((1, kx, kx, 1)) @ Matrix.Translation(-e.location))
# ---------- 15 mm lower: everything on the body except the calipers
for o in [o for o in col.objects if o.parent == body and not mname(o).startswith(("Brake_Caliper", "EXT_caliper"))]:
    if o.name == "R2_PANEL": o.location.z -= DROP
    else: o.data.transform(Matrix.Translation((0, 0, -DROP)))
for c in srcs.values(): D.objects.remove(c)
# ---------- livery coordinates: four flat views packed into one atlas (rear at full scale, sides and top smaller), plus the depth of the painted skin in every view, so that a stripe can run through all of them in one plane
import json
RX, SK = (2.0, 1.15), float(a.get("side", .4444)); TILES = {"rear": (0, 0, 2.0, 1.15), "left": (0, 1.15, 4.5*SK, 1.15*SK), "right": (0, 1.15 + 1.15*SK, 4.5*SK, 1.15*SK), "top": (0, 1.15 + 2.3*SK, 4.5*SK, 2.0*SK)}; AW, AH = max(2.0, 4.5*SK), 1.15 + 4.3*SK; Z0, Y0, Y1 = .10, -2.35, 2.15
PAINT = [ob(n) for n in ("Object_372", "Object_396", "Object_400", "Object_434", "Object_450", "R2_CORNER_L", "R2_CORNER_R")]; bpy.context.view_layer.update()
for o in PAINT:
    me = o.data; n = len(me.polygons); L_ = len(me.loops); co = verts(o); li = np.empty(L_, np.int32); me.loops.foreach_get("vertex_index", li); pn = np.empty(n*3, np.float32); me.polygons.foreach_get("normal", pn); pn = pn.reshape(-1, 3); pc = np.empty(n*3, np.float32); me.polygons.foreach_get("center", pc); pc = pc.reshape(-1, 3); ls = np.empty(n, np.int32); me.polygons.foreach_get("loop_start", ls); lt = np.empty(n, np.int32); me.polygons.foreach_get("loop_total", lt); pi = np.repeat(np.arange(n), lt)
    sr = np.where((pc[:, 1] < -1.25), -pn[:, 1]*1.25, -1); ss = np.abs(pn[:, 0]); st = pn[:, 2]*1.02; k = np.where(((sr > ss) & (sr > st)) | ((pc[:, 1] < -1.60) & (pc[:, 2] < .556) & (np.abs(pc[:, 0]) < .8995)), 0, np.where(ss*1.7 > st, np.where(pc[:, 0] < 0, 1, 2), 3))[pi]; c = co[li]; x, y, z = c[:, 0], c[:, 1], c[:, 2]; uv = np.zeros((L_, 2), np.float32)
    for i, t in enumerate(("rear", "left", "right", "top")):
        ox, oy, tw, th = TILES[t]; m = k == i; h, v = {"rear": ((x + 1)/2, (z - Z0)/1.15), "left": ((Y1 - y)/4.5, (z - Z0)/1.15), "right": ((y - Y0)/4.5, (z - Z0)/1.15), "top": ((y - Y0)/4.5, (1 - x)/2)}[t]; uv[m, 0] = ((ox + h*tw)/AW)[m]; uv[m, 1] = 1 - ((oy + (1 - v)*th)/AH)[m]
    ul = me.uv_layers.get("LIV") or me.uv_layers.new(name="LIV"); ul.data.foreach_set("uv", uv.ravel()); me.uv_layers.active = ul
    for i_, s_ in enumerate(o.material_slots): s_.material = mat("R2_PAINT")
json.dump(dict(tiles=TILES, AW=AW, AH=AH, Z0=Z0, Y0=Y0, Y1=Y1), open(W + "/atlas.json", "w")); print("ATLAS", AW, round(AH, 3))
bpy.ops.wm.save_as_mainfile(filepath=OUT); print("SAVED", OUT, "faces", sum(len(o.data.polygons) for o in col.objects if o.type == "MESH"))
# exact place of the painted skin in the four views, one sample per pixel: the stripes are cut from these
vl = sc.view_layers[0]; vl.use_pass_position = vl.use_pass_z = True; r = sc.render; r.engine = "CYCLES"; c_ = sc.cycles; c_.device = "CPU"; c_.samples = 1; c_.use_adaptive_sampling = c_.use_denoising = False; c_.pixel_filter_type = "BOX"; c_.filter_width = .01; c_.max_bounces = 0; r.use_motion_blur = False
im = r.image_settings; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"; im.exr_codec = "ZIP"; flat_ = D.materials.new("flat")
for o in list(D.objects): o.hide_render = o not in PAINT
cd = D.cameras.new("O"); cam = D.objects.new("O", cd); sc.collection.objects.link(cam); sc.camera = cam; cd.type = "ORTHO"; cd.sensor_fit = "HORIZONTAL"; cd.clip_end = 40; zc = Z0 + .575; yc_ = (Y0 + Y1)/2
for t, loc, ax, w, h, pm in (("rear", (0, -12, zc), ((1, 0, 0), (0, 0, 1)), 2.0, 1.15, 2000), ("left", (-12, yc_, zc), ((0, -1, 0), (0, 0, 1)), 4.5, 1.15, 1000), ("right", (12, yc_, zc), ((0, 1, 0), (0, 0, 1)), 4.5, 1.15, 1000), ("top", (0, yc_, 12), ((0, 1, 0), (-1, 0, 0)), 4.5, 2.0, 1000)):
    a_, b_ = Vector(ax[0]), Vector(ax[1]); cam.matrix_world = Matrix.Translation(loc) @ Matrix((a_, b_, a_.cross(b_))).transposed().to_4x4(); cd.ortho_scale = w; r.resolution_x, r.resolution_y, r.resolution_percentage = round(w*pm), round(h*pm), 100; r.use_file_extension = False; r.filepath = W + f"/pos_{t}.exr"; bpy.ops.render.render(write_still=True); print("POS", t, r.resolution_x, r.resolution_y)
