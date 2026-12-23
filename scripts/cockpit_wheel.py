# executed in cockpit_build.py's namespace (stage 3, after column and console): steering wheel centre after the real Aventador: thin faceted shield, metal arms that run into rim and hub, gloss pods, twin lower blades; shift paddles on real feet
# wheel-local coordinates in mm: x right, y towards 12 o'clock, z to the driver. right half given, left mirrored
for o in [o for o in bpy.data.objects if o.name.startswith(("HUB_", "WHEEL_key", "WHEEL_txt", "WHEEL_BADGE"))]: bpy.data.objects.remove(o)
wbo = bpy.data.objects["WHEEL_BASE"]; mn_ = [m.name for m in wbo.data.materials]; bm = bmesh.new(); bm.from_mesh(wbo.data); hub_, sat_, alu_ = (mn_.index(n) for n in ("ck_leather_hub", "ck_plastic_satin", "ck_alu_dark"))
kill = [f for f in bm.faces if f.material_index in (hub_, alu_) or (f.material_index == sat_ and abs(f.calc_center_median().x) < .138 and f.calc_center_median().y < .034)]; print("NOTE WHEEL base faces replaced", len(kill), "of", len(bm.faces)); bmesh.ops.delete(bm, geom=kill, context="FACES")
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"); op_ = [e for e in bm.edges if e.is_boundary]; fl_ = bmesh.ops.holes_fill(bm, edges=op_, sides=0)["faces"]; rim_i = mn_.index("ck_wheel_rim")      # the rim is closed again where the old spokes were cut away
for f in fl_: f.material_index = rim_i; f.smooth = False
bmesh.ops.triangulate(bm, faces=[f for f in fl_ if len(f.verts) > 4]); print("NOTE WHEEL rim openings closed", len(fl_), "of", len(op_), "open edges"); bm.to_mesh(wbo.data); bm.free(); wbo.data.update()
def zpl(a, b, c, x, y):      # height at (x, y) of the plane through three points, so every facet is truly flat
    n = (V(b) - V(a)).cross(V(c) - V(a)); return a[2] - (n.x * (x - a[0]) + n.y * (y - a[1])) / n.z
def facet_normals(o, big=2.0e-5):
    """flat facets stay flat to their very edge and only the bevels turn: without this the shading bulges like a cushion"""
    me = o.data; best = {}; acc = [V((0, 0, 0)) for _ in me.vertices]
    for p in me.polygons:
        for v in p.vertices:
            acc[v] += p.normal * p.area
            if p.area > big and p.area > best.get(v, (0,))[0]: best[v] = (p.area, p.normal.copy())
    me.normals_split_custom_set_from_vertices([best[i][1] if i in best else a.normalized() if a.length > 0 else V((0, 0, 1)) for i, a in enumerate(acc)])
# one flat centre band that narrows downwards; beside it three planes a side (upper, middle, lower) and one plane at top and bottom, as on the real cover
kk = 1.03; C0, C1, C2 = (29, 32, 22), (31, 9, 22), (14, -66, 22); S1 = (67, 8, 5); A1 = (53, 29, zpl(C0, C1, S1, 53, 29)); S2 = (61, -42, zpl(C1, C2, S1, 61, -42)); B1 = (15, -95, 6); G1 = (38, -80, zpl(C2, S2, B1, 38, -80)); T1 = (27, 40, 9); HUB_TOP = (-.0020, .0220)
PT = [C0, C1, C2, S1, A1, S2, B1, G1, T1]; FC = [(0, 4, 3, 1), (1, 3, 5, 2), (2, 5, 7, 6), (0, 8, 4)]      # revision 4: the planes only steer a height field, every edge between them is rounded over 5 mm, the outer edge has a radius of 4.4 mm. sharp facets looked like a low-poly model
OUT_h = [(x * kk, y * kk) for x, y, _ in (T1, A1, S1, S2, G1, B1)]; OUT_h = OUT_h + [(-x, y) for x, y in reversed(OUT_h)]; mmv = lambda P: [(x / 1000, y / 1000) for x, y in P]
def hub_field():
    from mathutils.bvhtree import BVHTree
    VV = [V((x * kk, y * kk, z)) for x, y, z in PT] + [V((-x * kk, y * kk, z)) for x, y, z in PT]; n_ = len(PT); FF = [f for f in FC] + [tuple(i + n_ for i in reversed(f)) for f in FC] + [(0, 1, 2, 2 + n_, 1 + n_, n_), (n_, 8 + n_, 8, 0), (2, 6, 6 + n_, 2 + n_)]; t_ = BVHTree.FromPolygons(VV, FF); st = .6; xs, ys = np.arange(-76, 76.1, st), np.arange(-104, 48.1, st); Z, M_ = np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            h = t_.ray_cast(V((x, y, 99)), V((0, 0, -1)))[0]
            if h: Z[i, j], M_[i, j] = h.z, 1
    k = np.exp(-.5 * (np.arange(-9, 10) * st / 1.7) ** 2); k /= k.sum(); bl = lambda A: np.apply_along_axis(lambda q: np.convolve(q, k, "same"), 1, np.apply_along_axis(lambda q: np.convolve(q, k, "same"), 0, A)); w = bl(M_); H = bl(Z) / np.maximum(w, 1e-6)
    for _ in range(60):      # carry the height a little past the outline
        bad = w < .02
        if not bad.any(): break
        S, C_ = np.zeros_like(H), np.zeros_like(H)
        for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0)): g = np.roll(np.where(bad, 0, 1), (a, b), (0, 1)); S += np.roll(np.where(bad, 0, H), (a, b), (0, 1)); C_ += g
        fill = bad & (C_ > 0); H[fill] = S[fill] / C_[fill]; w[fill] = 1
    def at(x, y): u, v = np.clip((x - xs[0]) / st, 0, len(xs) - 1.001), np.clip((y - ys[0]) / st, 0, len(ys) - 1.001); j, i = int(u), int(v); a, b = u - j, v - i; return H[i, j] * (1 - a) * (1 - b) + H[i, j + 1] * a * (1 - b) + H[i + 1, j] * (1 - a) * b + H[i + 1, j + 1] * a * b
    return at
hz_ = hub_field(); Pq_ = mmv(OUT_h); Pq_ = Pq_ if G.poly_area(Pq_) > 0 else list(reversed(Pq_)); Pq_ = G.round_poly(Pq_, .0095, 9); Pv_ = [V((x, y, 0)) for x, y in Pq_]; Pv_ = G.resample(Pv_ + Pv_[:1], .0015)[:-1]; Pq_ = [(p.x, p.y) for p in Pv_]; RE_ = 4.4; bm = bmesh.new(); RG_ = []
dl_ = [RE_ * (1 - math.cos(math.pi / 2 * k / 8)) for k in range(9)] + [5.6, 7.2, 9.0, 11.0]; base_ = [bm.verts.new((x * .985, y * .985, -.0130)) for x, y in Pq_]; RG_.append(base_)
for d_ in dl_: q_ = G.inset_poly(Pq_, d_ / 1000) if d_ else Pq_; dz_ = RE_ - math.sqrt(max(0, RE_ ** 2 - (RE_ - min(d_, RE_)) ** 2)); RG_.append([bm.verts.new((x, y, (hz_(x * 1000, y * 1000) - dz_) / 1000)) for x, y in q_])
cx_, cy_ = 0.0, -.022; last_ = [(v.co.x, v.co.y) for v in RG_[-1]]
for t_ in np.linspace(1, 0, 24)[1:-1]: RG_.append([bm.verts.new((cx_ + (x - cx_) * t_, cy_ + (y - cy_) * t_, hz_((cx_ + (x - cx_) * t_) * 1000, (cy_ + (y - cy_) * t_) * 1000) / 1000)) for x, y in last_])
for a_, b_ in zip(RG_, RG_[1:]):
    for i in range(len(a_)): bm.faces.new((a_[i], a_[(i + 1) % len(a_)], b_[(i + 1) % len(a_)], b_[i]))
c_ = bm.verts.new((cx_, cy_, hz_(cx_ * 1000, cy_ * 1000) / 1000)); [bm.faces.new((RG_[-1][i], RG_[-1][(i + 1) % len(RG_[-1])], c_)) for i in range(len(RG_[-1]))]
cov_ = G.obj("HUB_cover", bm, C_DASH, M.hub_suede, PIV, True, 180); print("NOTE WHEEL hub cover soft, faces", len(cov_.data.polygons), "height mm at the crest %.1f" % hz_(0, 0))
def lay(z0, kx=0.0, ky=0.0): ex_, ey_ = V((1, 0, kx)), V((0, 1, ky)); return cols(ex_, ey_, ex_.cross(ey_).normalized(), V((0, 0, z0 / 1000)))
# parting line of the cover: a dark groove 6 mm inside the outline, laid onto the facets
from mathutils.bvhtree import BVHTree as BVT3_
bt_ = BVT3_.FromPolygons([v.co.copy() for v in cov_.data.vertices], [list(p.vertices) for p in cov_.data.polygons]); sl0 = mmv(OUT_h); sl0 = sl0 if G.poly_area(sl0) > 0 else list(reversed(sl0)); sl0 = G.round_poly(G.inset_poly(sl0, .0100), .0070, 6); sl_ = [V((x, y, 0)) for x, y in sl0]; sl_ = G.resample(sl_ + sl_[:1], .0016)[:-1]; pr_ = []
for p in sl_:
    q = bt_.ray_cast(V((p.x, p.y, .2)), V((0, 0, -1)))
    if q[0]: pr_.append((q[0], q[1] if q[1].z > 0 else -q[1]))
bm = bmesh.new(); rw, lip_ = [], []
for i, (p, n) in enumerate(pr_): t = (pr_[(i + 1) % len(pr_)][0] - pr_[i - 1][0]).normalized(); sd = n.cross(t).normalized(); rw.append([bm.verts.new(p + sd * w + n * .00010) for w in (-.00140, .00140)]); lip_.append(p - sd * .00215 + n * .00015)
for i in range(len(rw)): A_, B_ = rw[i], rw[(i + 1) % len(rw)]; bm.faces.new((A_[0], A_[1], B_[1], B_[0]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces); G.obj("HUB_seam_line", bm, C_DASH, M.dark_void, PIV, False); # a stitched seam runs along the split line
sq_ = [V((x, y, 0)) for x, y in G.round_poly(G.inset_poly(sl0, .0036), .0055, 6)]; sq_ = G.resample(sq_ + sq_[:1], .0016); hq_ = [bt_.ray_cast(V((p.x, p.y, .2)), V((0, 0, -1))) for p in sq_]; hq_ = [(q[0], q[1] if q[1].z > 0 else -q[1]) for q in hq_ if q[0]]; stitch_run([p for p, _ in hq_], [n for _, n in hq_], "HUB_stitch", M.stitch, L=.0036, gap=.0017, r=.00048, col=C_DASH, parent=PIV, irr=.05); print("NOTE WHEEL seam line points", len(pr_), "of", len(sl_))
def plate2(P, t, name, mat, M4, bevel, parent=PIV, holes=()): return flat([mmv(P if G.poly_area(P) > 0 else list(reversed(P)))] + [mmv(list(reversed(h)) if G.poly_area(h) > 0 else h) for h in holes], t / 2000, name, mat, M4, C_DASH, bevel / 1000, parent, 3)
def scl(P, k, dy=-28): return [(x * k, dy + (y - dy) * k) for x, y in P]
plate2(scl(OUT_h, .86), 50, "HUB_housing", M.frit, lay(-36), 1.5); G.lathe([(.034, -.112), (.034, -.050), (.030, -.046)], "HUB_column", C_DASH, M.satin, Matrix.Identity(4), PIV, 48, 35, caps=False)
ZA_, KA_ = -38.5, .30      # the arms rise 30 mm from hub to rim like the original ones: the gloves were posed on that surface
KN_ = (("PIT", "RADIO", "WASH"), ("+", "MAP", "\u2212"))
for s in (-1, 1):
    mx_s = lambda P, s=s: [(s * x, y) for x, y in P]; AR = lay(ZA_, s * KA_)      # arm: 9 mm plate rising from hub to rim
    plate2(mx_s([(50, 12), (92, 13), (120, 12), (134, 5), (147, -5), (147, -44), (138, -56), (112, -60), (50, -47)]), 9, "SPOKE_arm", M.spoke, AR, 1.7); POD = [(87, 3), (95, 11), (121, 11), (131, 1), (131, -25), (120, -39), (98, -40), (87, -29)]
    OFS = lambda P, d: [(107 + (x - 107) * (1 + d / 22), -14 + (y + 14) * (1 + d / 26)) for x, y in P]; AP = lay(ZA_ + 6.4, s * KA_); plate2(mx_s(OFS(POD, 1.9)), 4.4, "SPOKE_pod_frame", M.spoke_bright, AP, .8, holes=[mx_s(OFS(POD, .15))]); AP2 = lay(ZA_ + 7.0, s * KA_); plate2(mx_s(POD), 5.2, "SPOKE_pod", M.piano_in, AP2, 1.2)
    for k, nm in enumerate(KN_[s > 0]):
        KM = lay(ZA_ + 9.6, s * KA_) @ Matrix.Translation((s * .1085, (-.0020 - .0125 * k), 0)); G.pillow(G.rrect(.0215, .0098, .0022, 5), .0024, "WHEEL_key", C_DASH, M.key_black, KM, PIV, bevel=.0008, crown=.0003, base=-.0010); text(nm, .0062 if len(nm) < 5 else .0056, KM @ Matrix.Translation((0, 0, .00285)), "WHEEL_txt", M.label, parent=PIV)
    BL_ = lay(-23.5, 0, -.225); q_ = [(25, -79, 1.2), (40, -75, 5.4), (50, -73, .4), (40, -146, .4), (33, -146, 4.6), (21, -146, 1.2)]; bm = bmesh.new(); t_ = [bm.verts.new((s * x / 1000, y / 1000, z / 1000)) for x, y, z in q_]; b_ = [bm.verts.new((s * x / 1000, y / 1000, -.0040)) for x, y, z in q_]      # blade with a ridge along it: one plane catches the windscreen, the other falls away
    for f in ((t_[0], t_[1], t_[4], t_[5]), (t_[1], t_[2], t_[3], t_[4]), tuple(b_)): bm.faces.new(f)
    for i in range(6): bm.faces.new((t_[i], b_[i], b_[(i + 1) % 6], t_[(i + 1) % 6]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bmesh.ops.bevel(bm, geom=[e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(4)], offset=.0007, offset_type="OFFSET", segments=2, profile=.55, affect="EDGES", clamp_overlap=True); o_ = G.obj("SPOKE_lower", bm, C_DASH, M.spoke_low, PIV, True, 180); o_.matrix_local = BL_; facet_normals(o_)
plate2([(-27, -82), (27, -82), (22, -145), (-22, -145)], 5, "SPOKE_web", M.satin, lay(-28.5, 0, -.225), .8)
# ---------- shift paddles: bevelled carbon blade, alloy arm, foot bolted to the column shroud
for nm, s in (("R", 1), ("L", -1)):
    e = bpy.data.objects[f"PADDLE_{nm}_PIVOT"]; h = V(e.matrix_local.translation); old_ = bpy.data.objects[f"PADDLE_{nm}"]; bpy.data.objects.remove(old_); UP_ = V((0, 0, LIFT_)); IH = Matrix.Translation(UP_ - h); BP_ = [(164, -42), (167.5, -14), (169, 8), (166, 33), (155, 60), (138, 90), (121, 88), (127, 70), (134.5, 53), (147, 30), (150, 4), (150, -42)]; P_ = [(s * x / 1000, y / 1000) for x, y in BP_]; P_ = G.round_poly(P_ if G.poly_area(P_) > 0 else list(reversed(P_)), .0016, 3)
    # the blade: 5.1 mm carbon plate, both rims rounded for the finger behind it, the front rim cut at 45 degrees and left bright, so that a glint runs along it when it is pulled
    hole_ = lambda x, y, r, sx_=1.0, n=40: [(s * (x + r * math.cos(-2 * math.pi * i / n)) / 1000, (y + r * math.sin(-2 * math.pi * i / n) * sx_) / 1000) for i in range(n)][::(1 if s > 0 else -1)]
    slot_ = lambda x, y0, y1, r, n=14: [(s * (x + r * math.cos(a)) / 1000, ((y0 if math.sin(a) < 0 else y1) + r * math.sin(a)) / 1000) for a in [-math.pi * 2 * (i + .5) / (2 * n) for i in range(2 * n)]][::(1 if s > 0 else -1)]
    CUT_ = lambda g: [hole_(150.4, 43.5, 2.9 + g), hole_(144.9, 55.0, 2.7 + g), hole_(138.9, 65.8, 2.5 + g), slot_(158.2, -31, -14, 2.1 + g), slot_(159.2, -2, 16, 2.1 + g)]
    o_ = flat([P_] + CUT_(0), .00255, f"PADDLE_{nm}", M.paddle_alu, IH @ Matrix.Translation((0, 0, -.05625)), C_DASH, .0015, e, 0); o_.data.materials.append(M.paddle_edge)
    for p_ in o_.data.polygons:
        if .2 < abs(p_.normal.z) < .97: p_.material_index = 1
    # two screws hold the blade to its arm
    for k_, y_ in enumerate((27.5, -7.5)): G.lathe([(0, .0005), (.0011, .0005), (.0012, .0014), (.0021, .0014), (.0027, .0009), (.0028, 0)], f"PADDLE_{nm}_screw", C_DASH, M.bolt, IH @ Matrix.Translation((s * (.1546 - .0004 * k_), y_ / 1000, -.0537)), e, 22, 30)
    e["outline_mm"] = [c for x, y in BP_ for c in (float(s * x), float(y))]; e["z_front_mm"], e["z_back_mm"] = (-.0537 + LIFT_) * 1000, (-.0588 + LIFT_) * 1000; e["lever_mm"] = 169.0 - abs(h.x) * 1000; e["travel_mm"] = 11.0; e["travel_deg"] = 2 * math.degrees(math.asin(11.0 / 2 / e["lever_mm"])); print("NOTE WHEEL paddle", nm, "hinge", [round(c * 1000, 1) for c in h], "lever %.1f mm, %.2f degrees" % (e["lever_mm"], e["travel_deg"])); flat([G.inset_poly(P_, .0022)] + CUT_(2.4), .0004, f"PADDLE_{nm}_back", M.satin, IH @ Matrix.Translation((0, 0, -.0584)), C_DASH, .0002, e)
    path_ = [V((s * x / 1000, y / 1000, z / 1000)) + UP_ - h for x, y, z in ((150, 17, -61.5), (128, 16, -71), (110, 15, -86), (94, 14.5, -99), (80, 14, -108), (66, 13, -114))]; G.sweep(G.smooth_path(path_, .004, .012), lambda t, i: G.rrect(.0052, .030 - .014 * min(1, t * 1.8), .0014, 3), f"PADDLE_{nm}_arm", C_DASH, M.frit, e, up=V((0, 1, 0)), angle=32)
    text("+" if s > 0 else "\u2212", .0150, IH @ Matrix.Translation((s * .1334, .0788, -.05366)), f"PADDLE_{nm}_mark", M.paddle_ink, C_DASH, "SairaCondensed-Bold.ttf", parent=e)
    ft = cols(V((.80, 0, -s * .60)), V((0, 1, 0)), V((s * .60, 0, .80)), V((s * .0800, .0140, -.1030))); G.box((.030, .040, .010), "PADDLE_foot", C_DASH, M.spoke, ft, pb_, .0022, 3); G.box((.0265, .0360, .0078), "PADDLE_spacer", C_DASH, M.toggle_alu, ft @ Matrix.Translation((0, 0, .0090)), pb_, .0008, 3)      # the spacer block, the bolts go through it
    for y in (-.0140, .0140): G.lathe([(0, .0048), (.0036, .0048), (.0036, .0074), (.0030, .0082), (.0018, .0082), (.0017, .0060), (0, .0060)], "PADDLE_foot_bolt", C_DASH, M.bolt, ft @ Matrix.Translation((s * .006, y, .0080)), pb_, 24)
for o in [o for o in bpy.data.objects if o.name.startswith("PADDLE_mark")]: bpy.data.objects.remove(o)
print("NOTE WHEEL cover mm", round(2 * S1[0] * kk), "x", round((T1[1] - B1[1]) * kk), "edge heights", [round(p[2], 1) for p in PT])
