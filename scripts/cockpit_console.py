# executed in cockpit_build.py's namespace (stage 3g): centre console rebuilt control for control after the real Aventador S / SVJ.
# outlines were measured in a museum photo (Wikimedia Commons, "Lamborghini Aventador S Roadster, IAA 2017", Matti Blume, CC BY-SA 4.0; measured only, no pixels used).
# photo pixel -> console plane by one homography, solved from the console's own mirror symmetry, one circle, and the eight menu keys of the base car
KEYS_L = dict(NAV=[(770, 1868), (835, 1833), (882, 1816), (905, 1822), (918, 1845), (945, 1912), (800, 1938)], INFO=[(801, 1943), (947, 1915), (987, 1997), (963, 2013), (839, 2025)], CAR=[(852, 2055), (970, 2025), (1007, 2047), (1039, 2115), (890, 2139)], SETUP=[(894, 2145), (1039, 2121), (1090, 2228), (1074, 2237), (997, 2228), (917, 2210)])
KEYS_R = dict(RADIO=[(1492, 1752), (1509, 1743), (1557, 1746), (1620, 1770), (1630, 1835), (1516, 1840)], MEDIA=[(1516, 1845), (1632, 1840), (1652, 1921), (1560, 1931), (1532, 1923)], NAME=[(1542, 1963), (1564, 1944), (1659, 1946), (1672, 2028), (1561, 2041)], TEL=[(1562, 2046), (1673, 2033), (1691, 2096), (1612, 2157), (1587, 2155)])
def cen_(P): a = G.poly_area(P); n = len(P); return (sum((P[i][0] + P[(i + 1) % n][0]) * (P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1]) for i in range(n)) / (6 * a), sum((P[i][1] + P[(i + 1) % n][1]) * (P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1]) for i in range(n)) / (6 * a))
KO, _ = frame_of([(1150, 690), (1151, 690)], P0); KI = KO.inverted()
def uv0(px, pl): q = KI @ on_plane(px, pl); return (q.x, q.y)
OLD = dict(NAV=((1071, 651), PL), INFO=((1065, 671), PL), CAR=((1058, 691), PL), SETUP=((1054, 712), PL), RADIO=((1240, 689), PR), MEDIA=((1231, 707), PR), NAME=((1220, 728), PR), TEL=((1210, 747), PR)); REAL = {k: cen_(p) for k, p in {**KEYS_L, **KEYS_R}.items()}
# corner for corner: museum photo <-> face-on product photo of the same trim (scopione.com carbon trim kit; measured only), which carries the true taper; then one similarity onto the base car's keys
TWIN = [((487, 1144), (957, 588)), ((1407, 1094), (1782, 686)), ((677, 1531), (962, 915)), ((654, 1720), (893, 1060)), ((912, 2289), (905, 1520)), ((946, 2333), (925, 1555)), ((1429, 2417), (1255, 1720)), ((1712, 2228), (1600, 1625)), ((1729, 2189), (1620, 1600)), ((1601, 1594), (1735, 1150)), ((1507, 1472), (1698, 1020)),
    ((820, 1540), (1075, 940)), ((920, 1467), (1190, 912)), ((1300, 1435), (1500, 948)), ((1390, 1500), (1578, 1015)), ((1571, 2262), (1445, 1630)), ((1407, 2363), (1255, 1690)), ((1176, 2323), (1075, 1600)), ((616, 1231), (975, 705)), ((585, 1275), (975, 795)), ((1438, 1226), (1735, 800)), ((1454, 1310), (1715, 880)), ((810, 1171), (1180, 655)), ((1195, 1146), (1530, 693)), ((1260, 1383), (1530, 918)),
    ((762, 1856), (915, 1165)), ((918, 1815), (1050, 1165)), ((1103, 2225), (1057, 1510)), ((912, 2212), (935, 1465)), ((1490, 1737), (1560, 1230)), ((1622, 1765), (1685, 1265)), ((1697, 2105), (1615, 1545)), ((1578, 2155), (1480, 1575))]
def dlt(src, dst):
    a, b = np.array(src, float), np.array(dst, float); ma, sa, mb, sb = a.mean(0), a.std(), b.mean(0), b.std(); A_ = []
    for (x, y), (u, v) in zip((a - ma) / sa, (b - mb) / sb): A_ += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    H_ = np.linalg.svd(np.array(A_))[2][-1].reshape(3, 3); return np.array([[sb, 0, mb[0]], [0, sb, mb[1]], [0, 0, 1]]) @ H_ @ np.array([[1 / sa, 0, -ma[0] / sa], [0, 1 / sa, -ma[1] / sa], [0, 0, 1]])
H1 = dlt(*zip(*TWIN))
for _ in range(3):      # drop corners I matched wrongly, refit
    e0 = [math.dist((lambda w: (w[0] / w[2], w[1] / w[2]))(H1 @ np.array((*a, 1.0))), b) for a, b in TWIN]; md = float(np.median(e0)); TWIN = [t for t, e in zip(TWIN, e0) if e < max(3.0 * md, 6.0)]; H1 = dlt(*zip(*TWIN))
def h1(p): w = H1 @ np.array((p[0], p[1], 1.0)); return complex(w[0] / w[2], -w[1] / w[2])
e1 = [abs(h1(a) - complex(b[0], -b[1])) for a, b in TWIN]; zs, zo = np.array([h1(REAL[k]) for k in OLD]), np.array([complex(*uv0(*OLD[k])) for k in OLD]); SYM = [((677, 1531), (1507, 1472)), ((912, 2289), (1729, 2189)), ((820, 1540), (1390, 1500)), ((1176, 2323), (1571, 2262)), ((976, 1752), (1400, 1702)), ((925, 1551), (1359, 1542))]
mids = [(h1(p) + h1(q)) / 2 for p, q in SYM] + [h1((1429, 2417)), h1((1407, 2363))]; pf = np.polyfit([m.imag for m in mids], [m.real for m in mids], 1); ROT = math.atan(pf[0])      # the trim lies askew in its photo: turn its mirror axis upright
zr = zs * complex(math.cos(ROT), math.sin(ROT)); sc_ = float(np.real(np.vdot(zr - zr.mean(), zo - zo.mean()) / np.vdot(zr - zr.mean(), zr - zr.mean()))); ax_z = np.mean([(m * complex(math.cos(ROT), math.sin(ROT))).real for m in mids]); U0 = (KI @ V((0, *KO.translation[1:]))).x; t_ = complex(U0 - sc_ * ax_z, (zo.mean() - sc_ * zr.mean()).imag)      # mirror axis on the centre line of the car
def ph(p): z = h1(p) * complex(math.cos(ROT), math.sin(ROT)) * sc_ + t_; return (z.real, z.imag)
print("NOTE CONSOLE corner fit rms %.2f mm, worst %.1f" % (1000 * sc_ * math.sqrt(np.mean(np.square(e1))), 1000 * sc_ * max(e1)), "| scale mm per photo unit %.4f" % (1000 * sc_), "| keys off by mm", {k: round(1000 * math.dist(ph(REAL[k]), uv0(*OLD[k])), 1) for k in OLD}, "| MMI ring mm %.1f x %.1f" % (1000 * math.dist(ph((1218.6, 2037)), ph((1435, 2037))), 1000 * math.dist(ph((1325.7, 1945.7)), ph((1335, 2169)))))
print("NOTE CONSOLE corners used", len(TWIN), "askew deg %.1f" % math.degrees(ROT), "centre line at u mm %.1f" % (1000 * U0)); print("NOTE CONSOLE mirror axis mm (should be one number):", [round(500 * (ph(p)[0] + ph(q)[0]), 1) for p, q in SYM], "| bottom tip", round(1000 * ph((1429, 2417))[0], 1), "MMI", round(1000 * ph((1326, 2058))[0], 1))
KC_ = KO @ Matrix.Translation((U0, 0, 0)); json.dump(dict(pairs=[[(ph(p)[0] - U0) * 1000, ph(p)[1] * 1000, *p] for p, _ in TWIN], frame=[list(r) for r in KC_]), open(os.path.expanduser("~/ring/cockpit_wip/CONSOLE_match.json"), "w"))
# ================================================================= the part itself. millimetres; x from the centre line, y along the console (0 = middle, + = towards the screen), z out of the panel. right half given, left mirrored
rng_ = random.Random(5); KC_ = KO @ Matrix.Translation((U0, 0, 0)); BZ = Surf([io, dm]); m1 = lambda P: [(x / 1000, y / 1000) for x, y in P]; mirr = lambda P: [(-x, y) for x, y in P]
def ccw(P): return P if G.poly_area(P) > 0 else list(reversed(P))
def sym(R_): return ccw(list(R_) + [(-x, y) for x, y in reversed(R_) if abs(x) > .01])      # right half, top to bottom
def rnd(P, r, seg=4): return G.round_poly(ccw(P), r, seg)
for o in [o for o in bpy.data.objects if o.name.startswith(("CONSOLE_", "TOGGLE_"))]: bpy.data.objects.remove(o)
XI = lambda y: 60.9 + (min(y, 82) - 82) * 18.0 / 151      # edge of the inset: from here the side strips fall away towards the leather
NOM = [(166, 99), (157, 95), (88, 88.5), (58, 102), (52, 102.5), (-57, 87), (-66, 82)]; REACH = lambda y: 88 + (y + 66) * .12
def XO(y): return min(float(np.interp(y, [q[0] for q in reversed(NOM)], [q[1] for q in reversed(NOM)])), REACH(y) - 4.6 - 3.4 * min(1.0, max(0.0, -y / 60)))
def bz(x, y): h = BZ.ray(KC_ @ V((x / 1000, y / 1000, .06)), KC_.to_3x3() @ V((0, 0, -1)))[0]; return 1000 * (KC_.inverted() @ h).z if h else 0
_yy = np.arange(-70, 171, 6.0); _zz = np.array([np.clip(np.mean([bz(s * (XO(y) + 1.5), y) for s in (-1, 1)]), -9, .5) for y in _yy]); _zz = np.convolve(np.pad(_zz, 2, "edge"), np.ones(5) / 5, "valid"); print("NOTE CONSOLE trim edge height mm", {int(y): round(float(z), 1) for y, z in list(zip(_yy, _zz))[::5]})
ZO = lambda y: float(np.interp(y, _yy, _zz))
def slope(y): return ZO(y) / max(8, XO(y) - XI(y)) * float(np.clip((100 - y) / 14, 0, 1))
def fz(x, y): return (abs(x) - XI(y)) * slope(y) if abs(x) > XI(y) else 0.0
def fr(x, y, lift=0.0):      # frame on the panel at (x, y) mm, z out
    s = slope(y) * (1 if x > 0 else -1) if abs(x) > XI(y) else 0.0; tx = V((1, 0, s)).normalized(); n = tx.cross(V((0, 1, 0))).normalized(); return KC_ @ cols(tx, V((0, 1, 0)), n, V((x / 1000, y / 1000, fz(x, y) / 1000)) + n * lift / 1000)
FL = Matrix.Identity(4)
def plate(outer, holes, z0, z1, name, mat, bevel=.5, drape=True):
    """moulding with rolled edges between heights z0 and z1 (mm), openings cut out, laid over the folds of the console; uv in metres"""
    o = flat([m1(ccw(outer))] + [m1(list(reversed(ccw(h)))) for h in holes], (z1 - z0) / 2000, name, mat, Matrix.Translation((0, 0, (z0 + z1) / 2000)), C_DASH, bevel / 1000, res=3); me = o.data; bm = bmesh.new(); bm.from_mesh(me)
    if drape:
        for s in (-1, 1): a, b = V((s * XI(-100) / 1000, -.1, 0)), V((s * XI(82) / 1000, .082, 0)); bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-7, plane_co=a, plane_no=(b - a).cross(V((0, 0, 1))).normalized()); bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-7, plane_co=V((s * .0609, 0, 0)), plane_no=V((1, 0, 0)))
        for y in range(-84, 168, 12): bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-7, plane_co=V((0, y / 1000, 0)), plane_no=V((0, 1, 0)))
        for v in bm.verts: v.co.z += fz(v.co.x * 1000, v.co.y * 1000) / 1000
    uvl = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops: lp[uvl].uv = (lp.vert.co.x * 1.35, lp.vert.co.y * 1.35)
    bm.transform(KC_); bm.to_mesh(me); bm.free(); me.update(); return o
def insv(P, d):
    """inset a CCW polygon, every edge by its own distance"""
    n = len(P); L_ = []
    for i in range(n): a, b = P[i], P[(i + 1) % n]; e = (b[0] - a[0], b[1] - a[1]); l = math.hypot(*e) or 1e-9; nx, ny = -e[1] / l, e[0] / l; L_.append((nx, ny, nx * a[0] + ny * a[1] + d[i]))
    out = []
    for i in range(n):
        a, b = L_[i - 1], L_[i]; D = a[0] * b[1] - a[1] * b[0]
        out.append(((a[2] * b[1] - a[1] * b[2]) / D, (a[0] * b[2] - a[2] * b[0]) / D) if abs(D) > .05 else (P[i][0] + b[0] * d[i], P[i][1] + b[1] * d[i]))
    lim = 2.1 * max(abs(q) for q in d)      # needle-sharp corners must not fly off
    for i in range(n):
        v = (out[i][0] - P[i][0], out[i][1] - P[i][1]); l = math.hypot(*v)
        if l > lim > 0: out[i] = (P[i][0] + v[0] * lim / l, P[i][1] + v[1] * lim / l)
    return out
def cap(P, h, ins, name, mat, M4=None, r=.7, z0=-2.0, dish=.25, soft=.45):
    """keycap: straight skirt, one sloped facet per side (ins: outward edge normal -> width in mm), softly broken top edge, faint finger dish. P in mm, absolute panel coordinates unless M4 is given"""
    P = ccw(P); cx, cy = cen_(P); M4 = M4 or fr(cx, cy); Q = [(x - cx, y - cy) for x, y in P]; n = len(Q); d = []
    for i in range(n): a, b = Q[i], Q[(i + 1) % n]; l = math.dist(a, b) or 1e-9; d.append(ins((b[1] - a[1]) / l, -(b[0] - a[0]) / l) if callable(ins) else ins)
    ring = lambda k: rnd(insv(Q, [q * k for q in d]), r, 4); top = ring(1.0); e = .16; R_ = [(ring(0), z0), (ring(0), h * .40), (ring(.05), h * .40 + (h * .60) * .10), (ring(1 - e), h - soft * .42), (ring(1.0), h - soft * .06), (ring(1.0 + e * .8), h)]
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); V_ = [[bm.verts.new((x / 1000, y / 1000, z / 1000)) for x, y in p] for p, z in R_]; m = len(V_[0])
    for a, b in zip(V_, V_[1:]):
        for k in range(m): bm.faces.new((a[k], a[(k + 1) % m], b[(k + 1) % m], b[k]))
    prev = V_[-1]; tx, ty = [sum(v.co[i] for v in prev) / m for i in (0, 1)]
    for j in (1, 2, 3): t = j / 4; cur = [bm.verts.new((v.co.x + (tx - v.co.x) * t, v.co.y + (ty - v.co.y) * t, (h - dish * (1 - (1 - t) ** 2)) / 1000)) for v in V_[-1]]; [bm.faces.new((prev[k], prev[(k + 1) % m], cur[(k + 1) % m], cur[k])) for k in range(m)]; prev = cur
    c = bm.verts.new((tx, ty, (h - dish) / 1000)); [bm.faces.new((prev[k], prev[(k + 1) % m], c)) for k in range(m)]
    for f in bm.faces:
        for lp in f.loops: lp[uvl].uv = (lp.vert.co.x, lp.vert.co.y)
    bm.transform(M4); o = G.obj(name, bm, C_DASH, mat, ROOT, True, 24); return o, M4, (cx, cy)
def stamp(o, tgt, up, off=.04):
    """press a flat print onto the surface below it"""
    T_ = Surf([q for q in (tgt if isinstance(tgt, (list, tuple)) else [tgt])]); up = up.normalized(); m = o.matrix_local
    for v in o.data.vertices:
        h = T_.ray(m @ v.co + up * .003, -up)[0]
        if h: v.co = m.inverted() @ (h + up * off / 1000)
    return o
def heavier(me, bx, by):
    """thicken flat lettering: every outline point moves outwards, much further sideways than up or down. An even outline closed the S and the A, SETUP read BETUP from the lens"""
    n = {}; P = [v.co.copy() for v in me.vertices]; cnt = {}
    for f in me.polygons:
        for k in f.edge_keys: cnt.setdefault(k, []).append(f)
    for (a, b), F in cnt.items():
        if len(F) == 1: d = (P[b] - P[a]); m = V((d.y, -d.x, 0)); m = m.normalized() if m.length > 1e-9 else m; m = m if m.dot(F[0].center - P[a]) < 0 else -m; n.setdefault(a, []).append(m); n.setdefault(b, []).append(m)
    for i, L_ in n.items():
        m = sum(L_, V((0, 0, 0))); m = m.normalized() if m.length > 1e-6 else L_[0]; k = 1 / max(.55, m.dot(L_[0])); me.vertices[i].co = P[i] + V((m.x * bx, m.y * by, 0)) * k
def leg(s, x, y, ch, w, tgt=None, name="CONSOLE_txt", mat=None, lift=.1, M4=None, bold=.046, font="Michroma.ttf"):
    """printed legend: cap height ch and overall width w in mm, set in the car's square grotesque, stroke weight thickened by bold"""
    ch, w = ch * 1.40, w * 1.20      # larger than measured on the car: at this distance a true-size legend is only three pixels high
    c = bpy.data.curves.new(name, "FONT"); c.body = s; c.size = 1.0; c.align_x = "CENTER"; c.align_y = "CENTER"; c.font = FONT(font); c.resolution_u = 8; o = bpy.data.objects.new("tmp", c); sc.collection.objects.link(o); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); heavier(me, bold * .46, bold * .05); q = np.array([v.co[:2] for v in me.vertices]); lo, hi = q.min(0), q.max(0); kx, ky = w / 1000 / (hi[0] - lo[0]), ch / 1000 / (hi[1] - lo[1]); X_ = (fr(x, y) if M4 is None else M4 @ Matrix.Translation((x / 1000, y / 1000, 0))) @ Matrix.Translation((0, 0, lift / 1000)); me.transform(X_ @ Matrix.Diagonal((kx, ky, 1, 1)) @ Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0))); me.materials.clear(); o = G.obj(name, me, C_DASH, mat or M.legend, ROOT, False)
    return stamp(o, tgt, X_.to_3x3() @ V((0, 0, 1))) if tgt else o
def strokes(lines, w, name, mat, M4, k=1.0):
    """line icon: every polyline (mm; closed if it ends where it starts) becomes a flat band of width w"""
    w = max(.60, w * 1.30)      # as much heavier as the lettering, never under .6 mm
    bm = bmesh.new()
    for L_ in lines:
        P = [V((x * k, y * k)) for x, y in L_]; cl_ = (P[0] - P[-1]).length < 1e-6; P = P[:-1] if cl_ else P; n = len(P); A_, B2_ = [], []
        for i in range(n):
            a = P[i - 1] if (i or cl_) else None; b = P[(i + 1) % n] if (i < n - 1 or cl_) else None; d1 = (P[i] - a).normalized() if a is not None else None; d2 = (b - P[i]).normalized() if b is not None else None; d1 = d1 or d2; d2 = d2 or d1; n1, n2 = V((-d1.y, d1.x)), V((-d2.y, d2.x)); m = (n1 + n2); m = m.normalized() if m.length > 1e-4 else n1; q = w / 2 / max(.45, m.dot(n1)); A_.append(P[i] + m * q); B2_.append(P[i] - m * q)
        va, vb = [bm.verts.new((p.x / 1000, p.y / 1000, 0)) for p in A_], [bm.verts.new((p.x / 1000, p.y / 1000, 0)) for p in B2_]
        for i in range(n if cl_ else n - 1): j = (i + 1) % n; bm.faces.new((vb[i], vb[j], va[j], va[i]))
    bm.transform(M4); return G.obj(name, bm, C_DASH, mat, ROOT, False)
def solid(P, name, mat, M4, k=1.0): return strokes([], 1, name, mat, M4) if not P else flat([[(x * k / 1000, y * k / 1000) for x, y in ccw(P)]], .00002, name, mat, M4, C_DASH, .000005, res=1)
def arc(cx, cy, r, a0, a1, n=20, ry=None): return [(cx + r * math.cos(math.radians(a)), cy + (ry or r) * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]
def on(x, y, lift, turn=0): return fr(x, y, lift) @ Matrix.Rotation(math.radians(turn), 4, "Z")
def knob(x, y, r0, r1, r2, r3, h, ring, name):
    """base ring r0, two-tier dotted grip r1, smooth collar r2, glossy black cap r3; mm"""
    X_ = fr(x, y, 1.6); q = lambda P: [(a / 1000, b / 1000) for a, b in P]; G.lathe(q([(r0 - .1, -2), (r0, -.2), (r0, .7), (r0 - .5, 1.3), (r1 + 1.4, 1.7), (r1 + 1.0, 1.3), (r1 + .9, .2)]), name + "_ring", C_DASH, ring, X_, ROOT, 112, 30, caps=False); G.lathe(q([(r1 - .8, .1), (r1 - .5, .6), (r1 - .6, h * .62)]), name + "_core", C_DASH, M.key_black, X_, ROOT, 96, 30, caps=False)
    nb = 5; z0, z1 = h * .10, h * .60; dz = (z1 - z0) / nb; nk = int(2 * math.pi * r1 / 1.55)
    for j in range(nb): za, zb = z0 + dz * j, z0 + dz * (j + .84); rr = r1 - (r1 - r2) * .30 * (j / nb) ** 2; G.lathe(q([(rr - .55, za), (rr - .08, za + .22), (rr, za + dz * .42), (rr - .08, zb - .22), (rr - .55, zb)]), name + "_grip", C_DASH, M.key_black, X_ @ Matrix.Rotation(math.pi / nk * (j % 2), 4, "Z"), ROOT, nk * 6, 60, knurl=(nk, .00055, (za + .1) / 1000, (zb - .1) / 1000), caps=False)
    rc = r1 - (r1 - r2) * .30; G.lathe(q([(rc - .7, h * .60), (rc - .1, h * .635), (r2 + .5, h * .74), (r2 + .1, h * .92), (r2 - .5, h - .1), (r2 - 1.2, h + .15), (r3 + 1.1, h - .2), (r3 + .45, h - .9), (r3 + .35, h - 1.9)]), name + "_collar", C_DASH, M.key_black, X_, ROOT, 112, 30, caps=False); G.lathe(q([(r3 + .25, h - 2.0), (r3 + .1, h - .95), (r3 - .35, h - .45), (r3 * .72, h + .25), (r3 * .38, h + .62), (0, h + .78)]), name + "_cap", C_DASH, M.piano_in, X_, ROOT, 96, 40, caps=False); return X_
# ---------- openings in the base car, dark floor
OUTL = sym([(0, 162.6), (45, 162.6), (64.5, 152.6), (81, 157.6), (98.6, 165.6), (XO(120), 120), (XO(88), 88), (XO(58), 58), (XO(50), 50), (XO(-20), -20), (XO(-50), -50), (XO(-58) - 1.6, -59.5), (XO(-66) - 7.5, -69.0), (3.6, -94.2), (0, -94.6)]); OUTR = rnd(OUTL, 2.2, 4)
print("NOTE CONSOLE base faces cut", [cut_hole(o, KC_, m1(insv(ccw(OUTL), [1.3] * len(OUTL))), .017, -2) for o in (io, dm)])
plate(insv(ccw(OUTL), [2.2] * len(OUTL)), [], -5.4, -5.0, "CONSOLE_floor", M.dark_void, .1)
# ---------- carbon surround with its four openings, black inset
CLI = sym([(0, 156.8), (41.8, 156.8), (66.5, 148.0), (82, 147.2), (88.6, 141.0), (91.6, 136.6), (89.6, 119.6), (86.6, 116.2), (64, 108.4), (38, 107.2), (0, 107.2)]); INS = sym([(0, 99.0), (20, 98.8), (41, 96.2), (60, 83.6), (60.5, 80.5), (42.9, -69), (40.2, -72.9), (3, -83.6), (0, -83.9)])
WEL = [(60.2, 28.3), (61.9, 31.2), (66.9, 33.4), (72.8, 33.0), (87.6, 26.6), (90.4, 23.4), (90.5, 21.0), (min(83.4, XO(-41) - 2.6), -41.3), (min(81.6, XO(-44) - 4.0), -44.6), (59.6, -53.4), (54.8, -53.1), (50.9, -49.8)]; VK = (79.6, 50.0)
grow = lambda P, d: insv(ccw(P), [-d] * len(P))
plate(OUTR, [rnd(grow(CLI, .80), 3), rnd(grow(INS, .75), 3), rnd(grow(WEL, .60), 2.4), rnd(mirr(grow(WEL, .60)), 2.4), ell(12.9, 12.9, 48, *VK)], -1.4, 1.1, "CONSOLE_trim", M.carbon_panel, .55)
G.sweep([fr(x, y, .25).translation for x, y in OUTR], G.circle(.00045, 8), "CONSOLE_trim_gasket", C_DASH, M.rubber, ROOT, closed=True)
MODE = sym([(0, 87.3), (27.3, 87.3), (34.0, 84.6), (45.9, 80.2), (45.9, 71.4), (43.9, 68.9), (28.9, 64.6), (19.2, 63.8), (14.0, 66.6), (0, 66.6)]); BEZ = sym([(0, 56.8), (12.8, 56.8), (22.7, 41.6), (15.6, 8.4), (13.0, 6.2), (0, 6.0)]); MMI = sym([(0, .6), (22, .4), (40.6, -7), (44.2, -11.6), (44.4, -26), (43.1, -41.2), (37.2, -48.6), (21.4, -54.0), (0, -54.4)]); RET = sym([(0, -59.2), (20, -58.0), (34.6, -56.2), (36.6, -59), (33.4, -68.2), (29.4, -71.6), (18.8, -74.4), (14.6, -72.4), (5, -75.6), (0, -75.6)]); SCR = [(-45.7, 40.4), (45.7, 40.4)]
plate(rnd(INS, 2.6), [rnd(grow(MODE, .80), 1.2), rnd(BEZ, 1.6), rnd(grow(MMI, .85), 2.0), rnd(grow(RET, .80), 1.4)] + [ell(5.4, 5.4, 40, *p) for p in SCR], -1.2, 1.9, "CONSOLE_inset", M.panel_gloss, .7)
# the bevels of that plate and of its cut-outs are a third of a pixel wide: mirror-smooth they twinkled as white dots at the corners of the keys. They get a satin edge, the face stays gloss
io_ = bpy.data.objects["CONSOLE_inset"]; ap_ = (io_.matrix_local.to_3x3().inverted() @ (fr(0, 12).to_3x3() @ V((0, 0, 1)))).normalized(); io_.data.materials.append(M.panel_edge); ne_ = 0
for p in io_.data.polygons:
    if p.normal.dot(ap_) < .984: p.material_index = 1; ne_ += 1
mi_ = {}
for p in io_.data.polygons: [mi_.setdefault(k_, set()).add(p.material_index) for k_ in p.edge_keys]
for e_ in io_.data.edges:
    if len(mi_.get(e_.key, ())) > 1: e_.use_edge_sharp = True      # else the gloss face takes on the slant of its bevel and still twinkles along the rim
print("NOTE WHEEL panel edge faces", ne_, "of", len(io_.data.polygons))
for x, y in SCR: X_ = fr(x, y); G.lathe([(a / 1000, b / 1000) for a, b in ((5.5, 1.3), (5.0, 1.0), (4.0, -1.6), (3.9, -3.2))], "CONSOLE_screw_well", C_DASH, M.satin, X_, ROOT, 48, 60, caps=False); G.lathe([(a / 1000, b / 1000) for a, b in ((3.45, -3.2), (3.5, -1.5), (3.3, -1.05), (2.95, -.85))], "CONSOLE_screw", C_DASH, M.screw_blk, X_, ROOT, 48, 35, caps=False); ST6 = [((1.42 + .26 * math.cos(6 * a)) / 1000 * math.cos(a), (1.42 + .26 * math.cos(6 * a)) / 1000 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 61)[:-1]]; XS = X_ @ Matrix.Rotation(rng_.random() * 2, 4, "Z"); flat([[(p[0] / 1000, p[1] / 1000) for p in ell(3.0, 3.0, 48)], list(reversed(ST6))], .00025, "CONSOLE_screw", M.screw_blk, XS @ Matrix.Translation((0, 0, -.00110)), C_DASH, .00010, res=2); loft([(ST6, -.0011), (ST6, -.0026)], "CONSOLE_screw_torx", M.dark_void, XS, C_DASH, cap1=True, angle=25)
# ---------- drive modes: one moulded bar in three pieces
flt = lambda nx, ny: 2.6 if ny > .5 else 1.9 if ny < -.5 else 1.5
g_ = .35; mid_ = [(-33.6, 84.6), (-27.3, 87.0), (27.3, 87.0), (33.6, 84.6), (28.4, 64.9), (19.3, 64.1), (14.1, 66.9), (-14.1, 66.9), (-19.3, 64.1), (-28.4, 64.9)]; bar_ = cap(mid_, 4.6, flt, "CONSOLE_mode_bar", M.key_black)[0]
for s in (-1, 1): cap([(s * x, y) for x, y in ((34.5, 84.1), (45.6, 80.0), (45.6, 71.5), (43.7, 69.1), (29.3, 65.0))], 4.6, flt, "CONSOLE_mode_tip", M.key_black); T_ = on(s * 39.3, 74.7, 4.55); strokes([[(-s * 2.2, 2.6), (s * .9, 2.6), (s * .9, -1.0), (-s * .7, -2.2)]], .62, "CONSOLE_icon", M.legend, T_); solid([(-s * 2.5, -2.4), (-s * .1, -3.6), (-s * .3, -.9)], "CONSOLE_icon", M.legend, T_)
for s_, x, y, w_ in (("STRADA", -20.2, 76.4, 16.4), ("SPORT", 0, 81.2, 12.2), ("CORSA", 20.2, 76.4, 13.4), ("EGO", 0, 72.0, 8.8)): leg(s_, x, y, 3.5, w_, bar_, lift=4.6)
# ---------- engine start: black button under a lacquered metal lid. one shallow dome; out of its middle grows a tongue that gets thicker towards the free end,
# with a ridge down each side, a facet from ridge to rim, a bevel all round, a window with a chamfered lip and a rolled finger edge (measured from the museum photo and two product photos)
def inpoly(P, X, Y):
    c = np.zeros(X.shape, bool)
    for (ax, ay), (bx, by) in zip(P, P[1:] + P[:1]): c ^= ((ay > Y) != (by > Y)) & (X < (bx - ax) * (Y - ay) / ((by - ay) if abs(by - ay) > 1e-12 else 1e-12) + ax)
    return c
def edist(P, X, Y):
    d = np.full(X.shape, 1e9)
    for (ax, ay), (bx, by) in zip(P, P[1:] + P[:1]): ex, ey = bx - ax, by - ay; t = np.clip(((X - ax) * ex + (Y - ay) * ey) / max(ex * ex + ey * ey, 1e-12), 0, 1); d = np.minimum(d, np.hypot(X - ax - t * ex, Y - ay - t * ey))
    return d
def dens(P, st):
    out = []
    for a, b in zip(P, P[1:] + P[:1]): n = max(1, int(math.ceil(math.dist(a, b) / st))); out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    return out
def smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k / 4
sstep = lambda t: (lambda q: q * q * (3 - 2 * q))(np.clip(t, 0, 1))
def field(outer, holes, zf, step, name, mat, M4=None, parent=None, e=.03):
    """surface z = zf(x, y) in mm over a polygon with holes; its shading normals come from the function itself, so highlights stay clean"""
    from mathutils.geometry import delaunay_2d_cdt
    BL = [dens(ccw(outer), step)] + [dens(ccw(h), step) for h in holes]; pts, ed = [], []
    for L_ in BL: n0 = len(pts); pts += L_; ed += [(n0 + k, n0 + (k + 1) % len(L_)) for k in range(len(L_))]
    q = np.array(BL[0]); gx, gy = np.meshgrid(np.arange(q[:, 0].min(), q[:, 0].max(), step), np.arange(q[:, 1].min(), q[:, 1].max(), step * .866)); gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * step / 2; gx, gy = gx.ravel(), gy.ravel(); ok = inpoly(BL[0], gx, gy) & (edist(BL[0], gx, gy) > step * .5)
    for h in BL[1:]: ok &= ~inpoly(h, gx, gy) & (edist(h, gx, gy) > step * .5)
    pts += list(zip(gx[ok].tolist(), gy[ok].tolist())); r = delaunay_2d_cdt([V(p) for p in pts], ed, [], 0, 1e-7); Q = np.array([v[:] for v in r[0]]); c = np.array([Q[list(f)].mean(0) for f in r[2]]); keep = inpoly(BL[0], c[:, 0], c[:, 1])
    for h in BL[1:]: keep &= ~inpoly(h, c[:, 0], c[:, 1])
    x, y = Q[:, 0], Q[:, 1]; Z = zf(x, y); M4 = M4 or KC_; N = np.stack([(zf(x - e, y) - zf(x + e, y)) / (2 * e), (zf(x, y - e) - zf(x, y + e)) / (2 * e), np.ones(len(Q))], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); vs = [bm.verts.new((a / 1000, b / 1000, z / 1000)) for a, b, z in zip(x.tolist(), y.tolist(), Z.tolist())]
    for f, k in zip(r[2], keep):
        if k:
            for lp in bm.faces.new([vs[i] for i in f]).loops: lp[uvl].uv = (lp.vert.co.x, lp.vert.co.y)
    bm.transform(M4); o = G.obj(name, bm, C_DASH, mat, parent or ROOT, True, 180); o.data.normals_split_custom_set_from_vertices((N @ np.array(M4.to_3x3()).T).tolist()); return o, BL
def shell(P, rings, name, mat, angle=32, M4=None, parent=None):
    """walls hanging from a closed outline: rings = (inset mm, height per point)"""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); R_ = [[bm.verts.new((x / 1000, y / 1000, float(z) / 1000)) for (x, y), z in zip(insv(P, [d] * len(P)) if d else P, np.broadcast_to(zz, (len(P),)))] for d, zz in rings]; n = len(P)
    for a, b in zip(R_, R_[1:]):
        for k in range(n): bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    for f in bm.faces:
        for lp in f.loops: lp[uvl].uv = (lp.vert.co.x, lp.vert.co.y)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.transform(M4 or KC_); return G.obj(name, bm, C_DASH, mat, parent or ROOT, True, angle)
LID = sym([(0, 54.6), (12.2, 54.6), (20.0, 41.5), (16.2, 22.9), (10.9, 20.5), (9.5, 19.6), (0, 19.4)]); WI = rnd([(-6.7, 30.0), (6.7, 30.0), (5.1, 23.3), (-5.1, 23.3)], .75, 4)
EDG = []
for (ax, ay), (bx, by) in zip(LID, LID[1:] + LID[:1]):
    l_ = math.dist((ax, ay), (bx, by)); my = (ay + by) / 2; EDG.append((ax, ay, -(by - ay) / l_, (bx - ax) / l_, *((5.3, .84, .34) if my > 25 else (7.3, 1.15, .38) if my > 21 else (8.3, 1.5, .5) if my > 19.7 else (9.8, 1.9, .9))))
def zlid(x, y):
    t = 41 - y; T = 8.3 + .155 * (t + np.sqrt(t * t + 2.0)) / 2 - .0017 * x * x - .0006 * (y - 38) ** 2; u = np.clip(t, 0, 30); F_ = T - (.08 + .0285 * u) * (np.abs(x) - (14.2 - .214 * u)); z = smin(T, F_, .20)
    for ax, ay, nx, ny, z0, s_, k_ in EDG: z = smin(z, z0 + (.085 * np.clip(41.5 - y, 0, 19) if z0 == 5.3 else 0) + s_ * (nx * (x - ax) + ny * (y - ay)), k_)
    dw = edist(WI, x, y); return smin(z, z - 1.05 + .95 * dw, .20)
o_, BL_ = field(rnd(LID, 1.0, 5), [WI], zlid, .23, "CONSOLE_start_cover", M.start_red); b0, b1_c = BL_; z0_, z1_ = zlid(*np.array(b0).T), zlid(*np.array(b1_c).T); zl_ = 2.3 + 3.5 * sstep((22.7 - np.array(b0)[:, 1]) / 2.2)
shell(b0, [(0, z0_), (0, z0_ - .30), (0, zl_ + .8), (.2, zl_ + .25), (.7, zl_), (1.8, zl_ + .3)], "CONSOLE_start_cover_edge", M.start_red); shell(b1_c, [(0, z1_), (0, z1_ - .3), (0, z1_ - 1.75), (-.25, z1_ - 1.95), (-1.6, z1_ - 1.85)], "CONSOLE_start_cover_window", M.start_red)
# frame, scooped thumb recess with its two steps, button with the real legend
rim = rnd(grow(BEZ, .9), 1.8); loft([(m1(rim), .0010), (m1(rim), .0026), (m1(insv(rim, [.5] * len(rim))), .0032), (m1(insv(rim, [1.9] * len(rim))), .0031), (m1(insv(rim, [2.2] * len(rim))), .0016), (m1(insv(rim, [2.3] * len(rim))), .0004)], "CONSOLE_start_bezel", M.frame_metal, KC_, C_DASH, cap1=False, angle=30); BI_ = insv(rim, [2.25] * len(rim))
Kc_ = KC_ @ Matrix.Translation((0, .037, 0)) @ Matrix.Diagonal((.962, .962, 1, 1)) @ Matrix.Translation((0, -.037, 0)) @ KC_.inverted()      # the lid clears its frame by 2 mm all round: a dark gap one can see
for o_ in [o for o in bpy.data.objects if o.name.startswith("CONSOLE_start_cover")]: o_.data.transform(o_.matrix_local.inverted() @ Kc_ @ o_.matrix_local); o_.data.update()
HX_ = KC_ @ Matrix.Translation((0, .0551, .0050)) @ Matrix.Rotation(math.pi / 2, 4, "Y"); TB_ = lambda a, b, r: [(0, a), (r - .0003, a), (r, a + .0003), (r, b - .0003), (r - .0003, b), (0, b)]      # hinge along the far edge: two barrels on the frame, one on the lid, a steel pin through all three
for a_, b_, m_ in ((-.0098, -.0040, M.frame_metal), (-.0034, .0034, M.start_red), (.0040, .0098, M.frame_metal)): G.lathe(TB_(a_, b_, .0021), "CONSOLE_start_hinge_barrel", C_DASH, m_, HX_, ROOT, 28, 35)
G.lathe(TB_(-.0117, .0117, .0011), "CONSOLE_start_hinge_axle", C_DASH, M.steel, HX_, ROOT, 20, 35)
field(BI_, [], lambda x, y: 1.7 - 5.9 * sstep((y - 7.6) / 12) * sstep(edist(BI_, x, y) / 4.2), .8, "CONSOLE_start_scoop", M.key_black)
G.lathe([(a / 1000, b / 1000) for a, b in ((0, -11.4), (1.5, -11.4), (1.8, -11.1), (1.8, 11.1), (1.5, 11.4), (0, 11.4))], "CONSOLE_start_hinge", C_DASH, M.key_black, KC_ @ Matrix.Translation((0, .0190, .0013)) @ Matrix.Rotation(math.pi / 2, 4, "Y"), ROOT, 28, 35); G.lathe([(a / 1000, b / 1000) for a, b in ((0, -12.3), (.75, -12.3), (.75, 12.3), (0, 12.3))], "CONSOLE_start_hinge_pin", C_DASH, M.steel, KC_ @ Matrix.Translation((0, .0190, .0013)) @ Matrix.Rotation(math.pi / 2, 4, "Y"), ROOT, 18, 35)
cap([(-8.4, 16.6), (8.4, 16.6), (7.0, 14.0), (-7.0, 14.0)], -.7, .5, "CONSOLE_start_ledge", M.chip, r=.4, z0=-4.5, dish=0)
sb_ = cap(sym([(0, 41), (12.0, 41), (13.0, 30), (10.6, 22.0), (0, 21.8)]), 4.6, 1.1, "CONSOLE_start_button", M.key_black, z0=-3.8, dish=.2)[0]; [leg(s_, 0, y, h, w_, sb_, lift=4.6, mat=M.legend_dim) for s_, y, h, w_ in (("START", 34.0, 2.9, 8.8), ("ENGINE", 30.6, 1.5, 7.2), ("STOP", 27.4, 2.9, 8.2))]
# ---------- MMI: four quadrants round the rotary
C0 = (0, -26.6); RQ = 23.6
def quadrant(sx, sy):
    base = [(5.6, .3), (22, .1), (40.4, -7.2), (43.8, -11.8), (44.0, -25.0)] if sy > 0 else [(44.0, -28.2), (42.7, -41.0), (36.9, -48.2), (21.3, -53.7), (5.6, -54.0)]; notch = [(1.0, -4.4)] if sy > 0 else [(1.0, -49.2)]; y0 = -25.0 if sy > 0 else -28.2; a0 = math.degrees(math.asin((y0 - C0[1]) / RQ)); a1 = 84 if sy > 0 else -84; ar = arc(*C0, RQ, a0, a1, 16); P = (notch if sy > 0 else []) + base + ar if sy > 0 else base + notch + list(reversed(ar)); return [(sx * x, y) for x, y in P]
for sx in (-1, 1):
    for sy in (-1, 1):
        o, M4, c = cap(quadrant(sx, sy), 3.6, lambda nx, ny: 1.0, "CONSOLE_mmi_key", M.key_black, r=.9, dish=0)
        ch = (sx * 29.2, -7.4 if sy > 0 else -46.6); tn = (-27.5 if sx > 0 else 27.5) * sy; cap([(-7.3, -2.0), (4.6, -2.0), (7.3, .2), (6.2, 2.0), (-5.6, 2.0), (-7.3, .4)] if sx * sy > 0 else [(7.3, -2.0), (-4.6, -2.0), (-7.3, .2), (-6.2, 2.0), (5.6, 2.0), (7.3, .4)], .9, .5, "CONSOLE_chip", M.chip, on(ch[0], ch[1], 3.5, tn), r=.5, z0=-.6, dish=0)
        px_ = (sx * 40.0, -19.2 if sy > 0 else -34.4); W4 = on(*px_, 3.6, -3 * sx * sy); flat([m1(G.rrect(6.6, 9.4, 1.1, 4))], .00004, "CONSOLE_pocket", M.dark_void, W4, C_DASH, .00001, res=1); cap([(-2.8, -4.2), (2.8, -4.2), (2.8, 4.2), (-2.8, 4.2)], 1.0, lambda nx, ny: .8, "CONSOLE_pocket_pad", M.key_black, W4, r=.7, z0=-.3, dish=-.1)
        q = 1.7; gy = -14.9 if sy > 0 else -38.3; strokes([[(-sx * q, sy * q), (sx * q, sy * q), (sx * q, -sy * q)] if True else []], .55, "CONSOLE_icon", M.legend, on(sx * 33.2, gy, 3.65))
    G.box((.0185, .0017, .0040), "CONSOLE_mmi_bar", C_DASH, M.key_black, fr(sx * 34.2, -26.6, 3.2), ROOT, .0007, 3)
plate(rnd(MMI, 2.0), [ell(17.5, 17.5, 48, *C0)], -2.2, -.6, "CONSOLE_mmi_floor", M.key_black, .2); knob(*C0, 22.3, 19.0, 16.9, 12.4, 16.0, M.satin_alu, "CONSOLE_mmi")
# ---------- return row
fr_ = lambda nx, ny: 1.3 if ny > .5 else 1.9
cap([(-19.5, -59.3), (0, -60.5), (19.5, -59.3), (14.1, -72.0), (4.8, -75.2), (-4.8, -75.2), (-14.1, -72.0)], 4.2, fr_, "CONSOLE_return", M.key_black); leg("RETURN", 0, -67.2, 3.1, 16.0, bpy.data.objects["CONSOLE_return"], lift=4.2)
for s in (-1, 1): cap([(s * x, y) for x, y in ((20.5, -58.6), (34.4, -56.6), (36.1, -59.2), (33.1, -67.9), (29.2, -71.2), (18.9, -74.0), (15.0, -71.8))], 4.2, fr_, "CONSOLE_return_tip", M.key_black); strokes([[(-s * .9, 1.7), (s * .9, 0), (-s * .9, -1.7)]], .62, "CONSOLE_icon", M.legend, on(s * 27.6, -66.0, 4.15))
# ---------- menu keys, four a side in two pairs, each with its status chip
KQ = [[(62.0, 27.4), (64.9, 30.3), (70.0, 31.0), (77.8, 28.9), (89.0, 23.4), (87.4, 10.3), (61.2, 11.1)], [(61.0, 10.2), (87.3, 9.4), (85.5, -7.4), (63.8, -7.7), (58.8, -5.2)], [(57.9, -14.0), (63.6, -10.3), (85.0, -12.4), (82.8, -28.6), (56.0, -28.7)], [(55.9, -29.6), (82.7, -29.5), (81.4, -41.4), (60.2, -50.5), (53.2, -49.6)]]
WLIM = lambda y: float(np.interp(y, [WEL[7][1], WEL[6][1]], [WEL[7][0], WEL[6][0]])) - 1.6; XK = lambda y: 53.4 + (y + 48) * .1158      # one straight line down each side, three equal gaps of 1.3 mm between parallel edges; only the outer ends of the row keep their shape
KQ = [[(XK(27.4), 27.4), (64.9, 30.3), (70.0, 31.0), (77.8, 28.9), (min(89.0, WLIM(21) + .1), 23.4), (WLIM(11.25), 11.25), (XK(11.25), 11.25)], *[[(XK(a), a), (WLIM(a), a), (WLIM(b), b), (XK(b), b)] for a, b in ((9.95, -8.55), (-9.85, -28.35))], [(XK(-29.65), -29.65), (WLIM(-29.65), -29.65), (WLIM(-41.0), -41.0), (60.2, -50.2), (XK(-49.4), -49.4)]]
TXY, CXY = [(76.0, 20.6), (74.4, .7), (71.6, -19.1), (68.6, -37.6)], [(64.7, 19.4), (62.9, 2.2), (59.9, -20.6), (58.0, -38.0)]
for s, names in ((-1, ("NAV", "INFO", "CAR", "SETUP")), (1, ("RADIO", "MEDIA", "NAME", "TEL"))):
    W_l = [(s * x, y) for x, y in WEL]; plate(rnd(W_l, 2.4), [], -3.6, -3.0, "CONSOLE_well", M.dark_void, .1); w_ = rnd(W_l, 2.4); rib = [(s * 60.0, -9.2), (s * 86.6, -9.4), (s * 85.9, -11.0), (s * 63.4, -9.0)]
    plate(rnd(grow(W_l, .1), 2.5), [rnd(insv(ccw(W_l), [.9] * len(W_l)), 1.8)], -3.4, 1.9, "CONSOLE_well_rim", M.key_black, .4)
    for P, nm, t_, c_ in zip(KQ, names, TXY, CXY):
        o, M4, cc = cap([(s * x, y) for x, y in P], 5.4, 1.35, "CONSOLE_key_" + nm, M.key_black, r=.9, dish=.2); X_ = lambda p, l: M4 @ Matrix.Translation(((s * p[0] - cc[0]) / 1000, (p[1] - cc[1]) / 1000, l / 1000))
        leg(nm, 0, 0, 3.5, dict(NAV=9.4, INFO=10.0, CAR=10.2, SETUP=13.8, RADIO=11.0, MEDIA=11.8, NAME=11.2, TEL=7.4)[nm], o, "CONSOLE_txt_" + nm, M4=X_(t_, 5.3)); lean = 5.5 * s; cap([(-1.35, -2.9), (0, -4.1), (1.35, -2.9), (1.35, 2.9), (0, 4.1), (-1.35, 2.9)], .45, .3, "CONSOLE_chip", M.chip_red if nm == "CAR" else M.chip, X_(c_, 5.05) @ Matrix.Rotation(math.radians(-lean), 4, "Z"), r=.3, z0=-.5, dish=0)
# ---------- volume
knob(*VK, 12.6, 10.9, 9.7, 7.1, 10.5, M.key_black, "CONSOLE_vol"); strokes([arc(-3.4, 1.9, 1.35, 128, 412, 22), [(-3.4, 2.3), (-3.4, 4.0)]], .48, "CONSOLE_icon", M.legend, on(VK[0] - 1.0, 68.6, 1.15)); strokes([[(-1.6, -1.6), (4.2, -1.6), (4.2, 1.5), (-1.6, -1.6)]], .5, "CONSOLE_icon", M.legend, on(VK[0] - 1.0, 68.6, 1.15))
# ---------- climate block
plate(rnd(CLI, 3), [], -3.0, .9, "CONSOLE_climate_pod", M.key_black, .6); body = sym([(0, 154.9), (41.2, 154.9), (65.8, 146.2), (66.5, 111.6), (37.6, 109.0), (0, 109.0)]); plate(rnd(body, 2), [], .4, 1.7, "CONSOLE_climate_body", M.key_black, .6)
KC4 = dict(outT=[(45.4, 150.2), (54.6, 149.0), (66.6, 144.8), (65.0, 131.1), (45.7, 133.6)], outB=[(65.0, 129.7), (45.8, 130.2), (42.6, 114.6), (64.6, 114.1)], inT=[(43.6, 150.8), (40.2, 153.5), (20.5, 154.6), (8.6, 150.4), (14.4, 145.0), (18.3, 139.0), (19.6, 134.1), (44.0, 135.6)], inB=[(43.2, 130.2), (19.6, 130.9), (17.8, 123.2), (8.8, 117.0), (16.2, 111.5), (28.6, 110.7), (39.6, 118.0)])
for s in (-1, 1):
    for nm, P in KC4.items(): cap([(s * x, y) for x, y in P], 5.2, lambda nx, ny, nm=nm: 1.8 if (ny > .5) == nm.endswith("T") and abs(ny) > .5 else .9, "CONSOLE_climate_key", M.key_black, dish=.3)
    for y, dy in ((142.6, 1), (125.0, -1)): FM = on(s * 38.6, y, 4.9, -4 * s * dy); G.box((.0068, .0088, .0024), "CONSOLE_climate_seat", C_DASH, M.dark_void, FM @ Matrix.Translation((0, 0, -.0010)), ROOT, .0008, 2); cap([(-2.7, -3.7), (2.7, -3.7), (2.7, 3.7), (-2.7, 3.7)], 1.9, lambda nx, ny: 1.1 if abs(nx) > .5 else .6, "CONSOLE_climate_flap", M.frame_matt, FM, r=.5, z0=-1.0, dish=0)
    for (x, y), t in (((53.0, 146.6), -8), ((50.4, 116.6), 2), ((26.0, 152.6), -2), ((25.0, 112.6), 2)): cap([(-3.3, -.2), (-2.4, 1.1), (2.4, 1.1), (3.3, -.2), (2.2, -1.1), (-2.2, -1.1)], .4, .3, "CONSOLE_chip", M.chip, on(s * x, y, 4.9, t * s), r=.3, z0=-.5, dish=0)
    G.sweep([fr(s * x, y, z).translation for x, y, z in ((58.6, 131.2, 5.6), (55, 131.9, 6.2), (39, 133.6, 6.6), (24, 132.4, 6.2), (19, 131.9, 5.4))], G.rrect(.0019, .0026, .0007, 3), "CONSOLE_climate_bar", C_DASH, M.key_black, ROOT, up=KC_.to_3x3() @ V((0, 0, 1)), angle=40)
    gf = [(s * x, y) for x, y in ((67.6, 144.8), (80.4, 144.9), (86.6, 140.0), (88.6, 135.8), (86.9, 120.6), (84.0, 117.8), (67.6, 112.8))]; SL_ = [(x, 140.4 - 3.62 * k, L_) for k, (x, L_) in enumerate(((74.3, 9.6), (76.3, 13.6), (76.8, 14.4), (76.6, 14.6), (76.0, 14.2), (75.2, 13.0), (73.6, 9.0)))]; sl_ = [rnd([(s * x + a, y + b) for a, b in ((-L_ / 2, 0), (-L_ / 2 + 1.1, 1.1), (L_ / 2 - 1.1, 1.1), (L_ / 2, 0), (L_ / 2 - 1.1, -1.1), (-L_ / 2 + 1.1, -1.1))], .35, 2) for x, y, L_ in SL_]; plate(rnd(gf, 1.6), sl_, .2, 2.0, "CONSOLE_grille", M.key_black, .3); plate(rnd(insv(ccw(gf), [1.0] * len(gf)), 1.2), [], .92, 1.0, "CONSOLE_grille_dark", M.dark_void, .02)
knob(0, 131.6, 18.0, 15.9, 13.7, 10.2, 16.5, M.key_black, "CONSOLE_climate")
IK = 5.12; CK_ = [o for o in C_DASH.objects if o.name.startswith("CONSOLE_climate_key")]; leg("AUTO", -54.6, 139.4, 2.9, 12.6, CK_, lift=IK); leg("AC", 54.8, 139.2, 2.9, 4.9, CK_, lift=IK); leg("OFF", -25.4, 139.4, 2.2, 6.0, CK_, lift=IK)
strokes([[(r_ * math.cos(math.radians(a + t)), r_ * math.sin(math.radians(a + t))) for r_, t in ((.35, 0), (1.5, 26), (2.55, 34), (3.0, 12), (2.7, -12), (1.7, -16), (.35, 0))] for a in (0, 90, 180, 270)], .40, "CONSOLE_icon", M.legend, on(-25.6, 145.6, IK))      # fan
strokes([arc(.4, 0, 3.6, 205, 510, 26, 1.9)], .55, "CONSOLE_icon", M.legend, on(-53.4, 123.2, IK)); solid([(-4.6, .2), (-1.4, 1.0), (-2.7, -2.4)], "CONSOLE_icon", M.legend, on(-53.4, 123.2, IK) @ Matrix.Translation((.0002, -.0009, 0)))      # recirculation
for s in (-1, 1): T_ = on(s * 25.6, 122.0, IK); strokes([[(s * q[0], q[1]) for q in L_] for L_ in ([(2.6, 3.4), (1.9, 1.2), (1.6, -.9), (-2.6, -1.2)], *[[(-2.2 + 1.5 * k, -3.6), (-2.7 + 1.5 * k, -2.8), (-1.9 + 1.5 * k, -1.9), (-2.4 + 1.5 * k, 1.0)] for k in range(3)])], .42, "CONSOLE_icon", M.legend, T_); strokes([arc(s * 2.75, 4.3, .55, 0, 360, 11)], .4, "CONSOLE_icon", M.legend, T_)      # seat heating, mirrored
T_ = on(27.2, 144.0, IK); strokes([[(3.0, 2.0), (2.5, -.4), (2.0, -1.5), (-.6, -1.5), (-1.3, -3.2)], arc(3.3, 3.5, .75, 0, 360, 12)], .5, "CONSOLE_icon", M.legend, T_); [solid([(a - .7, b), (a, b + .75), (a + .7, b), (a, b - .75)], "CONSOLE_icon", M.legend, T_) for a, b in ((-1.0, 3.4), (-2.9, 1.7), (.1, 1.2))]      # air distribution
strokes([[(-3.0, 1.6), (-1.6, 2.5), (0, 2.8), (1.6, 2.5), (3.0, 1.6), (2.2, -1.4), (-2.2, -1.4), (-3.0, 1.6)], *[[(-1.3 + 1.3 * k, -2.9), (-1.7 + 1.3 * k, -1.7), (-.9 + 1.3 * k, -.4), (-1.3 + 1.3 * k, 1.3)] for k in range(3)]], .42, "CONSOLE_icon", M.legend, on(53.6, 123.4, IK))      # windscreen
# ---------- seven toggles: gloss frame with ribs, curved rockers with a black insert between two fixed side pieces, icon tiles in front
for o in (io, dm): cut_hole(o, KC_, [(-.0968, .1638), (.0968, .1638), (.0968, .1950), (-.0968, .1950)], .019, -2)
SD = lambda x: KC_ @ Matrix.Translation((x / 1000, 0, 0)) @ side; TP = 26.2; bay = lambda k: (k - 3) * TP
def prism(P, x, w, name, mat, bevel=.6): return flat([m1(ccw(P))], w / 2000, name, mat, SD(x), C_DASH, bevel / 1000, res=3)
prism([(164.0, -12), (164.0, 1.5), (165.0, 2.3), (176.2, 4.4), (176.6, .4), (197.0, .4), (201.5, -13)], 0, 193.0, "TOGGLE_frame", M.piano_soft, .5); plate(sym([(0, 164.4), (97.2, 164.4), (96.9, 164.2), (80.9, 157.9), (64.5, 152.95), (45.1, 162.95), (0, 162.95)]), [], -2.4, .55, "TOGGLE_apron", M.satin, .3)
for k in range(8): rb_ = prism([(164.5, -2), (164.5, 3.0), (165.8, 4.6), (183.2, 13.9), (187.4, 14.7), (192.4, 13.2), (197.4, 7.0), (201.0, -3), (201.0, -11)], (k - 3.5) * TP, 5.2 if 0 < k < 7 else 6.6, "TOGGLE_rib", M.toggle_rib, 1.0); rb_["wear"], rb_["gloss"], rb_["tone"] = (0.0, .4, 1.0, 0.0, 0.0, 1.0, .3, 0.0)[k], (.85, 1.8, 1.2, .8, 2.0, 1.4, .9, 1.6)[k], 1.0
WF = [(176.7, -.6), (176.9, 3.4), (178.0, 7.2), (180.4, 10.3), (184.2, 12.2), (188.6, 12.5), (193.0, 11.2), (196.0, 8.4)]; WS = [(p.x, p.y) for p in G.spline([V((y, z, 0)) for y, z in WF], .35)]
def insert(x, w, tilt):
    """black pad let into the rocker: follows its curve, rounded front end, standing .35 mm proud"""
    P = [p for p in WS if p[0] > 179.0 and p[1] > 8.8]; s = [0.0]
    for a, b in zip(P, P[1:]): s.append(s[-1] + math.dist(a, b))
    r = 2.6; bm = bmesh.new(); rows = []
    for i, p in enumerate(P):
        a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]; t = (b[0] - a[0], b[1] - a[1]); l = math.hypot(*t); ny, nz = -t[1] / l, t[0] / l; h = (w / 2 - 1.1 * max(0.0, 1 - s[i] / 11.0)) - r + math.sqrt(max(0.0, r * r - max(0.0, r - s[i]) ** 2)); rows.append([bm.verts.new(((x + sx * h * f) / 1000, (p[0] + ny * z) / 1000, (p[1] + nz * z) / 1000)) for sx, f, z in ((-1, 1, -.4), (-1, 1, .12), (-1, .95, .34), (0, 0, .40), (1, .95, .34), (1, 1, .12), (1, 1, -.4))])
    for a, b in zip(rows, rows[1:]):
        for j in range(6): bm.faces.new((a[j], a[j + 1], b[j + 1], b[j]))
    bm.faces.new(rows[0]); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.transform(tilt); return G.obj("TOGGLE_insert", bm, C_DASH, M.toggle_pad, ROOT, True, 35)
for k in range(7):
    x = bay(k); a_ = math.radians((-1.2, .9, -.3, 1.5, -.9, .4, 1.1)[k]); b_ = math.radians((.7, -1.1, .3, -.5, 1.2, -.8, .5)[k]); use_ = dict(wear=(0, 1, 0, .15, 1, 0, .5)[k], gloss=(1.0, 1.25, .78, 1.12, 1.25, .75, .92)[k], tone=(1.0, .74, 1.10, .88, .66, 1.12, .82)[k]); PV = Matrix.Translation((x / 1000, .188, .001)); TLT = KC_ @ PV @ Matrix.Rotation(a_, 4, "X") @ Matrix.Rotation(b_, 4, "Y") @ PV.inverted(); body_ = WS + [(196.0, -1.0), (176.7, -1.0)]
    o = flat([m1(ccw(body_))], .0086, "TOGGLE_rocker", M.toggle_alu, TLT @ Matrix.Translation((x / 1000, 0, 0)) @ side, C_DASH, .0007, res=3); q_ = insert(x, 12.6, TLT); [o_.__setitem__(a, float(v)) for o_ in (o, q_) for a, v in use_.items()]
    for s in (-1, 1):
        n0_ = set(bpy.data.objects.keys()); prism([(y, z - .55) for y, z in body_], x + s * 9.85, 1.3, "TOGGLE_cheek", M.toggle_alu, .3)
        for nm_ in set(bpy.data.objects.keys()) - n0_: [bpy.data.objects[nm_].__setitem__(a, float(v) ** (2 if a == "tone" else 1) * ((.90 if s < 0 else 1.15) if a == "gloss" and k % 2 else 1.0)) for a, v in use_.items()]
    TM = KC_ @ Matrix.Translation((x / 1000, .1703, .0031)) @ Matrix.Rotation(math.radians(11), 4, "X"); tl = cap([(-9.6, 4.9), (9.6, 4.9), (9.6, -.3), (5.7, -4.9), (-5.7, -4.9), (-9.6, -.3)], 1.7, lambda nx, ny: .9, "TOGGLE_tile", M.key_black, TM, r=.6, z0=-1.2, dish=.15)[0]; IM_ = TM @ Matrix.Translation((0, 0, .00175)); c0_ = cen_([(-9.6, 4.9), (9.6, 4.9), (9.6, -.3), (5.7, -4.9), (-5.7, -4.9), (-9.6, -.3)]); IM_ = IM_ @ Matrix.Translation((0, (-.2 - c0_[1]) / 1000, 0)); w = .55; ic = []
    if k in (0, 6): s = 1 if k == 0 else -1; ic.append(strokes([[(-3.3 * s, -2.5), (3.1 * s, -2.5), (3.1 * s, 2.6), (-.4 * s, 2.6), (-3.3 * s, -.1), (-3.3 * s, -2.5)], [(-3.0 * s, -.2), (3.0 * s, -.2)]], .62, "TOGGLE_icon", M.legend, IM_))
    elif k == 1: ic.append(strokes([[(-4.7, .3), (-4.4, 1.2), (-2.4, 1.7), (-.8, 3.0), (2.2, 3.0), (4.3, 1.7), (4.8, .5), (3.6, .1), (-3.4, .1), (-4.7, .3)]], w, "TOGGLE_icon", M.legend, IM_)); ic += [solid([(-2.6, -1.0), (-1.4, -2.0), (-3.8, -2.0)], "TOGGLE_icon", M.legend, IM_), solid([(-2.6, -3.7), (-3.8, -2.7), (-1.4, -2.7)], "TOGGLE_icon", M.legend, IM_)]
    elif k in (2, 4, 5):
        ic.append(leg("ON" if k == 4 else "OFF", 0, -2.2, 2.4, 4.6 if k == 4 else 6.6, None, "TOGGLE_txt", M4=IM_, lift=0))
        if k == 2: ic.append(leg("ESC", 0, 1.6, 2.4, 6.6, None, "TOGGLE_txt", M4=IM_, lift=0))
        elif k == 4: ic.append(leg("P", -2.2, 1.6, 2.6, 2.1, None, "TOGGLE_txt", M4=IM_, lift=0)); ic.append(strokes([arc(-1.2, 1.5, 1.4, -38, 38, 7), arc(-1.2, 1.5, 2.3, -38, 38, 8)], .42, "TOGGLE_icon", M.legend, IM_)); ic.append(solid([(1.7, .3), (3.7, .3), (2.7, 3.0)], "TOGGLE_icon", M.legend, IM_))
        else: ic.append(strokes([arc(0, 1.7, 1.9, 118, 420, 22)], .45, "TOGGLE_icon", M.legend, IM_)); ic.append(leg("A", 0, 1.65, 1.8, 1.7, None, "TOGGLE_txt", M4=IM_, lift=0)); ic.append(solid([(-1.7, 3.0), (-.3, 3.2), (-1.3, 4.1)], "TOGGLE_icon", M.legend, IM_))
    else: ic.append(strokes([[(0, 3.3), (3.6, -2.7), (-3.6, -2.7), (0, 3.3)], [(0, 1.1), (1.75, -1.75), (-1.75, -1.75), (0, 1.1)]], .6, "TOGGLE_icon", M.legend_red, IM_))
    for q in ic: stamp(q, tl, IM_.to_3x3() @ V((0, 0, 1)))
for s in (-1, 1): prism([(164.3, -10), (164.3, 1.4), (165.6, 2.8), (184.0, 9.6), (189.0, 9.8), (196.0, 4.0), (200.0, -8)], s * 95.4, 3.6, "TOGGLE_end", M.piano_soft, .8)
print("NOTE CONSOLE objects", sum(1 for o in C_DASH.objects if o.name.startswith(("CONSOLE_", "TOGGLE_"))), "faces", sum(len(o.data.polygons) for o in C_DASH.objects if o.type == "MESH" and o.name.startswith(("CONSOLE_", "TOGGLE_"))))
