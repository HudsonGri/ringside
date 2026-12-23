# stage 3: the detail pass. executed in cockpit_build.py's namespace after build2; each part is its own file cockpit_<part>.py
import time as _tm, json
import cockpit_rope as ROPE
_SD = os.path.dirname(os.path.abspath(__file__)); PARTS3 = ["seat", "gopro", "timer", "pane", "column", "console", "wheel", "badge", "cabin", "tone", "detail", "cover", "skin"]
if "--parts" in A: PARTS3 = A[A.index("--parts") + 1].split(",")
def cols(x, y, z, o=(0, 0, 0)): return Matrix(((x[0], y[0], z[0], o[0]), (x[1], y[1], z[1], o[1]), (x[2], y[2], z[2], o[2]), (0, 0, 0, 1)))
def ribbon(P, N, prof, name, col, mat, parent=ROOT, cap=True, angle=40, closed=False):
    """sweep a profile [(side, height)] along points P with a surface normal per point; uv in metres (u round the profile, v along)"""
    n = len(P); bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); R_, s = [], [0.0]
    for a, b in zip(P, P[1:]): s.append(s[-1] + (b - a).length)
    pu = [0.0]
    for a, b in zip(prof, prof[1:] + prof[:1]): pu.append(pu[-1] + math.dist(a, b))
    for i, p in enumerate(P):
        t = (P[(i + 1) % n if closed else min(i + 1, n - 1)] - P[(i - 1) % n if closed else max(i - 1, 0)]).normalized(); nn = (N[i] - t * t.dot(N[i])).normalized(); w = nn.cross(t); R_.append([bm.verts.new(p + w * a + nn * b) for a, b in prof])
    m = len(prof)
    for i in range(n if closed else n - 1):
        for k in range(m):
            f = bm.faces.new((R_[i][k], R_[i][(k + 1) % m], R_[(i + 1) % n][(k + 1) % m], R_[(i + 1) % n][k]))
            for lp, q in zip(f.loops, ((pu[k], s[i]), (pu[k + 1], s[i]), (pu[k + 1], s[(i + 1) % n] if i + 1 < n else s[i] + .002), (pu[k], s[(i + 1) % n] if i + 1 < n else s[i] + .002))): lp[uvl].uv = q
    if cap and not closed: bm.faces.new(R_[0]); bm.faces.new(list(reversed(R_[-1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); return G.obj(name, bm, col, mat, parent, True, angle)
def smooth_line(P, N, it=6):
    for _ in range(it): P = [P[0]] + [(a + b * 2 + c) / 4 for a, b, c in zip(P, P[1:], P[2:])] + [P[-1]]; N = [N[0]] + [((a + b * 2 + c) / 4).normalized() for a, b, c in zip(N, N[1:], N[2:])] + [N[-1]]
    return P, N
def p_clip(P, i, r, side, name="PCLIP", rr_=.0020):
    """rubber-lined steel P-clip on a tube path, holding a lead of radius rr_ on the given side"""
    T_ = (P[i + 1] - P[i - 1]).normalized(); q = (side - T_ * T_.dot(side)).normalized(); w = T_.cross(q); c = P[i]; ring = [c + (q * math.cos(a) + w * math.sin(a)) * (r + .0012) for a in np.linspace(.42, 2 * math.pi - .42, 40)]; ribbon(ring, [(p - c).normalized() for p in ring], [(-.0055, -.0010), (.0055, -.0010), (.0055, .0004), (-.0055, .0004)], name, C_KIT, M.zinc); lc = c + q * (r + rr_ + .0034); loop = [lc + (q * math.cos(a) + w * math.sin(a)) * (rr_ + .0018) for a in np.linspace(-2.2, 2.2, 22)]; ribbon(loop, [(p - lc).normalized() for p in loop], [(-.0055, -.0009), (.0055, -.0009), (.0055, .0004), (-.0055, .0004)], name, C_KIT, M.zinc)
    ribbon([lc + (p - lc).normalized() * (rr_ + .0005) for p in loop], [(p - lc).normalized() for p in loop], [(-.0062, -.0004), (.0062, -.0004), (.0062, .0004), (-.0062, .0004)], name + "_pad", C_KIT, M.rubber); X_ = Matrix.Translation(c + q * (r + .0036) + w * .0062) @ V((0, 0, 1)).rotation_difference(w).to_matrix().to_4x4(); G.lathe([(0, 0), (.0040, 0), (.0040, .0008), (.0032, .0010), (.0032, .0036), (.0020, .0038), (.0018, .0018), (0, .0018)], name + "_bolt", C_KIT, M.bolt, X_, ROOT, 24)
def Mz(p, d, spin=0): return Matrix.Translation(V(p)) @ V((0, 0, 1)).rotation_difference(V(d).normalized()).to_matrix().to_4x4() @ Matrix.Rotation(spin, 4, "Z")
def to_pivot(pname, names, col=C_KIT):
    """hang objects (by name prefix) on an existing pivot without moving them"""
    e = bpy.data.objects[pname]; inv = e.matrix_local.inverted(); k = 0
    for o in list(col.objects):
        if o is not e and o.parent is ROOT and o.name.startswith(tuple(names)): m = o.matrix_local.copy(); o.parent = e; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_local = inv @ m; k += 1
    return k
def rope_object(name, P, length, spec, mat, m=3, sides=14, n0=(0, 1, 0), bands=(), col=C_KIT, **extra):
    """mesh of a hanging lead whose vertices ROPE.bake() will drive. bands: (from ring, to ring, radius, material) sleeves that travel with it"""
    P = np.array([p[:] for p in P], float); X = ROPE.upsample(P[None], m); nr = X.shape[1]; R_ = np.full(nr, spec["r"]); mats_ = [mat]; slot = np.zeros(nr, int)
    for a, b, r_, mt in bands:
        if mt not in mats_: mats_.append(mt)
        R_[a:b] = r_; slot[a:b] = mats_.index(mt)
    Vt = ROPE.tube(X, R_, sides, np.array(n0, float))[0]; bm = bmesh.new(); vs = [bm.verts.new(p) for p in Vt]; uvl = bm.loops.layers.uv.new("UVMap"); L_ = length / (nr - 1); fs = []
    for i in range(nr - 1):
        for k in range(sides):
            f = bm.faces.new((vs[i * sides + k], vs[i * sides + (k + 1) % sides], vs[(i + 1) * sides + (k + 1) % sides], vs[(i + 1) * sides + k])); f.material_index = int(min(slot[i], slot[i + 1]) if slot[i] != slot[i + 1] else slot[i]); c = 2 * math.pi * spec["r"] / sides
            for lp, q in zip(f.loops, ((k * c, i * L_), ((k + 1) * c, i * L_), ((k + 1) * c, (i + 1) * L_), (k * c, (i + 1) * L_))): lp[uvl].uv = q
    o = G.obj(name, bm, col, mat, ROOT, True, 180); [o.data.materials.append(x) for x in mats_[1:]]; o["rope"] = json.dumps(dict(nodes=P.round(6).tolist(), length=length, spec=spec, m=m, sides=sides, n0=list(map(float, n0)), radii=R_.round(6).tolist(), **extra)); return o
def sag_path(a, da, b, db, length, n, k0=3, k1=3, down=V((0, 0, -1))):
    """start shape for the solver: leaves a along da, arrives at b along db, bulges downwards until the length fits; clamped nodes exactly one segment apart"""
    l = length / (n - 1); da, db = V(da).normalized(), V(db).normalized(); A_ = [V(a) + da * l * i for i in range(k0)]; Z_ = [V(b) - db * l * i for i in range(k1)][::-1]; p, q = A_[-1], Z_[0]; need = length - l * (k0 + k1 - 2); lo_, hi_ = 0.0, 1.0
    def curve(h): c1, c2 = p + da * (.08 + h * .25) + down * h * .4, q - db * (.05 + h * .25) + down * h * .4; return [p * (1 - t) ** 3 + c1 * 3 * t * (1 - t) ** 2 + c2 * 3 * t * t * (1 - t) + q * t ** 3 for t in np.linspace(0, 1, 90)]
    for _ in range(40): h = (lo_ + hi_) / 2; Lc = sum((v - u).length for u, v in zip(curve(h), curve(h)[1:])); lo_, hi_ = (h, hi_) if Lc < need else (lo_, h)
    c = curve(h); s = [0.0]
    for u, v in zip(c, c[1:]): s.append(s[-1] + (v - u).length)
    m_ = n - k0 - k1; mid = [];
    for i in range(1, m_ + 1): d = s[-1] * i / (m_ + 1); j = min(len(s) - 2, int(np.searchsorted(s, d)) - 1); mid.append(c[j].lerp(c[j + 1], (d - s[j]) / max(1e-9, s[j + 1] - s[j])))
    return A_ + mid + Z_
def band(loops, M4, w, name, mat, th=.0009, col=C_KIT, gap=.0002):
    """flat strap pulled tight round everything in loops (2D outlines in the xy plane of M4): follows their convex hull"""
    P = sorted({(round(x, 6), round(y, 6)) for l in loops for x, y in l}); h = []
    for seq in (P, P[::-1]):
        s = []
        for p in seq:
            while len(s) > 1 and (s[-1][0] - s[-2][0]) * (p[1] - s[-2][1]) - (s[-1][1] - s[-2][1]) * (p[0] - s[-2][0]) <= 0: s.pop()
            s.append(p)
        h += s[:-1]
    n = len(h); Q = []
    for i in range(n):
        a, b = V((*h[i], 0)), V((*h[(i + 1) % n], 0)); k = max(1, int((b - a).length / .0015)); Q += [a.lerp(b, j / k) for j in range(k)]
    c = sum(Q, V()) / len(Q); m = len(Q); N = []
    for i in range(m): t = (Q[(i + 2) % m] - Q[i - 2]).normalized(); q = V((t.y, -t.x, 0)); N.append(q if q.dot(Q[i] - c) > 0 else -q)
    R3 = M4.to_3x3(); return ribbon([M4 @ (q + n_ * gap) for q, n_ in zip(Q, N)], [(R3 @ n_).normalized() for n_ in N], [(-w / 2, 0), (w / 2, 0), (w / 2, th), (-w / 2, th)], name, col, mat, closed=True)
def carve(o, cutters):
    """boolean difference, applied; the cutters are used up"""
    for c in cutters: m = o.modifiers.new("cut", "BOOLEAN"); m.operation = "DIFFERENCE"; m.solver = "EXACT"; m.object = c
    bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = me
    for c in cutters: bpy.data.objects.remove(c)
    return o
def rope_nodes(way, da, db, n, step=.002):
    """solver start shape through way points; first and last three nodes straight along da and db. returns nodes, length"""
    Q = G.spline(way, step); s = [0.0]
    for a, b in zip(Q, Q[1:]): s.append(s[-1] + (b - a).length)
    L = s[-1]; l = L / (n - 1); da, db = V(da).normalized(), V(db).normalized(); P = []
    for i in range(n): d = l * i; j = max(0, min(len(s) - 2, int(np.searchsorted(s, d)) - 1)); P.append(Q[j].lerp(Q[j + 1], (d - s[j]) / max(1e-9, s[j + 1] - s[j])))
    for i in range(3): P[i] = way[0] + da * l * i; P[n - 1 - i] = way[-1] - db * l * i
    return P, L
def stitch_run(P, N, name, mat, L=.0044, gap=.0020, r=.00042, col=C_SEAT, parent=ROOT, irr=0.0, sink=0.0):
    """row of machine stitches along a path with normals: dead straight, a whole number of them from one end to the other. irr = how much length and spacing vary (.06 = plus or minus 6 %). sink = how far the thread is pulled in (metres); then every hole shows as a small dark dimple (object name + _hole)"""
    import random; R0 = random.Random(len(P) * 7 + 5); s_ = [0.0]; bm, bh = bmesh.new(), bmesh.new()
    for a, b in zip(P, P[1:]): s_.append(s_[-1] + (b - a).length)
    def at_(q): i = max(0, min(len(P) - 2, int(np.searchsorted(s_, q)) - 1)); f = (q - s_[i]) / max(1e-9, s_[i + 1] - s_[i]); return P[i].lerp(P[i + 1], f), N[i]
    cnt = max(1, round((s_[-1] - gap) / (L + gap))); Ls = [L * (1 + irr * R0.uniform(-1, 1)) for _ in range(cnt)]; gs = [gap * (1 + irr * R0.uniform(-1, 1)) for _ in range(cnt + 1)]; k_ = s_[-1] / (sum(Ls) + sum(gs)); d = gs[0] * k_
    for L_, g_ in zip(Ls, gs[1:]):
        L_ *= k_; a, n = at_(d); b, _ = at_(d + L_); t = (b - a).normalized(); sd = t.cross(n).normalized(); mid = at_(d + L_ / 2)[0]; z = lambda h: n * (h - sink); pts = [a + z(-.0005 - sink), a + t * L_ * .12 + z(.0001), mid + z(.0006 if not sink else .0003), b - t * L_ * .12 + z(.0001), b + z(-.0005 - sink)]; F = G.frames(pts, n); R_ = [[bm.verts.new(p + F[i][1] * r * math.cos(q) + F[i][2] * r * math.sin(q)) for q in np.linspace(0, 6.283, 9)[:-1]] for i, p in enumerate(pts)]
        for x, y in zip(R_, R_[1:]):
            for q in range(8): bm.faces.new((x[q], x[(q + 1) % 8], y[(q + 1) % 8], y[q]))
        if sink:
            for p in (a, b): bh.faces.new([bh.verts.new(p + t * r * 1.6 * math.cos(q) + sd * r * 1.3 * math.sin(q) + n * .00010) for q in np.linspace(0, 6.283, 11)[:-1]])
        d += L_ + g_ * k_
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if sink: G.obj(name + "_hole", bh, col, M.dark_void, parent, False)
    else: bh.free()
    return G.obj(name, bm, col, mat, parent, True, 180)
def fit(px, lift=.002, tgt=None, n=None):
    """plane touching the cabin from outside under a hero-pixel polygon: (point under the polygon's centre, normal)"""
    tg = tgt or S; cx, cy = sum(p[0] for p in px) / len(px), sum(p[1] for p in px) / len(px); q = [tg.px(*p) for p in px] + [tg.px((p[0] + cx) / 2, (p[1] + cy) / 2) for p in px] + [tg.px(cx, cy)]; q = [(l, m) for l, m in q if l]; nn = V(n).normalized() if n else sum((m for _, m in q), V()).normalized(); c = q[-1][0]; return c + nn * (max((l - c).dot(nn) for l, _ in q) + lift), nn
def face(pl, xref=V((1, 0, 0)), spin=0):
    """matrix on a plane: x along xref, z out of the surface"""
    n = pl[1].normalized(); x = (V(xref) - n * n.dot(V(xref))).normalized(); return cols(x, n.cross(x), n, pl[0]) @ Matrix.Rotation(math.radians(spin), 4, "Z")
def cell(i, j, w, h, y0=0): return (i * .25, 1 - j * .25 - (y0 + h) / 2048, i * .25 + w / 2048, 1 - j * .25 - y0 / 2048)
if "--reel" in A: PARTS3.append("reel")      # behind-the-scenes reel: extra detail for cameras the film does not have
for _p in PARTS3:
    _t = _tm.time(); exec(compile(open(os.path.join(_SD, f"cockpit_{_p}.py")).read(), f"cockpit_{_p}.py", "exec")); print("NOTE part", _p, "%.1f s" % (_tm.time() - _t), "objects", len(COL.all_objects))
