"""Spray on the outside of the windscreen: beads on a rain repellent, blown up and outwards in short jerks. Imported by cockpit_glass.water(amount) inside Blender.
Every drop is a small closed dome of water (IOR 1.33) that really bends the view. The motion is computed once, with a fixed random stream, and stored as an ordinary PC2 mesh cache: out/glass/water_VERSION_AMOUNT.pc2
inputs beside telemetry.csv: anim.npz (ego_s, t), wetness.json (w along the track, puddles). The drops that run through the mud follow lanes(), which also paints the lanes in cockpit_dirttex.py"""
import os, json, math, struct
import numpy as np
VERSION = "r3d"; X0, X1, Y0, Y1 = -.8541, .8541, .4923, 1.5456
def dome(m, rings):
    """unit drop: length 2 along a, width 2 along b, height 1; apex first, closed underneath"""
    V = [(0, 0, 1.0)]; F = []
    for th in rings: V += [(math.sin(th) * math.cos(2 * math.pi * i / m), math.sin(th) * math.sin(2 * math.pi * i / m), max(0.0, math.cos(th))) for i in range(m)]
    F += [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)]
    for r in range(len(rings) - 1): a, b = 1 + r * m, 1 + (r + 1) * m; F += [(a + i, b + i, b + (i + 1) % m, a + (i + 1) % m) for i in range(m)]
    F.append(tuple(1 + (len(rings) - 1) * m + i for i in reversed(range(m)))); return np.array(V, np.float32), F
SMALL, LARGE = dome(6, (.80, math.pi / 2)), dome(10, (.50, 1.05, math.pi / 2))
def lanes():
    """drops that run up through the mud afterwards, in jerks, each leaving a cleaner lane. Shared with cockpit_dirttex.py, which paints the lanes: x, y (car metres), f (film frame), w (mm)"""
    R = np.random.default_rng(23); out = []
    for x, y, f, L, w in ((.420, 1.170, 288, 430, 4.4), (.250, 1.290, 294, 380, 3.5), (.575, 1.030, 299, 330, 3.9), (.075, 1.230, 306, 400, 3.2), (.500, .930, 317, 270, 3.1), (-.130, 1.110, 326, 300, 3.0), (.340, 1.060, 341, 350, 3.7), (-.430, 1.030, 352, 230, 2.6), (.625, 1.120, 366, 380, 3.5), (.165, .990, 384, 300, 3.0)):
        P, s, nxt, m = [(x, y, float(f))], 0.0, 0.0, R.normal(0, .10)
        while s < L and Y0 + .01 < y < Y1 and X0 < x < X1 and f < 440:
            slip, dur = R.uniform(5, 34), R.uniform(1.0, 3.2); n = max(2, int(slip / 2)); a = .75 * x + m
            for i in range(n): x += math.sin(a) * slip / n / 1000; y -= math.cos(a) * slip / n / 1000; f += dur / n; P.append((x, y, f))
            s += slip; m = .55 * m + R.normal(0, .15); f += R.uniform(0, 2.5) if R.random() < .72 else R.uniform(5, 16)
        P = np.array(P); out.append(dict(x=P[:, 0], y=P[:, 1], f=P[:, 2], w=w * (1 - .30 * np.linspace(0, 1, len(P)))))
    return out
def simulate(folder, amount=1.0, frames=425):
    R = np.random.default_rng(5); A = np.load(folder + "/anim.npz"); W = json.load(open(folder + "/wetness.json")); f = np.arange(1, frames + 2); t = (f - 1) / 25.0; w = np.interp(np.interp(t, A["t"], A["ego_s"]), W["s"], W["w"]); q = np.clip((w - .25) / .55, .30, 1.1)
    for to, tp in zip(W["t_ours"], W["t_porsche"]):
        for t0, k in ((None if to is None else to + .06, .9), (None if tp is None else tp + .34, 1.3)):
            if t0 is not None: q = q + k * np.exp(-np.maximum(t - t0, 0) / .40) * (t >= t0)
    q = np.where(f > 283, np.minimum(q, 1.4) * .50, q); nf = len(f); drv = lambda x, y: math.exp(-.5 * (((x + .32) / .20) ** 2 + ((y - 1.0) / .27) ** 2)); por = lambda x, y: math.exp(-.5 * (((x - .17) / .13) ** 2 + ((y - .98) / .24) ** 2)); n1, n2, n3 = int(1250 * amount), int(210 * amount), int(420 * amount)
    def slot(big):
        """one place in the pool: drops land, creep, leave or dry up, the next one comes sooner when there is more spray"""
        X, Y, D, S, G_ = (np.zeros(nf, np.float32) for _ in range(5)); k = -int(R.uniform(0, 150)); 
        while k < nf:
            for _ in range(30):
                x, y = R.uniform(-.80, .80), R.uniform(.52, 1.50)
                if R.random() < (1 - .74 * drv(x, y)) * (1 - (.72 if big else .45) * por(x, y)): break
            d = float(np.clip((2.55 if big else 1.18) * math.exp(R.normal(0, .26 if big else .36)), .50, 4.6 if big else 2.1)); life = int(R.uniform(60, 230) if not big else R.uniform(50, 150)); m = R.normal(0, .12); i = 0
            while i < life:
                pause = int(R.exponential((9 if big else 34) / max(.6, d) ** .8)); dist = R.uniform(4, 22) * (.6 + .3 * d) if big else R.uniform(.8, 6.5) * d; n = max(1, int(round(dist / R.uniform(6, 15)))); a = .80 * x + m; m = .5 * m + R.normal(0, .14)
                for j in range(pause + n):
                    mv = j >= pause; c = k + i
                    if mv: x += math.sin(a) * dist / n / 1000; y -= math.cos(a) * dist / n / 1000; d *= 1 - (.004 if big else .002)
                    if 0 <= c < nf: X[c], Y[c], D[c], S[c], G_[c] = x, y, d, (1.55 if mv else 1.14), a
                    i += 1
                    if i >= life or y < .505 or abs(x) > .84: break
                if y < .505 or abs(x) > .84: break
            k += i; gap = R.exponential(26.0 if big else 38.0) + 2
            while gap > 0 and k < nf: gap -= q[max(0, k)] / .62; k += 1
        return X, Y, D, S, G_
    P = [slot(False) for _ in range(n1)]; B = [slot(True) for _ in range(n2)]
    for L in (lanes() if amount > 0 else []):
        k0 = L["f"][0]; X, Y, D, S, G_ = (np.zeros(nf, np.float32) for _ in range(5)); on = (f >= k0 - 5) & (f <= L["f"][-1] + 30); X[on], Y[on], D[on] = (np.interp(f[on], L["f"], L[k]) for k in ("x", "y", "w")); D *= .92; mv = np.r_[0, np.hypot(np.diff(X), np.diff(Y))] * 1000; S[:] = np.where(mv > .4, 1.6, 1.18); G_[:] = .8 * X; B.append((X, Y, D, S, G_))
    # what a large drop leaves behind when it slips: a thin ridge that breaks up, then a row of tiny beads
    T, beads = [], []
    for X, Y, D, S, G_ in B:
        lag = 3; Xo, Yo, Do = (np.r_[np.repeat(v[:1], lag), v[:-lag]] for v in (X, Y, D)); L = np.hypot(X - Xo, Y - Yo) * 1000; ok = (D > 0) & (Do > 0) & (L > 1.5) & (L < 90); T.append(((X + Xo) / 2, (Y + Yo) / 2, np.where(ok & (L < 24), D * .24, 0), np.where(ok, L / np.maximum(D * .24, 1e-3), 1), np.arctan2(X - Xo, -(Y - Yo))))
        for k in np.nonzero(ok & (np.arange(nf) % 2 == 0))[0]: beads.append((k, Xo[k] + R.normal(0, .0003), Yo[k] + R.normal(0, .0003), R.uniform(.34, .62), int(R.uniform(8, 38))))
    pool = [[np.zeros(nf, np.float32) for _ in range(5)] + [0] for _ in range(n3)]; beads.sort(key=lambda b: b[0]); j = 0
    for k, x, y, d, l in beads:
        for c in range(n3):
            s = pool[(j + c) % n3]
            if s[5] <= k: e = min(nf, k + l); s[0][k:e], s[1][k:e], s[2][k:e], s[3][k:e], s[4][k:e] = x, y, d, 1.1, .8 * x; s[5] = e + 2; j = (j + c + 1) % n3; break
    small, large = P + [tuple(s[:5]) for s in pool], B + T; st = lambda Q: [np.stack([q_[i] for q_ in Q]) for i in range(5)]; print("WATER drops", len(P), "large", len(B), "beads left behind", len(beads), "| on the glass at frame 1, 60, 233, 282, 300, 372:", [int(sum(q_[2][k - 1] > 0 for q_ in P + B)) for k in (1, 60, 233, 282, 300, 372)]); return st(small), st(large), len(B)
def write_cache(path, folder, plan, amount=1.0, frames=425):
    small, large, nB = simulate(folder, amount, frames); gx, gy = np.linspace(-.846, .846, 90), np.linspace(Y0 + .004, Y1 - .004, 64); H, N = np.full((64, 90), np.nan), np.full((64, 90, 3), np.nan)
    for i, y in enumerate(gy):
        for j, x in enumerate(gx):
            l, n = plan(x, y)
            if l is not None: H[i, j] = l.z; N[i, j] = n[:]
    ok = np.isfinite(H); yy, xx = np.mgrid[0:64, 0:90]; near = np.stack([np.argmin((yy[ok][None] - yy[r][:, None]) ** 2 + (xx[ok][None] - xx[r][:, None]) ** 2, 1) for r in range(64)]); fl = lambda A: np.where(np.isfinite(A), A, A[ok][near]); H = fl(H); N = np.dstack([fl(N[..., k]) for k in range(3)])
    def bil(A, x, y): u, v = np.clip((x - gx[0]) / (gx[-1] - gx[0]) * 89, 0, 88.999), np.clip((y - gy[0]) / (gy[-1] - gy[0]) * 63, 0, 62.999); i, j = v.astype(int), u.astype(int); a, b = v - i, u - j; e = (...,) + (None,) * (A.ndim - 2); return A[i, j] * ((1 - a) * (1 - b))[e] + A[i + 1, j] * (a * (1 - b))[e] + A[i, j + 1] * ((1 - a) * b)[e] + A[i + 1, j + 1] * (a * b)[e]
    seen = lambda x, y: bil(np.where(ok, 1.0, 0.0), x, y) > .98; nf = frames + 1; nv = small[0].shape[0] * len(SMALL[0]) + large[0].shape[0] * len(LARGE[0]); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as fo:
        fo.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, nv, 0.0, 1.0, nf))
        for k in range(nf):
            for (X, Y, D, S, G_), (V, _), ridge in ((small, SMALL, 0), (large, LARGE, nB)):
                x, y, d, s, g = X[:, k], Y[:, k], D[:, k] * 1e-3, S[:, k], G_[:, k]; d = np.where(seen(x, y), d, 0); z, n = bil(H, x, y), bil(N, x, y); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; T = np.c_[np.sin(g), -np.cos(g), np.zeros_like(g)]; T -= n * (T * n).sum(1)[:, None]; T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9; Bn = np.cross(n, T); hh = np.full(len(d), .40); 
                if ridge: hh[ridge:] = .12
                c = np.c_[x, y, z] + n * .00075; a, b, h = V[:, 0], V[:, 1], V[:, 2]; nar = 1 - .34 * np.clip(-a, 0, 1)[None] * np.clip((s - 1) * 2, 0, 1)[:, None]; pos = c[:, None] + T[:, None] * (a[None] * (d * s / 2)[:, None])[..., None] + Bn[:, None] * (b[None] * nar * (d / 2)[:, None])[..., None] + n[:, None] * (h[None] * (d * hh)[:, None])[..., None]; fo.write(pos.astype("<f4").tobytes())
    os.replace(path + ".part", path); return small[0].shape[0], large[0].shape[0]
def splash(pane, like, out, f0=283, f1=318, sub=4, seed=3):
    """reel only: every clod throws up a crown of muddy drops, which the wind takes over the roof within two or three film frames. Quarter frames in a PC2 cache, so slow motion and a frozen instant work"""
    import bpy, cockpit_glass as GLS
    from mathutils import Vector as V
    path = f"{out}/glass/splash_{VERSION}.pc2"; gl = GLS.Glass(pane); R = np.random.default_rng(seed); H = [h for h in json.load(open(out + "/glass_hits_r2.json"))["hits"] if h[4] == 0]; T = (1 + 5 ** .5) / 2; ico = np.array([(-1, T, 0), (1, T, 0), (-1, -T, 0), (1, -T, 0), (0, -1, T), (0, 1, T), (0, -1, -T), (0, 1, -T), (T, 0, -1), (T, 0, 1), (-T, 0, -1), (-T, 0, 1)], float); IF = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]; VV = [tuple(v / np.linalg.norm(v)) for v in ico]; FF = []; mid = {}
    def md_(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid: q = np.array(VV[a]) + np.array(VV[b]); VV.append(tuple(q / np.linalg.norm(q))); mid[k] = len(VV) - 1
        return mid[k]
    for a, b, c in IF: x, y, z = md_(a, b), md_(b, c), md_(c, a); FF += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
    S = np.array(VV); P0, N0, U0, VEL, ACC, DIA, F0_, LIFE = ([] for _ in range(8))
    for t, x, y, d, _ in H:
        l, n = gl.plan(x, y)
        if l is None: continue
        n = n if n.z > 0 else -n; u = V((.5 * x, -1, 0)); u = (u - n * u.dot(n)).normalized(); w = n.cross(u); k = int(np.clip(9 + 1500 * d, 12, 52))
        for i in range(k):
            a = 2 * math.pi * (i + R.uniform(0, 1)) / k; vr, vn = R.uniform(.9, 3.0) * (1 + 18 * d), R.uniform(.7, 2.6); dd = float(np.clip(.0011 * math.exp(R.normal(0, .55)), .0005, .0052)); drag = R.uniform(.22, .42) / dd; P0.append(l + (u * math.cos(a) + w * math.sin(a)) * d * R.uniform(.25, .6)); VEL.append((u * math.cos(a) + w * math.sin(a)) * vr + n * vn); ACC.append(u * drag + n * drag * .10); N0.append(n); U0.append(u); DIA.append(dd); F0_.append(1 + 25 * t + R.uniform(0, .5)); LIFE.append(R.uniform(1.6, 3.4))
    P0, VEL, ACC = (np.array([q[:] for q in A]) for A in (P0, VEL, ACC)); DIA, F0_, LIFE = map(np.array, (DIA, F0_, LIFE)); nf = (f1 - f0) * sub + 1; nv = len(P0) * len(S)
    if not os.path.exists(path) or os.path.getsize(path) != 32 + nv * 12 * nf:
        with open(path + ".part", "wb") as fo:
            fo.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, nv, 0.0, 1.0, nf))
            for i in range(nf):
                a = (f0 + i / sub - F0_) / 25.0; on = (a >= 0) & (a * 25 < LIFE); aa = np.maximum(a, 0)[:, None]; p = P0 + VEL * aa + .5 * ACC * aa ** 2 - np.array((0, 0, 4.9)) * aa ** 2; v = VEL + ACC * aa; sp = np.linalg.norm(v, axis=1)[:, None]; e1 = v / (sp + 1e-9); e2 = np.cross(e1, (0.0, 0.0, 1.0)); e2 /= np.linalg.norm(e2, axis=1)[:, None] + 1e-9; e3 = np.cross(e1, e2); st = np.clip(1 + sp[:, 0] * .035, 1, 1.9); grow = np.clip(a * 25 / .3, 0, 1) * np.clip((LIFE - a * 25) / .5, 0, 1); r = DIA / 2 * np.where(on, grow, 0); fo.write((p[:, None] + (e1[:, None] * (S[None, :, 0] * st[:, None])[..., None] + e2[:, None] * (S[None, :, 1] / st[:, None] ** .5)[..., None] + e3[:, None] * (S[None, :, 2] / st[:, None] ** .5)[..., None]) * r[:, None, None]).astype("<f4").tobytes())
        os.replace(path + ".part", path)
    old = bpy.data.objects.get("SPLASH_glass_wind"); old and bpy.data.objects.remove(old); me = bpy.data.meshes.new("SPLASH_glass_wind"); me.from_pydata(np.repeat(P0, len(S), 0).tolist(), [], [tuple(i + k * len(S) for i in q) for k in range(len(P0)) for q in FF]); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); o = bpy.data.objects.new("SPLASH_glass_wind", me); like.users_collection[0].objects.link(o); o.parent = like.parent; o.matrix_parent_inverse = like.matrix_parent_inverse.copy(); o.matrix_basis = like.matrix_basis.copy(); o.visible_shadow = False
    md = o.modifiers.new("run", "MESH_CACHE"); md.cache_format = "PC2"; md.filepath = path; md.frame_start = f0; md.frame_scale = sub; md.interpolation = "LINEAR"; m = bpy.data.materials.get("ck_splash") or bpy.data.materials.new("ck_splash"); m.use_nodes = True; b = next(q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED"); b.inputs["Base Color"].default_value = (.016, .0105, .0062, 1); b.inputs["Specular IOR Level"].default_value = .06; b.inputs["Roughness"].default_value = .16; b.inputs["Coat Weight"].default_value = .10; b.inputs["Coat Roughness"].default_value = .03; me.materials.append(m)
    for v, f in ((True, 1), (False, f0), (True, f1)): o.hide_render = v; o.keyframe_insert("hide_render", frame=f)
    return dict(clods=len(H), drops=len(P0), vertices=nv, cache=path, megabytes=round(os.path.getsize(path) / 1e6))
def counts(amount): return int(1250 * amount) + int(420 * amount), 2 * (int(210 * amount) + 10)
def make(amount=1.0, start=1, frames=425):
    """object WATER_glass_wind, material ck_water. amount 0 removes it"""
    import bpy, cockpit_glass as GLS
    from mathutils import Vector as V
    old = bpy.data.objects.get("WATER_glass_wind"); old and bpy.data.objects.remove(old); pane = bpy.data.objects.get("GLASS_WINDSCREEN")
    if amount <= 0 or not pane: return False
    out = os.path.expanduser("~/ring/out"); path = f"{out}/glass/water_{VERSION}_{int(round(amount * 100)):03d}.pc2"; ns, nl = counts(amount); nv = ns * len(SMALL[0]) + nl * len(LARGE[0])
    if not os.path.exists(path) or os.path.getsize(path) != 32 + nv * 12 * (frames + 1): gl = GLS.Glass(pane); got = write_cache(path, out, gl.plan, amount, frames); assert got == (ns, nl), (got, ns, nl)
    skin = bpy.data.objects.get("DIRT_glass_wind"); reel = bool(skin and skin.get("reel")); F, o_ = [], 0
    for n, (v_, f_) in ((ns, SMALL), (nl, LARGE)):
        for _ in range(n): F += [tuple(i + o_ for i in q) for q in f_ if not (reel and len(q) > 4)]; o_ += len(v_)      # reel: open underneath, the drop sits on the glass and is no mirror from outside
    with open(path, "rb") as fi: fi.seek(32); co = np.frombuffer(fi.read(nv * 12), "<f4")
    me = bpy.data.meshes.new("WATER_glass_wind"); me.from_pydata(co.reshape(-1, 3).tolist(), [], F); me.polygons.foreach_set("use_smooth", [len(p.vertices) < 6 for p in me.polygons]); o = bpy.data.objects.new("WATER_glass_wind", me); (pane.users_collection or [bpy.context.scene.collection])[0].objects.link(o); o.parent = pane.parent; o.matrix_parent_inverse = pane.matrix_parent_inverse.copy(); o.matrix_basis = pane.matrix_basis.copy()
    md = o.modifiers.new("run", "MESH_CACHE"); md.cache_format = "PC2"; md.filepath = path; md.frame_start = start; md.interpolation = "LINEAR"
    for k in ("visible_diffuse", "visible_shadow", "visible_volume_scatter"): setattr(o, k, False)
    m = bpy.data.materials.get("ck_water") or bpy.data.materials.new("ck_water"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); gn = t.nodes.new("ShaderNodeBsdfGlass"); gn.inputs["IOR"].default_value = 1.33; gn.inputs["Roughness"].default_value = 0.0; gn.inputs["Color"].default_value = (.90, .93, .94, 1); ou = t.nodes.new("ShaderNodeOutputMaterial"); t.links.new(gn.outputs[0], ou.inputs[0]); me.materials.append(m)
    # a lamp that stands in a drop is a white dot, a windscreen full of them is snow. The drops bend the sky and the trees only
    for lo in [q for q in bpy.data.objects if q.type == "LIGHT" or q.name.startswith("CABINSUN")]:
        rc = lo.light_linking.receiver_collection
        if rc is None: rc = lo.light_linking.receiver_collection = bpy.data.collections.new("LL_NOT_WATER_" + lo.name)
        if not rc.objects.get(o.name): rc.objects.link(o)
        for i, q in enumerate(rc.objects):
            if q.name == o.name: rc.collection_objects[i].light_linking.link_state = "EXCLUDE"
    c = bpy.data.collections.get("LL_DAY_NOT")      # like the glass itself: the soft panels in the cabin must not show in it
    if c and not c.objects.get(o.name):
        c.objects.link(o)
        for q in c.collection_objects: q.light_linking.link_state = "EXCLUDE"
    if reel: print("SPLASH", splash(pane, o, out))
    return dict(drops=ns + nl, vertices=nv, cache=path, megabytes=round(os.path.getsize(path) / 1e6))
